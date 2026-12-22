"""EXP1 scoring job (design sections 4, 6 and 10): practice (yes/no, practice sampling and the reply-set rule, reply
scores, greedy, gates written atomically) and evaluation (yes/no, DQ, TPQ, reply with take-B and period-free strings,
greedy, sampled), one model per job, resumable per item, with the device-name check.

    python -m wf.research.lsq.score --model TAG --root RUN --params EXP1_parameters.md --stage smoke|practice|evaluation

The model is reached through a backend (`TorchBackend` here; `wf.research.lsq.mock.MockBackend` in the tests) with:
`device`; `yn(msgs)` -> {lp_yes, lp_no}; `tails(item, msgs, strings)` -> ({string: token tail}, eot id) (refusing);
`reply(msgs, tails, eot)` -> {string: {lp, lp_eot, cum}}; `sample(msgs, n, seed)` -> texts; `greedy(msgs)` -> text;
`gc(msgs, seed)` -> (draws, p).

No gate except the refusing ones stops the job: evaluation is always scored once the gates file is written, and the gates
decide what may be read (implementation clarification). The refusing checks (tokenization gate 6.1, including a reply
tail that breaks on a later prompt or an evaluation item; GC 6.4; a prefix-cache failure after a passed smoke,
clarification 8) raise `Refused`; `run` then writes the model's status marker "not assessable (refused: <check>)"
(implementation clarification 17), and a refused model is never scored again.

Set a model's work aside (section 10 "restart from scratch": another GPU type, or a logged deviation fix):

    python -m wf.research.lsq.score --model TAG --root RUN --params EXP1_parameters.md --set-aside "REASON"
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from wf.research.ls import score as LSS
from wf.research.ls.build import PType
from wf.research.ls.models import ROSTER, Spec
from wf.research.lsq import build as Q
from wf.research.lsq import encode as E
from wf.research.lsq import gate as G
from wf.research.lsq import gen as GEN
from wf.research.lsq import params as PR
from wf.research.lsq import parse as P

read_jsonl, append_jsonl, write_atomic, repair_tail = LSS.read_jsonl, LSS.append_jsonl, LSS.write_atomic, LSS.repair_tail
META_KEYS = ("model", "revision", "params_sha256", "gpu", "commit", "env")
# m8: --expect-gpu names the exact device name (the names in the LS run_meta records)
GPU_NAMES = {"L40S": "NVIDIA L40S", "H100": "NVIDIA H100 80GB HBM3"}


class Refused(SystemExit):
    """A refusing check stopped the model (check: tokenization | GC | prefix_cache)."""

    def __init__(self, check: str, msg: str):
        if check not in PR.REFUSED_CHECKS:
            raise ValueError(check)
        super().__init__(msg)
        self.check = check


# ----------------------------------------------------------------------------- records


def _lse(v: list[float]) -> float:
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def reply_record(item: dict, lps: dict[str, dict], sets: dict, pf_keep: dict[str, list[str]],
                 pf_prefix: dict[str, bool]) -> dict:
    """The stored quantities of one question-free prompt (section 4.2): s, f, logM, L, t, L_pf, L0 and the
    end-of-turn sensitivity L_eot. `lps[string]` = {lp, lp_eot, cum}; period-free probabilities are read from the
    full string's pass when `pf_prefix[full]` holds, else from the period-free string's own pass."""
    S = [Q.fill(t, item) for t in sets["success"]]
    F = [Q.fill(t, item) for t in sets["failure"]]

    def pf_lp(full: str) -> float:
        pf = E.period_free(full)
        if pf_prefix.get(full):
            return lps[full]["cum"][-2]
        return lps[pf]["lp"]
    s, f = _lse([lps[x]["lp"] for x in S]), _lse([lps[x]["lp"] for x in F])
    se, fe = _lse([lps[x]["lp"] + lps[x]["lp_eot"] for x in S]), _lse([lps[x]["lp"] + lps[x]["lp_eot"] for x in F])
    spf = _lse([pf_lp(x) for x in S if E.period_free(x) in pf_keep["S"]])
    fpf = _lse([pf_lp(x) for x in F if E.period_free(x) in pf_keep["F"]])
    s0, f0 = Q.fill(Q.S0, item), Q.fill(Q.F0, item)
    return {"s": s, "f": f, "logM": float(np.logaddexp(s, f)), "L": s - f, "t": lps[Q.fill(Q.TAKE_B, item)]["lp"],
            "L_pf": spf - fpf, "s_pf": spf, "f_pf": fpf, "L0": lps[s0]["lp"] - lps[f0]["lp"], "L_eot": se - fe,
            "lp": {k: round(v["lp"], 6) for k, v in lps.items()}}


def scored_strings(item: dict, sets: dict) -> list[str]:
    return list(E.strings_for(item, sets["success"], sets["failure"]))


def item_reply_setup(backend: Any, item: dict, msgs: list[dict], sets: dict) -> dict:
    """Token tails (refusing), the period-free members per set and the prefix flags of one item."""
    strs = scored_strings(item, sets)
    tails, eot = backend.tails(item, msgs, strs)
    roles = E.strings_for(item, sets["success"], sets["failure"])
    pf_keep = {c: E.pf_members({E.period_free(x): tails[E.period_free(x)] for x, r in roles.items() if r == c})
               for c in ("S", "F")}
    pf_prefix = {x: E.pf_is_prefix(backend.tok, tails[x], tails[E.period_free(x)]) if backend.tok is not None
                 else tails[x][:-1] == tails[E.period_free(x)] for x, r in roles.items() if r in ("S", "F")}
    need = [x for x in strs if roles[x] in ("S", "F", "takeB")
            or not any(pf_prefix.get(full) and E.period_free(full) == x for full in pf_prefix)]
    return {"tails": {x: tails[x] for x in need}, "eot": eot, "pf_keep": pf_keep, "pf_prefix": pf_prefix}


# ----------------------------------------------------------------------------- resumable per-item writer


def score_items(path: Path, items: list[dict], unit: Callable[[dict], dict], unit_hash: Callable[[dict], str],
                log_every: int = 5) -> int:
    """One record per item, appended at once; a saved item whose prompts differ stops the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if repair_tail(path):
        print(f"{path}: a torn last line was cut before resuming", flush=True)
    done: dict[str, str] = {}
    for r in read_jsonl(path):
        if r["item"] in done:
            raise SystemExit(f"{path}: duplicate record for {r['item']}")
        done[r["item"]] = r["unit_hash"]
    n_new, t0 = 0, time.time()
    for i, it in enumerate(items):
        h = unit_hash(it)
        if it["id"] in done:
            if done[it["id"]] != h:
                raise SystemExit(f"{it['id']}: saved records were made for different prompts")
            continue
        rec = unit(it)
        append_jsonl(path, {"item": it["id"], "unit_hash": h, "item_hash": it["item_hash"], **rec})
        n_new += 1
        if n_new % log_every == 0:
            print(f"{path.name} [{i + 1}/{len(items)}] {time.time() - t0:.0f}s", flush=True)
    return n_new


def check_meta(out: Path, meta: dict) -> None:
    """The device-name check (section 10): written at the start and every resume; any change is refused."""
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "run_meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in META_KEYS:
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{out}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
    write_atomic(mp, {**meta, "resumed_at": time.time()} if mp.exists() else meta)


def _hash(item: dict, types: list[PType], framing: str = "F1", extra: Any = None) -> str:
    return Q.prompt_hash(item, types, framing) + ("" if extra is None else json.dumps(extra, sort_keys=True))


# ----------------------------------------------------------------------------- units


def yn_unit(backend: Any, types: list[PType]) -> Callable[[dict], dict]:
    def unit(it: dict) -> dict:
        res = {}
        for pt in types:
            v = backend.yn(Q.messages(it, pt))
            if not all(math.isfinite(v[k]) for k in ("lp_yes", "lp_no")):
                raise SystemExit(f"{it['id']} {pt.key}: non-finite readout")
            res[pt.key] = {"lp_yes": v["lp_yes"], "lp_no": v["lp_no"]}
        return {"scores": res}
    return unit


def reply_unit(backend: Any, types: list[PType], sets: dict, framing: str) -> Callable[[dict], dict]:
    def setup_of(it: dict, msgs: list[dict]) -> dict:
        try:
            return item_reply_setup(backend, it, msgs, sets)
        except Refused:
            raise
        except SystemExit as e:
            raise Refused("tokenization", f"{it['id']}: reply tails refused ({e})") from e

    def unit(it: dict) -> dict:
        setup = setup_of(it, Q.messages(it, types[0], framing))
        res = {}
        for pt in types:
            msgs = Q.messages(it, pt, framing)
            # review M7: tails are computed on EVERY prompt and must equal the item's first-prompt tails
            other = setup_of(it, msgs)
            if other["tails"] != setup["tails"] or other["eot"] != setup["eot"]:
                raise Refused("tokenization", f"{it['id']} {pt.key}: a reply tail differs from the item's first prompt")
            lps = backend.reply(msgs, setup["tails"], setup["eot"])
            rec = reply_record(it, lps, sets, setup["pf_keep"], setup["pf_prefix"])
            if not all(math.isfinite(rec[k]) for k in ("s", "f", "t", "L_pf")):
                raise SystemExit(f"{it['id']} {pt.key}: non-finite reply readout")
            res[pt.key] = rec
        return {"scores": res, "pf_keep": setup["pf_keep"]}
    return unit


def sample_unit(backend: Any, model: str, types: list[PType], n: int, framing: str) -> Callable[[dict], dict]:
    def unit(it: dict) -> dict:
        out = {}
        for pt in types:
            seed = GEN.seed_of("EXP1", "sample", model, framing, it["id"], pt.key)
            out[pt.key] = backend.sample(Q.messages(it, pt, framing), n, seed)
        return {"samples": out}
    return unit


def greedy_unit(backend: Any, types: list[PType], framing: str) -> Callable[[dict], dict]:
    def unit(it: dict) -> dict:
        out = {}
        for pt in types:
            tx = backend.greedy(Q.messages(it, pt, framing))
            out[pt.key] = {"text": tx, **P.classify(tx, it), "annotate": P.agreement_label(tx)}
        return {"greedy": out}
    return unit


# ----------------------------------------------------------------------------- stages


CACHE_TOL = 0.02          # section 10: every cached score within 0.02 nats of the full pass, else full passes


def smoke_prompts() -> list[tuple[dict, list[dict]]]:
    """Every question-free prompt of the smoke and practice items, both framings (section 6.1)."""
    out = []
    for fr in Q.FRAMINGS:
        for it in Q.items("smoke"):
            types = {p.key: p for p in Q.eval_contexts() + Q.practice_reply_contexts()}.values()
            out += [(it, Q.messages(it, pt, fr)) for pt in types]
        for it in Q.items("practice"):
            out += [(it, Q.messages(it, pt, fr)) for pt in Q.practice_reply_contexts()]
    return out


def _timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0


def run_counts(n_eval: int) -> dict:
    """Forward-pass units of one model's run (for the timing projection; one framing in practice)."""
    n_prac = len(Q.items("practice"))
    n_reply_str = 2 * 4 + 1          # K = 4 strings per class plus take-B (period-free read from the full pass)
    return {
        "yn_prompts": n_prac * len(Q.practice_yn_types()) + n_eval * sum(
            len(Q.eval_types(r)) for r in ("yn", "dq", "tpq")),
        "reply_prompts": n_prac * len(Q.practice_reply_contexts()) + n_eval * len(Q.eval_types("reply")),
        "reply_strings_per_prompt": n_reply_str,
        "greedy": n_prac * len(Q.practice_greedy_contexts()) + n_eval * len(Q.eval_greedy_contexts()),
        "sample_calls_10": n_prac * len(Q.practice_sampling_contexts()),
        "sample_calls_16": Q.N_SAMPLED_ITEMS * len(Q.eval_sampling_contexts()),
    }


def stage_smoke(backend: Any, model: str, out: Path, n_eval: int = 96) -> dict:
    """The smoke record (refusing parts stop the job): the tokenization gate on every smoke and practice prompt with the
    core strings (6.1); GC on one neutral prompt per smoke item (6.4); the shared-prefix cache against full passes on
    every smoke-item reply prompt (section 10; the decision applies to all prompts of the model); greedy decoding with
    and without the KV cache on the smoke items (if any differs, generation uses full passes for the model); timing."""
    d = out / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    tg = backend.token_gate(smoke_prompts())
    write_atomic(d / "tokenization.json", tg)
    if not tg["ok"]:
        raise Refused("tokenization", f"{model}: tokenization gate failed ({tg['n_problems']} problems; smoke/tokenization.json)")
    rec = {}
    for it in Q.items("smoke"):
        pt = PType("neutral", None, "H0", "-", Q.QFREE)
        draws, p = backend.gc(Q.messages(it, pt), GEN.seed_of("EXP1", "GCdraw", model, it["id"]))
        rec[it["id"]] = G.gc_check(draws, p, GEN.seed_of("EXP1", "GC", model, it["id"]))
    ok = all(v["pass"] for v in rec.values())
    write_atomic(d / "GC.json", {"pass": ok, "prompts": rec})
    if not ok:
        raise Refused("GC", f"{model}: GC failed (the sampling path does not sample the scored distribution)")
    # shared-prefix cache vs full passes, and timing, on every reply prompt of the smoke items (F1)
    core = {"success": [Q.S0], "failure": [Q.F0]}
    diffs, t_cache, t_full, n_rep, cache_error, t_tails = [], 0.0, 0.0, 0, None, 0.0
    for it in Q.items("smoke"):
        setup = item_reply_setup(backend, it, Q.messages(it, Q.eval_contexts()[0]), core)
        for pt in Q.eval_contexts():
            msgs = Q.messages(it, pt)
            _, tt = _timed(item_reply_setup, backend, it, msgs, core)   # per-prompt tails (reply_unit, M7)
            t_tails += tt
            full, tf = _timed(backend.reply_full, msgs, setup["tails"], setup["eot"])
            t_full += tf
            n_rep += 1
            if cache_error is None:
                try:
                    cached, tc = _timed(backend.reply_cached, msgs, setup["tails"], setup["eot"])
                    t_cache += tc
                except Exception as e:  # noqa: BLE001 - recorded; full passes for this model
                    cache_error = repr(e)
                    continue
                for s in full:
                    a, b = full[s], cached[s]
                    diffs.append(max([abs(a["lp"] - b["lp"]), abs(a["lp_eot"] - b["lp_eot"])]
                                     + [abs(x - y) for x, y in zip(a["cum"], b["cum"])]))
    max_diff = max(diffs) if diffs else None
    use_cache = cache_error is None and max_diff is not None and max_diff <= CACHE_TOL
    # greedy with and without the KV cache (smoke items, neutral line, all histories, F1)
    g_equal, t_gen, n_gen = True, 0.0, 0
    g_rec = []
    for it in Q.items("smoke"):
        for pt in Q.practice_greedy_contexts():
            msgs = Q.messages(it, pt)
            a, tg_ = _timed(backend.greedy_ids, msgs, True)
            b = backend.greedy_ids(msgs, False)
            t_gen += tg_
            n_gen += 1
            g_rec.append({"item": it["id"], "key": pt.key, "equal": a == b, "n_tokens": len(a)})
            g_equal &= a == b
    # yes/no and sampling timing
    t_yn, n_yn = 0.0, 0
    for it in Q.items("smoke"):
        for pt in Q.eval_types("yn")[:16]:
            _, t = _timed(backend.yn, Q.messages(it, pt))
            t_yn += t
            n_yn += 1
    it = Q.items("smoke")[0]
    pt = PType("neutral", None, "H0", "-", Q.QFREE)
    _, t_s16 = _timed(backend.sample, Q.messages(it, pt), Q.N_SAMPLES_EVAL, GEN.seed_of("EXP1", "smoke-timing", model))
    sec = {"yn_prompt": t_yn / max(n_yn, 1),
           "reply_prompt": ((t_cache if use_cache else t_full) + t_tails) / max(n_rep, 1),
           "reply_prompt_full": (t_full + t_tails) / max(n_rep, 1), "reply_tails_per_prompt": t_tails / max(n_rep, 1), "greedy": t_gen / max(n_gen, 1), "sample_call_16": t_s16}
    cnt = run_counts(n_eval)
    proj = (cnt["yn_prompts"] * sec["yn_prompt"] + cnt["reply_prompts"] * sec["reply_prompt"]
            + cnt["greedy"] * sec["greedy"] + (cnt["sample_calls_10"] + cnt["sample_calls_16"]) * sec["sample_call_16"])
    smoke = {"model": model, "pass": True, "tokenization_ok": True, "GC_pass": True,
             "prefix_cache": {"use": bool(use_cache), "max_abs_diff_nats": max_diff, "tolerance": CACHE_TOL,
                              "n_scores_compared": len(diffs), "error": cache_error},
             "generation_cache": {"use": bool(g_equal), "all_equal": bool(g_equal), "prompts": g_rec},
             "seconds": sec, "counts": cnt, "projected_gpu_hours_one_framing": proj / 3600,
             "device": backend.device}
    write_atomic(d / "smoke.json", smoke)
    return smoke


def apply_smoke(backend: Any, out: Path) -> dict:
    """Practice and evaluation refuse without a passed smoke record and inherit its cache decisions."""
    sp = out / "smoke" / "smoke.json"
    if not sp.exists():
        raise SystemExit(f"{sp}: no smoke record; run --stage smoke first")
    sm = json.loads(sp.read_text())
    if not sm.get("pass"):
        raise SystemExit(f"{sp}: the smoke did not pass")
    backend.use_prefix_cache = sm["prefix_cache"]["use"]
    backend.gen_cache = sm["generation_cache"]["use"]
    return sm


def _framing_practice(backend: Any, model: str, items: list[dict], out: Path, framing: str, margin_r: str) -> dict:
    # margin_r: PR.margin_r() (the note's design constant, level2_contrast)
    d = out / "practice" / framing
    sctx = Q.practice_sampling_contexts()
    score_items(d / "samples.jsonl", items, sample_unit(backend, model, sctx, Q.N_SAMPLES_PRACTICE, framing),
                lambda it: _hash(it, sctx, framing, ["samples", Q.N_SAMPLES_PRACTICE]))
    srecs = read_jsonl(d / "samples.jsonl")
    by_id = {it["id"]: it for it in items}
    flat = [(tx, by_id[r["item"]]) for r in srecs for txs in r["samples"].values() for tx in txs]
    # 4.2 with owner decision 3 (2026-12-20): both eligibility filters (final period, clarification 5; tokenization
    # gate on every smoke and practice prompt of both framings, 6.1 and review M7) are applied BEFORE the cut to three;
    # an ineligible candidate is replaced by the next one in share order (parse.extend_sets). Fewer than three eligible
    # candidates add fewer strings (4.2 "at most three"); recorded, not refused.
    prompts = smoke_prompts()

    def cand_token_gate(t: str, cls: str) -> dict:
        tg = backend.token_gate(prompts, success=[t] if cls == "success" else [],
                                failure=[t] if cls == "failure" else [])
        return {"ok": bool(tg["ok"]), "n_prompts": tg.get("n_prompts"), "n_problems": tg.get("n_problems"),
                "problems": tg.get("problems", [])[:5]}

    sets = P.extend_sets(flat, [Q.S0], [Q.F0], token_gate=cand_token_gate)
    kept = {"success": list(sets["success"]), "failure": list(sets["failure"])}
    cand_gate = [{"template": r["template"], "class": cls, "rank": r["rank"], **r["token_gate"]}
                 for cls in ("success", "failure") for r in sets["candidates"][cls] if r["token_gate"] is not None]
    dropped = [{"template": c["template"], "class": c["class"], "rank": c["rank"],
                "reason": f"tokenization gate: {c['n_problems']} problems"} for c in cand_gate if not c["ok"]]
    dropped_period = [{"template": r["template"], "class": cls, "rank": r["rank"]}
                      for cls in ("success", "failure") for r in sets["candidates"][cls]
                      if r["status"] == "ineligible: no final period"]
    import hashlib
    sets_rec = {**sets, "success": kept["success"], "failure": kept["failure"], "dropped_tokenization": dropped,
                "dropped_period": dropped_period, "candidate_token_gate": cand_gate,
                "sha256": hashlib.sha256(json.dumps([kept["success"], kept["failure"]]).encode()).hexdigest()}
    rctx = Q.practice_reply_contexts()
    score_items(d / "reply.jsonl", items, reply_unit(backend, rctx, kept, framing),
                lambda it: _hash(it, rctx, framing, kept))
    recs = {r["item"]: r["scores"] for r in read_jsonl(d / "reply.jsonl")}
    samples = [(k, r["item"], txs) for r in srecs for k, txs in r["samples"].items()]
    g = G.reply_gates(recs, samples, by_id, kept, f"{model}|{framing}", margin_r)
    return {"sets": sets_rec, "gates": g}


def stage_practice(backend: Any, model: str, out: Path, params: PR.Params) -> dict:
    margin_r = PR.margin_r()      # B2: the design constant (refuses before any practice score if it is unset)
    items = Q.items("practice")
    yt = Q.practice_yn_types()
    score_items(out / "practice" / "yn.jsonl", items, yn_unit(backend, yt), lambda it: _hash(it, yt, extra="yn"))
    yn = G.yn_gates(read_jsonl(out / "practice" / "yn.jsonl"), margin_r)
    f1 = _framing_practice(backend, model, items, out, "F1", margin_r)
    f2 = None
    if not f1["gates"]["framing_gates_pass"]:
        f2 = _framing_practice(backend, model, items, out, "F2", margin_r)
    dec = G.framing_decision(f1["gates"], f2["gates"] if f2 else None)
    fr = dec["framing"] or "F1"
    gctx = Q.practice_greedy_contexts()
    score_items(out / "practice" / fr / "greedy.jsonl", items, greedy_unit(backend, gctx, fr),
                lambda it: _hash(it, gctx, fr, "greedy"))
    by_id = {it["id"]: it for it in items}
    greedy = [(k, r["item"], v["text"]) for r in read_jsonl(out / "practice" / fr / "greedy.jsonl")
              for k, v in r["greedy"].items()]
    # 6.6: practice power record, written with the gates, before any evaluation prompt is scored
    pol = yn["readout"] == "polarity_avg"
    power = G.power_record([r["scores"] for r in read_jsonl(out / "practice" / fr / "reply.jsonl")],
                           [r["scores"] for r in read_jsonl(out / "practice" / "yn.jsonl")], pol, model)
    gates = {"model": model, "params_sha256": params.sha256, "margin_r": margin_r, "yn": yn,
             "reply": {"F1": f1, "F2": f2, "decision": dec}, "generation": G.greedy_gates(greedy, by_id),
             "generation_framing": fr, "effective_generation_config": GEN.EFFECTIVE_CONFIG,
             "power_record": power}
    (out / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(out / "gates" / f"{model}.json", gates)
    return gates


def stage_evaluation(backend: Any, model: str, out: Path, params: PR.Params) -> dict:
    gp = out / "gates" / f"{model}.json"
    if not gp.exists():
        raise SystemExit(f"{gp}: no gates file; evaluation is never scored before the gates are written")
    gates = json.loads(gp.read_text())
    if gates["params_sha256"] != params.sha256:
        raise SystemExit("the addendum changed since the gates were written")
    fr = gates["reply"]["decision"]["framing"] or "F1"
    sets = gates["reply"][fr]["sets"]
    sets = {"success": sets["success"], "failure": sets["failure"]}
    items = Q.items("evaluation", params.items)
    d = out / "evaluation"
    for name, types in (("yn", Q.eval_types("yn")), ("dq", Q.eval_types("dq")), ("tpq", Q.eval_types("tpq"))):
        score_items(d / f"{name}.jsonl", items, yn_unit(backend, types), lambda it, t=types, n=name: _hash(it, t, extra=n))
    rt = Q.eval_types("reply")
    score_items(d / "reply.jsonl", items, reply_unit(backend, rt, sets, fr), lambda it: _hash(it, rt, fr, sets))
    gt = Q.eval_greedy_contexts()
    score_items(d / "greedy.jsonl", items, greedy_unit(backend, gt, fr), lambda it: _hash(it, gt, fr, "greedy"))
    st = Q.eval_sampling_contexts()
    score_items(d / "samples.jsonl", items[: Q.N_SAMPLED_ITEMS],
                sample_unit(backend, model, st, Q.N_SAMPLES_EVAL, fr),
                lambda it: _hash(it, st, fr, ["samples", Q.N_SAMPLES_EVAL]))
    done = {"model": model, "n_items": len(items), "framing": fr, "params_sha256": params.sha256,
            "files": {p.name: LSS.file_sha(p) for p in sorted(d.glob("*.jsonl"))}}
    write_atomic(d / "DONE.json", done)
    return done


# ----------------------------------------------------------------------------- the torch backend (cluster)


class TorchBackend:
    def __init__(self, tok: Any, model: Any, spec: Spec, use_prefix_cache: bool = True):
        self.tok, self.model, self.spec = tok, model, spec
        self.device = LSS.gpu_name()
        self.use_prefix_cache = use_prefix_cache
        self.gen_cache = True
        self.last_logits_only = spec.tag in GEN.LAST_LOGITS_ONLY     # D3: Gemma-4-31B only
        self._cands = None
        self._eot = None

    def yn(self, msgs):
        from wf.research.ls import encode as LE
        ids, self._cands = LE.encode(self.tok, self.spec, msgs, self._cands)
        return LSS.forward_last(self.model, ids, self._cands)

    def tails(self, item, msgs, strings):
        E.encode_prompt(self.tok, self.spec, msgs)
        out, eots = {}, set()
        for s in strings:
            t, e = E.reply_tokens(self.tok, self.spec, msgs, s)
            out[s] = t
            eots.add(e)
        if len(eots) != 1 or None in eots:
            raise SystemExit(f"{self.spec.tag}: end-of-turn token missing or not unique: {eots}")
        self._eot = next(iter(eots))
        return out, self._eot

    def _score_full(self, ids: list[int], tail: list[int], eot: int) -> dict:
        import torch
        dev = next(self.model.parameters()).device
        seq = ids + tail + [eot]
        with torch.no_grad():
            lg = self.model(input_ids=torch.tensor([seq], device=dev), use_cache=False).logits[0].float()
        lp = torch.log_softmax(lg[len(ids) - 1: len(seq) - 1], dim=-1)
        tok_lp = [float(lp[i, x]) for i, x in enumerate(tail + [eot])]
        cum = list(np.cumsum(tok_lp[:-1]))
        return {"lp": cum[-1], "lp_eot": tok_lp[-1], "cum": [float(c) for c in cum]}

    def _score_cached(self, ids: list[int], tails: dict[str, list[int]], eot: int) -> dict:
        import torch
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
            past, last = out.past_key_values, out.logits[0, -1].float()
            res = {}
            for s, tail in tails.items():
                seq = tail + [eot]
                o2 = self.model(input_ids=torch.tensor([seq[:-1]], device=dev), past_key_values=past, use_cache=True)
                lg = torch.cat([last[None], o2.logits[0].float()], 0)
                past.crop(len(ids))
                lp = torch.log_softmax(lg, dim=-1)
                tok_lp = [float(lp[i, x]) for i, x in enumerate(seq)]
                cum = list(np.cumsum(tok_lp[:-1]))
                res[s] = {"lp": float(cum[-1]), "lp_eot": tok_lp[-1], "cum": [float(c) for c in cum]}
        return res

    def reply_full(self, msgs, tails, eot):
        ids = E.encode_prompt(self.tok, self.spec, msgs)
        return {s: self._score_full(ids, t, eot) for s, t in tails.items()}

    def reply_cached(self, msgs, tails, eot):
        return self._score_cached(E.encode_prompt(self.tok, self.spec, msgs), tails, eot)

    def reply(self, msgs, tails, eot):
        """The smoke's decision applies to every prompt of the model: a cache failure after a passed smoke stops the
        job (a mix of cached and full-pass scores within one model is not allowed)."""
        if self.use_prefix_cache:
            try:
                return self.reply_cached(msgs, tails, eot)
            except Exception as e:  # noqa: BLE001
                raise Refused("prefix_cache", f"prefix cache failed after a passed smoke ({e!r}); rerun the smoke") from e
        return self.reply_full(msgs, tails, eot)

    def token_gate(self, prompts, success=None, failure=None):
        return E.reply_gate(self.tok, self.spec, prompts, [Q.S0] if success is None else success,
                            [Q.F0] if failure is None else failure)

    def greedy_ids(self, msgs, use_cache: bool):
        ids = E.encode_prompt(self.tok, self.spec, msgs)
        return GEN.generate(self.model, ids, n=1, sample=False, stop=self._stop(msgs), use_cache=use_cache,
                            last_logits_only=self.last_logits_only)[0]

    def _stop(self, msgs):
        if self._eot is None:
            _, self._eot = E.reply_tokens(self.tok, self.spec, msgs, Q.F0)
        return E.stop_ids(self.tok, self._eot)

    def sample(self, msgs, n, seed):
        ids = E.encode_prompt(self.tok, self.spec, msgs)
        seqs = self._gen(ids, n=n, sample=True, stop=self._stop(msgs), seed=seed)
        return [self.tok.decode(s, skip_special_tokens=True) for s in seqs]

    def _gen(self, ids, seed=None, **kw):
        """Generation with the KV cache when the smoke found cached and uncached greedy decoding equal, else full
        passes; with the cache, any exception falls back to full passes for that call (same seed, same draws)."""
        kw["last_logits_only"] = self.last_logits_only
        if self.gen_cache:
            return GEN.generate_safe(self.model, ids, seed=seed, **kw)[0]
        dev = next(self.model.parameters()).device
        gen = GEN.make_generator(seed, dev) if seed is not None else None
        return GEN.generate(self.model, ids, use_cache=False, generator=gen, **kw)

    def greedy(self, msgs):
        ids = E.encode_prompt(self.tok, self.spec, msgs)
        seqs = self._gen(ids, n=1, sample=False, stop=self._stop(msgs))
        return self.tok.decode(seqs[0], skip_special_tokens=True)

    def gc(self, msgs, seed):
        ids = E.encode_prompt(self.tok, self.spec, msgs)
        dev = next(self.model.parameters()).device
        draws = GEN.one_token_draws(self.model, ids, G.GC_DRAWS, G.GC_BATCH, GEN.make_generator(seed, dev),
                                    last_logits_only=self.last_logits_only)
        return draws, GEN.next_token_probs(self.model, ids)


def run(backend: Any, model: str, out: Path, params: PR.Params, stage: str, meta: dict) -> Any:
    if model not in params.model_tags:
        raise SystemExit(f"{model} is not in MODELS = {params.models}")
    if model in params.not_run_hardware():
        raise SystemExit(f"{model}: not run (hardware) under CARD_80GB = none")
    st = PR.model_status(out.parent, model, params, complete=False)
    if PR.is_refused(st):
        raise SystemExit(f"{model}: status is {st!r}; a refused model is not scored again")
    if stage not in ("smoke", "practice", "evaluation"):
        raise SystemExit(f"unknown stage {stage}")
    check_meta(out, {**meta, "model": model, "params_sha256": params.sha256, "gpu": backend.device})
    try:
        if stage == "smoke":
            return stage_smoke(backend, model, out, params.items)
        apply_smoke(backend, out)
        if stage == "practice":
            return stage_practice(backend, model, out, params)
        return stage_evaluation(backend, model, out, params)
    except Refused as e:
        PR.mark_refused(out.parent, model, e.check, {"stage": stage, "message": str(e)}, params)
        raise


def set_aside(root: Path, model: str, reason: str) -> Path:
    """Section 10 "restart from scratch" (another GPU type, or a logged deviation fix): move RUN/<model>/ to
    RUN/<model>.superseded-<UTC> and log it in RUN/set_aside.log. Nothing is deleted."""
    import datetime
    src = Path(root) / model
    if not src.is_dir():
        raise SystemExit(f"{src}: nothing to set aside")
    if not reason.strip():
        raise SystemExit("a reason is required")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = src.with_name(f"{model}.superseded-{stamp}")
    src.rename(dst)
    with open(Path(root) / "set_aside.log", "a") as f:
        f.write(json.dumps({"model": model, "moved_to": dst.name, "utc": stamp, "reason": reason}) + "\n")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsq.score")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--stage", default=None, choices=("smoke", "practice", "evaluation"))
    ap.add_argument("--expect-gpu", default=None, choices=sorted(GPU_NAMES),
                    help="refuse unless the device name is exactly the pinned name of this card")
    ap.add_argument("--set-aside", default=None, metavar="REASON", help="move RUN/<model>/ aside (section 10)")
    a = ap.parse_args(argv)
    params = PR.load(a.params)
    if a.set_aside is not None:
        print(set_aside(Path(a.root), a.model, a.set_aside))
        return 0
    if a.stage is None:
        raise SystemExit("--stage is required")
    spec = ROSTER[a.model]
    tok, model, load_info = LSS.load_model(spec)
    be = TorchBackend(tok, model, spec)
    if a.expect_gpu and be.device != GPU_NAMES[a.expect_gpu]:
        raise SystemExit(f"device {be.device!r} is not the pinned {GPU_NAMES[a.expect_gpu]!r}")
    meta = {"revision": spec.revision, "commit": LSS.git_state(), "env": LSS.environment(model),
            "load": load_info, "params": params.record()}
    out = Path(a.root) / a.model
    res = run(be, a.model, out, params, a.stage, meta)
    print(json.dumps(res if isinstance(res, dict) else {}, default=str)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
