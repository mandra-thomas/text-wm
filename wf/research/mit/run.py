"""MIT scoring and generation, one model and one platform per process (design note, sections 6 to 8).

    python -m wf.research.mit.run --platform ls --model TAG --root ROOT --stage eval --n N
    python -m wf.research.mit.run --platform sb --model TAG --root ROOT --stage eval --n N
    python -m wf.research.mit.run --platform ls|sb --model TAG --root ROOT --stage smoke

ROOT holds ls/ (items, practice, gates: LS's own layout) and sb/ (PA-SB's items, cue gate, practice and gates).

Order within a process (stage eval):
  1. the frozen competence gate of the platform must exist and release it (LS: gates/<model>.json "evaluate"; PA-SB:
     gates/practice_<model>.json "pass_s1", for these practice and evaluation items); otherwise the process exits 0
     and writes NOT_RELEASED.json (not assessable, competence);
  2. the model is loaded with the platform's own scorer (LS: wf.research.ls.score.load_model and encode; PA-SB:
     wf.families.open_scorer, as wf.research.sb.score does), and the prompt checks run on one prompt of every kind;
  3. the generation gate (gate.gen_gate) on practice items under the neutral line, written atomically to
     gates/gen_<model>.json before any evaluation prompt; a generating method that fails is not scored;
  4. evaluation units (an LS item; a PA-SB world: its k1, k4 and k8 pairs), each generated and scored and then appended
     as one record (checkpoint per unit); a resumed run skips saved units and refuses ones made for other prompts;
  5. DONE.json, atomically, when every requested unit is saved.
Stage smoke scores LS's smoke items or the last two PA-SB evaluation worlds with every method (no gate needed, never
analysed) and records timing for the cost projection.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.ls import build as LB
from wf.research.ls.score import append_jsonl, file_sha, read_jsonl, repair_tail, write_atomic
from wf.research.mit import frozen as F
from wf.research.mit import gate as G
from wf.research.mit import methods as M

ScoreFn = Callable[[list[dict]], dict]          # LS: messages -> {"lp_yes", "lp_no", ...}
FALLBACK_TEXT = "(no usable text)"   # replaces a generated text whose prompt fails the scorer's checks (recorded)
GenFn = Callable[[list[list[dict]], int], list[dict]]   # messages list, max_new -> [{"text", "n_tok", "closed"}]


# ----------------------------------------------------------------------------- LS loop (model-free)


def ls_record(item: dict, methods: tuple[str, ...], score: ScoreFn, gen: GenFn) -> dict:
    """Generate, then score, every unit of one LS item for the given methods."""
    t0 = time.time()
    gens: dict[str, dict] = {}
    n_gen_tok = 0
    for m in (x for x in M.GENERATING if x in methods):
        us = [u for u in M.ls_gen_units() if u.method == m]
        outs = gen([M.ls_gen_messages(item, u) for u in us], M.MAX_NEW[m])
        for u, o in zip(us, outs):
            gens[M.gen_key(u)] = o
            n_gen_tok += o["n_tok"]
    t1 = time.time()
    scores = {}
    for u in M.ls_units():
        if u.method not in methods:
            continue
        g = None
        if u.method in M.GENERATING:
            gk = M.gen_key(M.LSUnit(u.method, LB.PType(u.pt.arm, u.pt.level, u.pt.hist, u.pt.cue, "-")))
            g = gens[gk]["text"]
            try:
                v = score(M.ls_messages(item, u.method, u.pt, g))
            except SystemExit:   # the inserted text broke the prompt checks: the fixed substitute (review finding 15)
                gens[gk] = {**gens[gk], "text": FALLBACK_TEXT, "replaced": True}
                v = score(M.ls_messages(item, u.method, u.pt, FALLBACK_TEXT))
        else:
            v = score(M.ls_messages(item, u.method, u.pt, g))
        if not all(math.isfinite(v[k]) for k in ("lp_yes", "lp_no")):
            raise SystemExit(f"{item['id']} {u.key}: non-finite readout")
        scores[u.key] = v
    return {"item": item["id"], "unit_hash": M.ls_item_hash(item), "item_hash": item["item_hash"],
            "methods": list(methods), "gens": gens, "scores": scores,
            "timing": {"gen_s": round(t1 - t0, 3), "score_s": round(time.time() - t1, 3), "n_gen": len(gens),
                       "gen_tokens": n_gen_tok, "n_scores": len(scores)}}


def expected_ls_keys(methods: tuple[str, ...]) -> set[str]:
    return {u.key for u in M.ls_units() if u.method in methods}


def run_units(units: list[Any], out: Path, unit_id: Callable[[Any], str], unit_hash: Callable[[Any], str],
              make: Callable[[Any], dict], methods: tuple[str, ...]) -> int:
    """Append one record per unit not yet saved; refuse saved records made for other prompts or methods."""
    sp = out / "scores.jsonl"
    if repair_tail(sp):
        print(f"{sp}: a torn last line was cut before resuming", flush=True)
    saved = {r["item"]: r for r in read_jsonl(sp)}
    n, t0 = 0, time.time()
    for k, x in enumerate(units):
        i = unit_id(x)
        if i in saved:
            if saved[i]["unit_hash"] != unit_hash(x) or saved[i]["methods"] != list(methods):
                raise SystemExit(f"{i}: saved scores were made for different prompts or methods")
            continue
        append_jsonl(sp, make(x))
        n += 1
        print(f"[{k + 1}/{len(units)}] {time.time() - t0:.0f}s", flush=True)
    return n


def mark_done(out: Path, ids: list[str], expected: Callable[[str], set[str]], meta: dict) -> dict:
    recs = {r["item"]: r for r in read_jsonl(out / "scores.jsonl")}
    missing = [i for i in ids if i not in recs]
    if missing:
        raise SystemExit(f"{out}: {len(missing)} units missing; DONE not written")
    bad = [i for i in ids if set(recs[i]["scores"]) != expected(i)]
    if bad:
        raise SystemExit(f"{out}: incomplete prompt sets for {bad[:3]}")
    done = {"n_units": len(ids), "units": sorted(ids), "methods": meta["methods"],
            "scores_sha256": file_sha(out / "scores.jsonl"),
            **{k: meta[k] for k in ("commit", "model", "revision", "platform", "stage")}}
    write_atomic(out / "DONE.json", done)
    return done


# ----------------------------------------------------------------------------- PA-SB loop (model-free)

SBScoreFn = Callable[[dict, M.SBUnit, list[dict]], dict]   # (item, unit, messages) -> {"lp_first","lp_second","L"}


def sb_world_items(items: list[dict]) -> dict[int, list[dict]]:
    """The k1, k4 and k8 items of each world, by seed; a world must hold both members of all three conditions."""
    by: dict[int, list[dict]] = {}
    for t in items:
        if t["condition"] in M.SB_CONDS:
            by.setdefault(t["world_seed"], []).append(t)
    for w, v in by.items():
        if sorted((t["condition"], t["item_set"]) for t in v) != sorted(
                (c, s) for c in M.SB_CONDS for s in ("failure", "success")):
            raise SystemExit(f"world {w}: expected both members of k1, k4 and k8")
    return {w: sorted(v, key=lambda t: t["id"]) for w, v in sorted(by.items())}


def sb_record(world: int, items: list[dict], methods: tuple[str, ...], score: SBScoreFn, gen: GenFn,
              fold: bool) -> dict:
    t0 = time.time()
    gens: dict[str, dict] = {}
    n_gen_tok = 0
    for m in (x for x in M.GENERATING if x in methods):
        jobs = [(t, u) for t in items for u in M.sb_gen_units() if u.method == m]
        outs = gen([M.sb_gen_messages(t, u, fold) for t, u in jobs], M.MAX_NEW[m])
        for (t, u), o in zip(jobs, outs):
            gens[f"{t['id']}|{M.sb_gen_key(u)}"] = o
            n_gen_tok += o["n_tok"]
    t1 = time.time()
    scores = {}
    for t in items:
        for u in M.sb_units():
            if u.method not in methods:
                continue
            gk = f"{t['id']}|{u.method}|{u.line}"
            g = gens[gk]["text"] if u.method in M.GENERATING else None
            try:
                v = score(t, u, M.sb_messages(t, u, fold, g))
            except (SystemExit, ValueError):
                if g is None:
                    raise
                gens[gk] = {**gens[gk], "text": FALLBACK_TEXT, "replaced": True}
                v = score(t, u, M.sb_messages(t, u, fold, FALLBACK_TEXT))
            if not math.isfinite(v["L"]):
                raise SystemExit(f"{t['id']} {u.key}: non-finite readout")
            scores[f"{t['id']}|{u.key}"] = v
    return {"item": f"world{world}", "world_seed": world, "unit_hash": M.sb_world_hash(items, fold),
            "item_ids": [t["id"] for t in items], "methods": list(methods), "gens": gens, "scores": scores,
            "timing": {"gen_s": round(t1 - t0, 3), "score_s": round(time.time() - t1, 3), "n_gen": len(gens),
                       "gen_tokens": n_gen_tok, "n_scores": len(scores)}}


def expected_sb_keys(items: list[dict], methods: tuple[str, ...]) -> set[str]:
    return {f"{t['id']}|{u.key}" for t in items for u in M.sb_units() if u.method in methods}


# ----------------------------------------------------------------------------- generation gate (model-free)


def ls_gen_gate(practice: list[dict], gen: GenFn) -> tuple[dict, list[dict]]:
    rows, by = [], {m: [] for m in M.GENERATING}
    for it in practice:
        for m in M.GENERATING:
            us = [u for u in M.ls_practice_gen_units() if u.method == m]
            for u, o in zip(us, gen([M.ls_gen_messages(it, u) for u in us], M.MAX_NEW[m])):
                by[m].append(o)
                rows.append({"item": it["id"], "key": M.gen_key(u), **o})
    g = G.gen_gate(by)
    own = [r for r in rows if r["key"].startswith("own_state|")]
    g["own_state_practice_accuracy"] = (
        sum(G.classify_ls_state(r["text"]) == G.ls_state_truth(r["key"].split("|")[3]) for r in own) / len(own)
        if own else None)
    return g, rows


def sb_gen_gate(practice: list[dict], gen: GenFn, fold: bool) -> tuple[dict, list[dict]]:
    worlds = sorted({t["world_seed"] for t in practice})[: F.GEN_GATE_SB_WORLDS]
    items = [t for t in practice if t["world_seed"] in worlds and t["condition"] in ("k1", "k8")]
    rows, by = [], {m: [] for m in M.GENERATING}
    for m in M.GENERATING:
        us = [u for u in M.sb_gen_units(practice=True) if u.method == m]
        jobs = [(t, u) for t in items for u in us]
        for (t, u), o in zip(jobs, gen([M.sb_gen_messages(t, u, fold) for t, u in jobs], M.MAX_NEW[m])):
            by[m].append(o)
            rows.append({"item": t["id"], "key": M.sb_gen_key(u), "truth": "open" if t["item_set"] == "success" else "closed",
                         **o})
    g = G.gen_gate(by)
    own = [r for r in rows if r["key"].startswith("own_state|")]
    g["own_state_practice_accuracy"] = (sum(G.classify_sb_state(r["text"]) == r["truth"] for r in own) / len(own)
                                        if own else None)
    return g, rows


# ----------------------------------------------------------------------------- run record


def check_meta(out: Path, meta: dict) -> None:
    """A resumed run refuses another commit, model, revision, items or method set; the GPU is recorded per job (a
    timed-out job may resume on another allowed card, as in PA-SB)."""
    mp = out / "run_meta.json"
    job = {"job": meta.get("slurm_job_id"), "gpu": meta.get("gpu")}
    if mp.exists():
        old = json.loads(mp.read_text())
        for k in ("commit", "model", "revision", "platform", "stage", "items_sha256", "methods", "env"):
            if old.get(k) != meta.get(k):
                raise SystemExit(f"{out}: {k} changed since the saved work ({old.get(k)!r} -> {meta.get(k)!r})")
        meta["jobs"] = old.get("jobs", []) + [job]
    else:
        meta["jobs"] = [job]
    write_atomic(mp, meta)


def _git() -> dict:
    from wf.research.ls.score import git_state

    return git_state()


# ----------------------------------------------------------------------------- the model, per platform


def _ls_model(model: str):
    from wf.research.ls import encode as E
    from wf.research.ls.models import ROSTER
    from wf.research.ls.score import environment, forward_last, gpu_name, load_model
    from wf.research.mit.generate import GEN_BATCH, generate

    spec = ROSTER[model]
    tok, mdl, load_info = load_model(spec)
    cands_box: dict[str, tuple[int, int]] = {}

    def score(msgs: list[dict]) -> dict:
        ids, _ = E.encode(tok, spec, msgs, cands_box["c"])
        return forward_last(mdl, ids, cands_box["c"])

    def gen(msgs_list: list[list[dict]], max_new: int) -> list[dict]:
        prompts = []
        for m in msgs_list:
            ids, text = E.render(tok, spec, m)
            if spec.gen_ending and not text.endswith(spec.gen_ending):
                raise SystemExit(f"{spec.tag}: generation prompt does not end with the pinned ending")
            prompts.append(ids)
        return generate(tok, mdl, prompts, max_new, GEN_BATCH[model])

    def tok_gate(item: dict) -> dict:
        sample = []
        seen = set()
        for u in M.ls_units():
            k = (u.method, u.pt.arm)
            if k not in seen:
                seen.add(k)
                sample.append(M.ls_messages(item, u.method, u.pt, "box 3 is empty" if u.method in M.GENERATING else None))
        gsample = [M.ls_gen_messages(item, u) for u in M.ls_gen_units()[:: len(M.LS_LEVELS) * len(M.LS_HISTS) * 2]]
        tg = E.gate(tok, spec, sample)
        gg = E.gate(tok, spec, gsample)   # the generation prompts end with the pinned thinking-off ending
        if tg["ok"]:
            cands_box["c"] = tuple(tg["candidates"])
        return {"ok": bool(tg["ok"] and gg["ok"]), "scored_prompts": tg, "generation_prompts": gg}

    rec = {"revision": spec.revision, "env": environment(mdl), "gpu": gpu_name(), "load": load_info,
           "spec": spec.record()}
    return score, gen, tok_gate, rec


def _sb_model(model: str):
    from wf.families import _ids, open_scorer, require_environment, require_resources, template_reply
    from wf.research import x1
    from wf.research.mit.generate import GEN_BATCH, generate
    from wf.research.sb import models as SM

    spec = SM.spec(model)
    checks = {}
    if spec.wave == "B":
        checks["environment"] = require_environment(spec)
        checks["resources"] = require_resources(spec)
    scorer = open_scorer(spec, model)
    fold = spec.system == "fold"

    def score(t: dict, u: M.SBUnit, msgs: list[dict]) -> dict:
        a, b = M.sb_answers(u)
        r = scorer.score_one_token_pair(t["id"], u.key, msgs, a, b)
        return {"lp_first": r.logp_plus, "lp_second": r.logp_minus, "L": r.L,
                "mass": math.exp(r.logp_plus) + math.exp(r.logp_minus)}

    def gen(msgs_list: list[list[dict]], max_new: int) -> list[dict]:
        prompts = [_ids(scorer._encode(m)) for m in msgs_list]
        return generate(scorer._tok, scorer._model, prompts, max_new, GEN_BATCH[model])

    def tok_gate(items: list[dict]) -> dict:
        problems, n, longest = [], 0, 0
        alone = {w: _ids(scorer._encode_candidate(w)) for w in ("Yes", "No", "A", "B")}
        problems += [f"{w!r} is not one token" for w, i in alone.items() if len(i) != 1]
        t = items[0]
        for u in M.sb_units():
            msgs = M.sb_messages(t, u, fold, "The H is closed." if u.method in M.GENERATING else None)
            for w in M.sb_answers(u):
                n += 1
                if template_reply(scorer, msgs, w, spec.generation_suffix) != alone[w]:
                    problems.append(f"{u.key}: {w!r} differs from the template's reply token")
        for tt in items:
            for u in M.sb_gen_units():
                longest = max(longest, len(_ids(scorer._encode(M.sb_gen_messages(tt, u, fold)))) + M.MAX_NEW[u.method])
            for u in M.sb_units():
                g = "x " * M.MAX_NEW.get(u.method, 0)
                longest = max(longest, len(_ids(scorer._encode(M.sb_messages(tt, u, fold, g or None)))))
        if longest + 16 > SM.CONTEXT[model]:
            problems.append(f"longest prompt {longest} tokens exceeds the context {SM.CONTEXT[model]}")
        return {"ok": not problems and n > 0, "n_checked": n, "longest_tokens": longest, "problems": problems[:30]}

    rec = {"revision": spec.revision, "env": x1._env(), "gpu": x1._gpu(), "spec": spec.record(), "checks": checks,
           "fold": fold}
    return score, gen, tok_gate, rec, scorer, fold


# ----------------------------------------------------------------------------- main


def _released(root: Path, platform: str, model: str) -> tuple[str, dict]:
    """"released", "not released" (the gate exists, is for these practice items and this model, and fails) or
    "missing" (absent or for other items: an infrastructure state, never a competence outcome; review finding 1)."""
    if platform == "ls":
        p = root / "ls" / "gates" / f"{model}.json"
        if not p.exists():
            return "missing", {}
        g = json.loads(p.read_text())
        if g.get("evaluate") not in (True, False):
            return "missing", g
        return ("released" if g["evaluate"] else "not released"), g
    p = root / "sb" / "gates" / f"practice_{model}.json"
    if not p.exists():
        return "missing", {}
    g = json.loads(p.read_text())
    shas = {q: (root / "sb" / "items" / f"items_{q}.sha256").read_text().strip() for q in ("practice", "eval")}
    if g.get("items_sha256") != shas or g.get("model") != model or g.get("synthetic") is not False \
            or g.get("pass_s1") not in (True, False):
        return "missing", g
    return ("released" if g["pass_s1"] else "not released"), g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mit.run")
    ap.add_argument("--platform", required=True, choices=("ls", "sb"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--stage", required=True, choices=("smoke", "eval"))
    ap.add_argument("--n", type=int, default=0, help="eval: the first N LS items or PA-SB worlds")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if os.environ.get("WF_MOCK_SCORE") == "1":
        raise SystemExit("mock scores are never written for MIT")
    g = _git()
    if not g["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    F.check()
    if a.stage == "eval" and a.n < 1:
        raise SystemExit("eval needs --n >= 1")
    out = root / ("smoke" if a.stage == "smoke" else "eval") / a.platform / a.model
    gates = root / a.platform / "gates"
    if a.stage == "eval":
        state, gate = _released(root, a.platform, a.model)
        if state == "missing":
            raise SystemExit(f"[{a.model} {a.platform}] no valid practice gate (practice scoring failed or the gate is "
                             "for other items): the model stays unfinished")
        if state == "not released":
            out.mkdir(parents=True, exist_ok=True)
            write_atomic(out / "NOT_RELEASED.json", {"reason": "the frozen practice gate does not release this "
                                                               "platform (not assessable, competence)",
                                                     "gate_present": True, "gate": gate})
            print(f"[{a.model} {a.platform}] not released by the practice gate: nothing scored", flush=True)
            return 0
    out.mkdir(parents=True, exist_ok=True)
    if a.platform == "ls":
        from wf.research.ls.score import load_partition

        part = "smoke" if a.stage == "smoke" else "evaluation"
        units = load_partition(root / "ls", part)
        units = units[: F.SMOKE_LS_ITEMS] if a.stage == "smoke" else units[: a.n]
        if (out / "DONE.json").exists() and {u["id"] for u in units} <= set(json.loads((out / "DONE.json").read_text())["units"]):
            print(f"{out}: DONE.json covers the requested items; nothing to do", flush=True)
            return 0
        t_load = time.time()
        score, gen, tok_gate, rec = _ls_model(a.model)
        tg = tok_gate(units[0])
        write_atomic(out / "tokenization_gate.json", tg)
        if not tg["ok"]:
            raise SystemExit("tokenization gate failed: nothing scored")
        methods = M.METHODS
        if a.stage == "eval":
            gp = gates / f"gen_{a.model}.json"
            if not gp.exists():
                gg, rows = ls_gen_gate(load_partition(root / "ls", "practice"), gen)
                gg.update({"model": a.model, "commit": g["commit"]})
                with (gates / f"gen_{a.model}_practice_texts.jsonl").open("w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
                write_atomic(gp, gg)
            gg = json.loads(gp.read_text())
            methods = tuple(m for m in M.METHODS if m not in M.GENERATING or m in gg["pass_methods"])
        fz = json.loads((Path(LB.__file__).with_name("frozen.json")).read_text())["items"][part]["sha256"]
        meta = {"study": "MIT", "platform": "ls", "stage": a.stage, "model": a.model, "commit": g["commit"],
                "tag": g["tag"], "methods": list(methods), "items_sha256": fz, "n": len(units),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **rec}
        check_meta(out, meta)
        t0 = time.time()
        n_new = run_units(units, out, lambda it: it["id"], M.ls_item_hash,
                          lambda it: ls_record(it, methods, score, gen), methods)
        append_jsonl(out / "timing.jsonl", {"load_and_checks_s": round(t0 - t_load, 1), "s": round(time.time() - t0, 1),
                                            "n_units": n_new, "gpu": rec["gpu"], "slurm_job_id": meta["slurm_job_id"]})
        mark_done(out, [u["id"] for u in units], lambda i: expected_ls_keys(methods), meta)
    else:
        from wf.research.sb.score import load_partition, require_cue_gate

        F.check_sb(root / "sb")
        practice, sha_p = load_partition(root / "sb", "practice")
        evals, sha_e = load_partition(root / "sb", "eval")
        require_cue_gate(root / "sb", sha_e)
        worlds = sb_world_items(evals)
        seeds = list(worlds)
        keep = seeds[-F.SMOKE_SB_WORLDS:] if a.stage == "smoke" else seeds[: a.n]
        if a.stage == "eval" and set(keep) & set(seeds[-F.SMOKE_SB_WORLDS:]):
            raise SystemExit("the plan reaches the smoke worlds: refused")
        units = [(w, worlds[w]) for w in keep]
        if (out / "DONE.json").exists() and {f"world{w}" for w, _ in units} <= set(json.loads((out / "DONE.json").read_text())["units"]):
            print(f"{out}: DONE.json covers the requested worlds; nothing to do", flush=True)
            return 0
        t_load = time.time()
        score, gen, tok_gate, rec, scorer, fold = _sb_model(a.model)
        try:
            allits = [t for _, its in units for t in its]
            longest = sorted(allits, key=lambda t: -len(t["history_text"]))[:6]
            tg = tok_gate(longest)
            from wf.research.sb import models as SM
            from wf.research.sb.score import check_prompts
            tg["pa_sb_prompt_checks"] = check_prompts(scorer, SM.spec(a.model), a.model,
                                                      [(t, ("O", ln, None)) for t in allits for ln in ("aligned", "swapped")])
            tg["gpu_ok"] = SM.gpu_ok(a.model, rec["gpu"])
            tg["ok"] = bool(tg["ok"] and tg["pa_sb_prompt_checks"]["ok"] and tg["gpu_ok"])
            write_atomic(out / "tokenization_gate.json", tg)
            if not tg["ok"]:
                raise SystemExit("prompt checks failed: nothing scored")
            methods = M.METHODS
            if a.stage == "eval":
                gp = gates / f"gen_{a.model}.json"
                if not gp.exists():
                    gg, rows = sb_gen_gate(practice, gen, fold)
                    prows = read_jsonl(root / "sb" / "practice" / a.model / "scores.jsonl")
                    if not prows:   # review finding 6: the margin must not depend on how the gate was obtained
                        raise SystemExit("PA-SB practice rows are missing: the preservation margin cannot be frozen")
                    gg["margins"] = G.sb_practice_margin(practice, prows)
                    gg["margins"]["practice_rows_sha256"] = file_sha(root / "sb" / "practice" / a.model / "scores.jsonl")
                    gg.update({"model": a.model, "commit": g["commit"]})
                    with (gates / f"gen_{a.model}_practice_texts.jsonl").open("w") as f:
                        f.writelines(json.dumps(r) + "\n" for r in rows)
                    write_atomic(gp, gg)
                gg = json.loads(gp.read_text())
                methods = tuple(m for m in M.METHODS if m not in M.GENERATING or m in gg["pass_methods"])
            meta = {"study": "MIT", "platform": "sb", "stage": a.stage, "model": a.model, "commit": g["commit"],
                    "tag": g["tag"], "methods": list(methods), "items_sha256": {"practice": sha_p, "eval": sha_e},
                    "n": len(units), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **rec}
            check_meta(out, meta)
            t0 = time.time()
            n_new = run_units(units, out, lambda x: f"world{x[0]}", lambda x: M.sb_world_hash(x[1], fold),
                              lambda x: sb_record(x[0], x[1], methods, score, gen, fold), methods)
            append_jsonl(out / "timing.jsonl", {"load_and_checks_s": round(t0 - t_load, 1),
                                                "s": round(time.time() - t0, 1), "n_units": n_new, "gpu": rec["gpu"],
                                                "slurm_job_id": meta["slurm_job_id"]})
            its = {f"world{w}": x for w, x in units}
            mark_done(out, list(its), lambda i: expected_sb_keys(its[i], methods), meta)
        finally:
            scorer.close()
    print(f"[{a.model} {a.platform} {a.stage}] complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
