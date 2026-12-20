"""EXP3 question-free scorer (design Sections 4-7, 12-14). One process scores one model, one stage, one shard.

  python -m wf.research.ds_pa.exp3_score --params <EXP3_parameters.md> --model <m> --stage {smoke,1,gates,2,g0final} \
      --items data/ds_pa/withlist_fresh_v1.jsonl.gz --out <run>/<model> [--shard i/n] [--stop-epoch T] \
      [--bridge-stored <archive>/research_2026-12/DSPA/runs/conf_withlist] [--gates <run>/<model>/gates_<m>.json]

Stages
  smoke  20 development states (sha `exp3|smoke|<sid>`), goal-blind scores, plus 10 working + 10 failing candidates
         of the G2 generation order decoded under every condition. Writes smoke_<model>.json: counts, timing, G0
         booleans, the GPU type and, for any generation-consistency violation, only its two gaps (sorted); the
         condition and token ids of a violation go to sealed/smoke_sealed_<model>.json. No score summaries.
  1      development games only: the yes/no bridge (shard 0), goal-blind scores of every development candidate, the
         G2 generation sample (150 working + 150 failing development candidates by sha `exp3|gen|<sid>|<action>`)
         under every condition of the addendum, each prompt also scored once for the consistency check.
  gates  CPU only, no model: reads the Stage 1 outputs of every shard and writes gates_<model>.json (exp3_gates):
         gate booleans only; shares and denominators by condition go to sealed/gates_sealed_<model>.json. Prints
         only booleans (Section 6, blinding; C19). Refused (exit 4) while exp3_gates.C4_UNTEMPLATED is unset (C16).
  g0final  CPU only: after the owner confirms a G0 failure is final (not a bug), writes
         g0_not_assessable_<model>.json from the g0_failed run metadata (--g0-final-reason required); the analysis
         then reports the model "not assessable (G0)", never "not run (budget)".
  2      only if gates_<model>.json says stage2_allowed: development scores of the other conditions and
         confirmatory scores of every condition.

Files in --out (the analysis layout, see exp3_analyze): scores_<model>_<part>_shardNN.jsonl (rows),
done_<model>_<part>_shardNN.jsonl (condition-aware done markers), gen_<model>_shardNN.jsonl (generation sample; read
only by the gate code), bridge_<model>.json, run_meta_<model>_<stage>_shardNN_<job>.json, gates_<model>.json.

Exit codes: 0 done; 2 refused (parameters, model not in MODELS, item sha, inputs); 3 clean time-limit stop
(resumable); 4 a design constant is unset (C4_UNTEMPLATED, gates stage); 5 G0 failure (token check, head check, leakage guard, generation consistency); 6 GPU type differs
from GPU_TYPE[model] or is unknown; 7 Stage 2 refused (gates missing or failed); 8 Stage 1 incomplete at `gates`.
Never prints scores or contrasts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from wf.research.ds_pa import exp3_bridge as B
from wf.research.ds_pa import exp3_params as PR
from wf.research.ds_pa import exp3_prompts as P
from wf.research.ds_pa import exp3_readout as R

ITEMS_SHA = "f48509b909874cdb8c85d66c66a3d619eace3c8b40c1f0ac39676349e2d1bea8"   # Section 3 scoring item file
EXIT_REFUSED, EXIT_STOP, EXIT_UNSET, EXIT_G0, EXIT_GPU, EXIT_STAGE2, EXIT_INCOMPLETE = 2, 3, 4, 5, 6, 7, 8
N_GEN, N_GEN_SMOKE, N_SMOKE_STATES = 150, 10, 20
SEALED_DIR = "sealed"          # condition-dependent G2 shares/counts, violation details; gate code and analysis only
G0_FINAL = "g0_not_assessable_{model}.json"   # explicit "not assessable (G0)" status of a model that failed G0 for good


def split_violations(v: list[dict]) -> tuple[list[dict], list[dict]]:
    """(public, sealed) parts of generation-consistency violations (Section 6; review round 2, finding 2). The public
    part keeps only the two gaps, sorted so that their order does not follow the condition order; the condition, the
    greedy first id and the scored argmax id are reply content by condition and go to the sealed part."""
    pub = sorted(({"first_gap": x["first_gap"], "top2_gap": x["top2_gap"]} for x in v),
                 key=lambda d: (d["top2_gap"], d["first_gap"]))
    return pub, [dict(x) for x in v]
DEV, CONF = "dev", "confirmatory"
READ_KEYS = ("L_F", "L_F_raw", "L_R", "L_R_raw", "L_full", "L_full_raw", "L_YN", "L_YN_raw", "p_N", "p_Y", "p_T",
             "p_off")


class Refused(SystemExit):
    def __init__(self, code: int, msg: str):
        print(f"EXP3 scorer refused (exit {code}): {msg}", file=sys.stderr, flush=True)
        super().__init__(code)


# ------------------------------------------------------------------------------------------------ small io
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _order(*parts: str) -> str:
    return hashlib.sha256("|".join(("exp3",) + parts).encode()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    """Rows of a JSONL file; a torn last line (time-limit kill mid-write) is dropped."""
    if not p.is_file():
        return []
    out = []
    for ln in p.read_text().splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def append_jsonl(p: Path, rows: list[dict]) -> None:
    if rows:
        with open(p, "a") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())


def write_atomic(p: Path, obj: Any) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)


def load_items(path: Path, check_sha: bool = True) -> list[dict]:
    if not path.is_file():
        raise Refused(EXIT_REFUSED, f"item file {path} does not exist")
    if check_sha and sha256_file(path) != ITEMS_SHA:
        raise Refused(EXIT_REFUSED, f"{path}: sha256 differs from the frozen scoring item file")
    return [json.loads(l) for l in gzip.open(path, "rt") if l.strip()]


def shard_states(states: list[dict], i: int, n: int) -> list[dict]:
    """Round-robin by sorted game id, as the committed yes/no scorer (a game's states stay together)."""
    games = sorted({str(s["game_id"]) for s in states})
    mine = {g for k, g in enumerate(games) if k % n == i}
    return [s for s in states if str(s["game_id"]) in mine]


# ------------------------------------------------------------------------------------------------ samples
def smoke_states(items: list[dict]) -> list[dict]:
    dev = [s for s in items if s["partition"] == DEV]
    return sorted(dev, key=lambda s: _order("smoke", s["state_id"]))[:N_SMOKE_STATES]


def gen_sample(items: list[dict], n: int = N_GEN) -> list[tuple[dict, dict]]:
    """n working + n failing development candidates, each ordered by sha256 of `exp3|gen|<sid>|<action>`."""
    pool = sorted(((s, c) for s in items if s["partition"] == DEV for c in s["cands"]),
                  key=lambda p: _order("gen", p[0]["state_id"], p[1]["action"]))
    w = [p for p in pool if p[1]["works"]][:n]
    f = [p for p in pool if not p[1]["works"]][:n]
    return w + f


# ------------------------------------------------------------------------------------------------ scorer access
def _ctx(scorer: Any, state: dict, cand: dict, cond: str) -> None:
    f = getattr(scorer, "set_context", None)        # mock only; QFScorer has no such method
    if f is not None:
        f(state, cand, cond)


def score_one(scorer: Any, state: dict, cand: dict, cond: str) -> tuple[dict, list[int]]:
    msgs = P.build_messages(state, cand["action"], cond)
    _ctx(scorer, state, cand, cond)
    ids = scorer.prompt_ids(msgs)
    return scorer.score_ids(ids), ids


def make_row(model: str, state: dict, ci: int, cand: dict, cond: str, r: dict, env: dict, stage: str) -> dict:
    row = {"key": P.score_key(state["state_id"], cand["action"], cond), "state_id": state["state_id"],
           "game_id": str(state["game_id"]), "partition": state["partition"], "cond": cond,
           "cand_id": str(cand.get("cand_id", ci)), "action": cand["action"], "model": model,
           "L": r["L_F"], "L_raw": r["L_F_raw"], "stage": stage, **env}
    for k in READ_KEYS:
        row[k] = r[k]
    return row


# ------------------------------------------------------------------------------------------------ G0
def g0_record(scorer: Any, states: list[dict], conds: list[str]) -> dict[str, Any]:
    """Leakage guards over every query of the job, the token check and the float32 head check (Section 7)."""
    n, leak = 0, None
    for s in states:
        for c in s["cands"]:
            for cd in conds:
                try:
                    P.build_messages(s, c["action"], cd)
                except P.LeakageError as exc:
                    leak = f"{s['state_id']}|{c['action']}|{cd}: {exc}"
                    break
                n += 1
            if leak:
                break
        if leak:
            break
    g0: dict[str, Any] = {"leakage": {"ok": leak is None, "n_checked": n, "error": leak}}
    sample = []
    for s in states[:3]:
        for cd in conds:
            sample.append(P.build_messages(s, s["cands"][0]["action"], cd))
    g0["tokens"] = scorer.g0_tokens(sample) if sample else {"ok": False, "reasons": ["no sample prompts"]}
    if not g0["tokens"].get("ok"):
        g0["head"] = {"ok": False, "skipped": "token check failed"}
        return g0
    ids = []
    for s in states[:8]:
        _ctx(scorer, s, s["cands"][0], conds[0])
        ids.append(scorer.prompt_ids(P.build_messages(s, s["cands"][0]["action"], conds[0])))
    g0["head"] = scorer.head_check(ids)
    return g0


def g0_ok(g0: dict) -> bool:
    return all((g0.get(k) or {}).get("ok", False) for k in ("leakage", "tokens", "head"))


# ------------------------------------------------------------------------------------------------ resume
class Part:
    """One resumable part of a job: rows file + condition-aware done markers (unit = state or state|action)."""

    def __init__(self, out: Path, model: str, part: str, shard: str, unit: Callable[[dict], str],
                 rows_name: str | None = None):
        self.scores = out / (rows_name or f"scores_{model}_{part}_shard{shard}.jsonl")
        self.done = out / f"done_{model}_{part}_shard{shard}.jsonl"
        self.out, self.model, self.part, self.unit = out, model, part, unit
        self.have: dict[str, set[str]] = {}
        for f in sorted(out.glob(f"done_{model}_{part}_shard*.jsonl")):
            for r in read_jsonl(f):
                self.have.setdefault(r["unit"], set()).update(r["conds"])
        # Rows written before a stop but not covered by a done marker are dropped (re-scored on resume).
        n_lines = len([l for l in self.scores.read_text().splitlines() if l.strip()]) if self.scores.is_file() else 0
        rows = read_jsonl(self.scores)
        keep = [r for r in rows if r["cond"] in self.have.get(self.unit(r), set())]
        if len(keep) != n_lines or (n_lines and not self.scores.read_text().endswith("\n")):
            tmp = self.scores.with_name(self.scores.name + ".tmp")
            tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
            os.replace(tmp, self.scores)
        self.dropped = n_lines - len(keep)

    def todo(self, unit: str, conds: list[str]) -> list[str]:
        return [c for c in conds if c not in self.have.get(unit, set())]

    def commit(self, unit: str, rows: list[dict], conds: list[str], extra: dict | None = None) -> None:
        append_jsonl(self.scores, rows)
        append_jsonl(self.done, [{"unit": unit, "conds": sorted(conds), "n": len(rows), "time": int(time.time()),
                                  **(extra or {})}])
        self.have.setdefault(unit, set()).update(conds)


def _unit_state(r: dict) -> str:
    return r["state_id"]


def _unit_cand(r: dict) -> str:
    return f"{r['state_id']}|{r['action']}"


class Clock:
    """Time-limit stop. `stop_after_units` (tests only) simulates the limit deterministically after N units."""

    def __init__(self, stop_epoch: float, stop_after_units: int = 0):
        self.stop_epoch, self.left = stop_epoch, (stop_after_units or None)

    def expired(self) -> bool:
        if self.left is not None:
            if self.left <= 0:
                return True
            self.left -= 1
        return self.stop_epoch > 0 and time.time() >= self.stop_epoch


# ------------------------------------------------------------------------------------------------ parts
def score_states(scorer, model, part: Part, states, conds, env, stage, clock) -> dict[str, Any]:
    n_q, t_s, stopped = 0, 0.0, False
    for s in states:
        todo = part.todo(s["state_id"], conds)
        if not todo:
            continue
        if clock.expired():
            stopped = True
            break
        t0 = time.monotonic()
        rows = []
        for ci, c in enumerate(s["cands"]):
            for cd in todo:
                r, _ = score_one(scorer, s, c, cd)
                rows.append(make_row(model, s, ci, c, cd, r, env, stage))
        t_s += time.monotonic() - t0
        part.commit(s["state_id"], rows, todo)
        n_q += len(rows)
    return {"queries": n_q, "score_seconds": round(t_s, 3), "stopped": stopped}


def gen_part(scorer, model, part: Part, sample, conds, env, stage, clock) -> dict[str, Any]:
    """G2 generation sample: greedy reply + one scoring pass per prompt (consistency). Stops at a violation."""
    n, t_g, stopped, violations = 0, 0.0, False, []
    for s, c in sample:
        unit = f"{s['state_id']}|{c['action']}"
        todo = part.todo(unit, conds)
        if not todo:
            continue
        if clock.expired():
            stopped = True
            break
        rows = []
        for cd in todo:
            r, ids = score_one(scorer, s, c, cd)
            t0 = time.monotonic()
            g = scorer.generate(ids)
            t_g += time.monotonic() - t0
            ok = R.gen_consistency(g["first_id"], r["argmax_id"], r["top2_gap"])
            row = {"cond": cd, "state_id": s["state_id"], "action": c["action"], "works": bool(c["works"]),
                   "reply": g["reply"], "first_id": g["first_id"], "first_gap": g["first_gap"],
                   "argmax_id": r["argmax_id"], "top2_gap": r["top2_gap"], "top5": r.get("top5"),
                   "L_F_raw": r["L_F_raw"], "n_new": g["n_new"], "consistent": bool(ok), "model": model,
                   "stage": stage, **env}
            rows.append(row)
            if not ok:
                violations.append({k: row[k] for k in ("cond", "first_id", "argmax_id", "first_gap", "top2_gap")})
        part.commit(unit, rows, todo)
        n += len(rows)
        if violations:
            break
    return {"replies": n, "gen_seconds": round(t_g, 3), "stopped": stopped, "violations": violations}


def bridge_part(scorer, model: str, items: list[dict], stored: Path, gpu: str, out: Path) -> dict[str, Any]:
    f = out / f"bridge_{model}.json"
    if f.is_file():
        return json.loads(f.read_text())
    smp = B.sample_bridge(B.load_stored(stored, model), model, gpu)
    by = {(s["state_id"], c["action"]): (s, c) for s in items for c in s["cands"]}

    def rescore(rows: list[dict]) -> dict[str, Any]:
        new = {}
        for r in rows:
            s, c = by[(r["state_id"], r["action"])]
            _ctx(scorer, s, c, "bridge")
            new[r["key"]] = scorer.yn_score(P.bridge_messages(s, r["action"]))
        return B.compare(new, rows)

    rec: dict[str, Any] = {"status": smp["status"], "matched_shards": smp["matched_shards"], "gpu_type": gpu}
    rec["main"] = rescore(smp["main"]) if smp["main"] else {"n": 0, "ok": False}
    rec["descriptive"] = {str(sh): rescore(rows) for sh, rows in smp["descriptive"].items()}
    rec["ok"] = bool(smp["status"] == "matched" and rec["main"].get("ok"))
    write_atomic(f, rec)
    return rec


# ------------------------------------------------------------------------------------------------ gates stage
def run_gates(params: dict, model: str, out: Path, items: list[dict], eval_path: Path | None,
              check_sha: bool = True) -> dict[str, Any]:
    from wf.research.ds_pa import exp3_analyze as A
    from wf.research.ds_pa import exp3_gates as GT

    if GT.C4_UNTEMPLATED is None or GT.C4_UNTEMPLATED not in GT.C4_UNTEMPLATED_OPTIONS:
        raise Refused(EXIT_UNSET, f"exp3_gates.C4_UNTEMPLATED={GT.C4_UNTEMPLATED!r}: criterion 4 for verbs without a "
                                  f"template is not fixed; the owner sets it in the {GT.C4_UNTEMPLATED_SOURCE} and "
                                  f"in the code constant before the freeze tag (one of {GT.C4_UNTEMPLATED_OPTIONS})")
    if (out / G0_FINAL.format(model=model)).is_file():
        raise Refused(EXIT_REFUSED, f"{model} is marked not assessable (G0); the gates are not evaluated")
    ev = A.load_eval(eval_path or A.EVAL_PATH, check_sha)
    dev = [s for s in ev if s["partition"] == DEV]
    rows = [r for f in sorted(out.glob(f"scores_{model}_s1dev_shard*.jsonl")) for r in read_jsonl(f)]
    blind = {rd: {(r["state_id"], r["action"]): r[rd] for r in rows if r["cond"] == "blind"}
             for rd in ("L_F", "L_full", "L_YN")}
    need = {(s["state_id"], c["action"]) for s in dev for c in s["cands"]}
    gen = [r for f in sorted(out.glob(f"gen_{model}_shard*.jsonl")) for r in read_jsonl(f)]
    want_gen = {(s["state_id"], c["action"], cd) for s, c in gen_sample(items) for cd in params["conds"]}
    have_gen = {(r["state_id"], r["action"], r["cond"]) for r in gen}
    metas = [json.loads(f.read_text()) for f in sorted(out.glob(f"run_meta_{model}_1_shard*.json"))]
    metas = [m for m in metas if m.get("g0")]
    missing = []
    if not need <= set(blind["L_F"]):
        missing.append(f"development goal-blind scores {len(need & set(blind['L_F']))}/{len(need)}")
    if not want_gen <= have_gen:
        missing.append(f"generation sample {len(want_gen & have_gen)}/{len(want_gen)}")
    if not (out / f"bridge_{model}.json").is_file():
        missing.append("bridge")
    if not metas:
        missing.append("Stage 1 run metadata with a G0 record")
    if missing:
        raise Refused(EXIT_INCOMPLETE, f"Stage 1 incomplete for {model}: {'; '.join(missing)}")
    toks = [m["g0"]["tokens"] for m in metas]
    same = len({(t.get("nothing_id"), t.get("you_id"), tuple(t.get("T_ids") or [])) for t in toks}) == 1
    g0 = {"tokens": {**toks[0], "ok": all(t.get("ok") for t in toks) and same, "same_across_jobs": same},
          "head": {"ok": all(m["g0"]["head"].get("ok") for m in metas)},
          "leakage": {"ok": all(m["g0"]["leakage"].get("ok") for m in metas)},
          "gen_consistency": {"ok": all(r["consistent"] for r in gen), "n": len(gen),
                              "violations": sum(not r["consistent"] for r in gen)}}
    gen_eval = [{**r, "works": r["works"]} for r in gen if (r["state_id"], r["action"], r["cond"]) in want_gen]
    g, sealed = GT.split_sealed(GT.evaluate(g0, dev, blind, gen_eval, params["conds"]))
    # Descriptive only (Section 7): share of on-format replies whose class agrees with the sign of L_F. Per condition
    # it comes close to the failure-reply share, so it is sealed with the counts (Section 6, blinding).
    agree = {}
    for cd in params["conds"]:
        on = [r for r in gen_eval if r["cond"] == cd and R.classify(r["reply"]) != "off"]
        agree[cd] = (sum((R.classify(r["reply"]) == "success") == (r["L_F_raw"] > 0) for r in on) / len(on)
                     if on else None)
    sealed["class_sign_agreement_descriptive"] = agree
    g["model"], g["params_sha256"] = model, params["sha256"]
    sealed.update({"model": model, "params_sha256": params["sha256"],
                   "note": "sealed (design Section 6): read only by the gate code and the analysis"})
    (out / SEALED_DIR).mkdir(parents=True, exist_ok=True)
    write_atomic(out / SEALED_DIR / f"gates_sealed_{model}.json", sealed)
    write_atomic(out / f"gates_{model}.json", g)
    for ln in GT.summary_lines(g):
        print(ln, flush=True)
    return g


def write_g0_final(params: dict, model: str, out: Path, reason: str) -> dict[str, Any]:
    """Explicit "not assessable (G0)" status of a model whose G0 failure is final (review round 2, finding 3).

    Written by the operator after the owner has confirmed that the G0 failure is a property of the model or its
    tokenizer, not a bug (a bug is fixed, re-tagged and rerun under a new run name instead). Needs at least one run
    metadata file of this addendum with status g0_failed (smoke or Stage 1); refused if the gates passed. The analysis
    reports the model "not assessable" with the failed G0 criteria named, never "not run (budget)"."""
    from wf.research.ds_pa import exp3_gates as GT

    if not reason.strip():
        raise Refused(EXIT_REFUSED, "--g0-final-reason is required (the owner's confirmation that it is not a bug)")
    gf = out / f"gates_{model}.json"
    if gf.is_file() and json.loads(gf.read_text()).get("stage2_allowed", False):
        raise Refused(EXIT_REFUSED, f"{model}: the gates passed; a G0 failure cannot be final for this run")
    metas = []
    for f in sorted(out.glob(f"run_meta_{model}_*.json")):
        m = json.loads(f.read_text())
        if m.get("status") == "g0_failed" and m.get("params_sha256") == params["sha256"]:
            metas.append((f.name, m))
    if not metas:
        raise Refused(EXIT_REFUSED, f"{model}: no run metadata with status g0_failed under this addendum in {out}")
    failed = sorted({c for _, m in metas for c in GT.g0_failed_criteria(m.get("g0") or {})}) or ["G0 (unnamed)"]
    rec = {"model": model, "status": "not assessable (G0)", "gate": "G0", "failed": failed,
           "stages": sorted({str(m.get("stage")) for _, m in metas}), "source_run_meta": [n for n, _ in metas],
           "params_sha256": params["sha256"], "reason": reason.strip(),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_atomic(out / G0_FINAL.format(model=model), rec)
    print(f"[exp3] {model}: not assessable (G0): {'; '.join(failed)}", flush=True)
    return rec


# ------------------------------------------------------------------------------------------------ gpu, model
def detect_gpu(args) -> tuple[str | None, str]:
    if args.mock:
        name = args.mock_gpu
        return PR.canonical_gpu(name, args.mock_gpu_mem_gb * 2**30), name
    import torch

    if not torch.cuda.is_available():
        return None, "no CUDA device"
    p = torch.cuda.get_device_properties(0)
    return PR.canonical_gpu(p.name, p.total_memory), p.name


def load_scorer(model: str, args) -> Any:
    if args.mock:
        from wf.research.ds_pa.exp3_mockqf import MockQF

        return MockQF(**json.loads(args.mock_config or "{}"))
    from wf.research.ds.models import DSRModel

    wm = DSRModel(model, mock=False)
    wm.load()
    sc = R.QFScorer(wm._model, wm._tok, wm.spec, wm._head)
    sc.loading_info = wm.loading_info
    return sc


# ------------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--params", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", required=True, choices=["smoke", "1", "gates", "2", "g0final"])
    ap.add_argument("--items", default="data/ds_pa/withlist_fresh_v1.jsonl.gz")
    ap.add_argument("--eval", default=None, help="analysis item file (gates stage); default the frozen path")
    ap.add_argument("--out", required=True, help="<run>/<model>")
    ap.add_argument("--conds", default="", help="optional subset of the addendum's conditions (Stage 2 only)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--g0-final-reason", default="", help="g0final stage: the owner's confirmation (not a bug)")
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    ap.add_argument("--bridge-stored", default=None, help="stored yes/no run dir (Stage 1)")
    ap.add_argument("--gates", default=None, help="gates json (Stage 2); default <out>/gates_<model>.json")
    ap.add_argument("--mock", action="store_true", help="CPU tests only: deterministic MockQF, no model")
    ap.add_argument("--mock-gpu", default="NVIDIA L40S")
    ap.add_argument("--mock-gpu-mem-gb", type=float, default=48.0)
    ap.add_argument("--mock-config", default=None, help="json kwargs for MockQF (tests)")
    ap.add_argument("--no-item-sha", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--stop-after-units", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if (a.no_item_sha or a.stop_after_units) and not a.mock:     # before any file is written (review m3)
        raise Refused(EXIT_REFUSED, "test-only options need --mock")

    params = PR.load(a.params)                                   # exit 2 on any problem
    if a.model not in params["models"]:
        raise Refused(EXIT_REFUSED, f"{a.model} is not in MODELS={params['MODELS']} ({params['models']})")
    if a.mock and os.environ.get("EXP3_CLUSTER") == "1":
        raise Refused(EXIT_REFUSED, "--mock is refused in a cluster job")
    try:
        si, sn = (int(x) for x in a.shard.split("/"))
        assert 0 <= si < sn
    except Exception:
        raise Refused(EXIT_REFUSED, f"invalid shard {a.shard!r}") from None
    sh = f"{si:02d}"
    items = load_items(Path(a.items), check_sha=not a.no_item_sha)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conds = list(params["conds"])
    if a.conds:
        sub = [c.strip() for c in a.conds.split(",") if c.strip()]
        if a.stage != "2" or not set(sub) <= set(conds):
            raise Refused(EXIT_REFUSED, f"--conds {sub} allowed only in Stage 2 and within {conds}")
        conds = [c for c in conds if c in sub]

    if a.stage == "g0final":
        write_g0_final(params, a.model, out, a.g0_final_reason)
        return 0

    if a.stage == "gates":
        run_gates(params, a.model, out, items, Path(a.eval) if a.eval else None, check_sha=not a.no_item_sha)
        return 0

    if a.stage == "2":
        gf = Path(a.gates) if a.gates else out / f"gates_{a.model}.json"
        g = json.loads(gf.read_text()) if gf.is_file() else None
        if g is None or not g.get("stage2_allowed", False) or g.get("params_sha256") != params["sha256"]:
            why = ("gates missing" if g is None else "gates failed: " + "; ".join(g.get("failed", []))
                   if not g.get("stage2_allowed", False) else "gates written under another addendum")
            raise Refused(EXIT_STAGE2, f"Stage 2 refused for {a.model}: {why}")

    gpu, device = detect_gpu(a)
    if gpu is None or gpu != params["GPU_TYPE"][a.model]:
        raise Refused(EXIT_GPU, f"GPU {device!r} -> {gpu}; the addendum requires {params['GPU_TYPE'][a.model]}")
    if a.stage == "1" and si == 0 and not a.bridge_stored:
        raise Refused(EXIT_REFUSED, "Stage 1 shard 0 needs --bridge-stored (the yes/no bridge)")
    if a.stage == "1" and si == 0 and not (out / f"bridge_{a.model}.json").is_file():
        try:                                                     # documented refusal before the model load (m4)
            B.check_layout(B.load_stored(a.bridge_stored, a.model), a.model)
        except B.LayoutError as e:
            raise Refused(EXIT_REFUSED, f"stored yes/no shard layout: {e}") from None

    host = os.uname().nodename
    env = {"gpu_type": gpu, "host": host, "mock": bool(a.mock)}
    job = os.environ.get("SLURM_JOB_ID", "local")
    meta_path = out / f"run_meta_{a.model}_{a.stage}_shard{sh}_{job}.json"
    dev_all = [s for s in items if s["partition"] == DEV]
    if a.stage == "smoke":
        job_states = smoke_states(items)
        g0_conds = conds
    elif a.stage == "1":
        job_states = shard_states(dev_all, si, sn)
        g0_conds = conds                                         # the generation sample uses every condition
    else:
        job_states = shard_states(items, si, sn)
        g0_conds = conds
    meta: dict[str, Any] = {"model": a.model, "stage": a.stage, "shard": a.shard, "params_sha256": params["sha256"],
                            "params_path": params["path"], "items_sha256": sha256_file(Path(a.items)),
                            "gpu_type": gpu, "device_name": device, "host": host, "slurm_job_id": job,
                            "mock": bool(a.mock), "conds": conds, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    t0 = time.monotonic()
    scorer = load_scorer(a.model, a)
    meta["load_seconds"] = round(time.monotonic() - t0, 3)
    meta["loading_info"] = getattr(scorer, "loading_info", None)
    g0 = g0_record(scorer, job_states, g0_conds)
    meta["g0"] = g0
    if not g0_ok(g0):
        meta["status"] = "g0_failed"
        write_atomic(meta_path, meta)
        print(f"[exp3] G0 FAILED: leakage={g0['leakage']['ok']} tokens={g0['tokens'].get('ok')} "
              f"head={g0.get('head', {}).get('ok')}", file=sys.stderr, flush=True)
        return EXIT_G0
    meta["status"] = "running"
    write_atomic(meta_path, meta)
    clock = Clock(a.stop_epoch, a.stop_after_units)
    rec: dict[str, Any] = {}

    if a.stage == "smoke":
        part = Part(out, a.model, "smoke", sh, _unit_state, f"smoke_scores_{a.model}.jsonl")  # outside the analysis glob
        rec["dev_blind"] = score_states(scorer, a.model, part, job_states, ["blind"], env, "smoke", clock)
        smp = gen_sample(items, N_GEN_SMOKE)
        gpart = Part(out, a.model, "smokegen", sh, _unit_cand, f"smoke_gen_{a.model}.jsonl")
        rec["gen"] = gen_part(scorer, a.model, gpart, smp, conds, env, "smoke", clock)
        n_rep = max(rec["gen"]["replies"], 1)
        n_q = max(rec["dev_blind"]["queries"], 1)
        smoke = {"model": a.model, "params_sha256": params["sha256"], "gpu_type": gpu, "host": host,
                 "states": len(job_states), "queries": rec["dev_blind"]["queries"],
                 "gen_candidates": len(smp), "replies": rec["gen"]["replies"],
                 "seconds_per_query": round(rec["dev_blind"]["score_seconds"] / n_q, 4),
                 "seconds_per_reply": round(rec["gen"]["gen_seconds"] / n_rep, 4),
                 "load_seconds": meta["load_seconds"],
                 "g0": {"leakage": g0["leakage"]["ok"], "tokens": g0["tokens"]["ok"], "head": g0["head"]["ok"],
                        "gen_consistency": not rec["gen"]["violations"],
                        "tokens_whole_word": g0["tokens"].get("whole_word"),
                        "tail_consistent": g0["tokens"].get("tail_consistent")},
                 "gen_consistency_violations": split_violations(rec["gen"]["violations"])[0],
                 "head_check": {k: g0["head"].get(k) for k in ("max", "median", "n_prompts")}}
        if rec["gen"]["violations"]:                              # condition and token ids: sealed, never committed
            (out / SEALED_DIR).mkdir(parents=True, exist_ok=True)
            write_atomic(out / SEALED_DIR / f"smoke_sealed_{a.model}.json",
                         {"model": a.model, "params_sha256": params["sha256"],
                          "gen_consistency_violations": split_violations(rec["gen"]["violations"])[1],
                          "note": "sealed (design Section 6): read only by the gate code and the analysis"})
        write_atomic(out / f"smoke_{a.model}.json", smoke)
        print(f"[exp3] smoke {a.model}: {json.dumps(smoke['g0'])} s/query={smoke['seconds_per_query']} "
              f"s/reply={smoke['seconds_per_reply']}", flush=True)
        rc = EXIT_G0 if rec["gen"]["violations"] else 0
    elif a.stage == "1":
        if si == 0:
            br = bridge_part(scorer, a.model, items, Path(a.bridge_stored), gpu, out)
            rec["bridge"] = {"status": br["status"], "ok": br["ok"]}
        part = Part(out, a.model, "s1dev", sh, _unit_state)
        rec["dev_blind"] = score_states(scorer, a.model, part, job_states, ["blind"], env, "1", clock)
        mine = {s["state_id"] for s in job_states}
        smp = [(s, c) for s, c in gen_sample(items) if s["state_id"] in mine]
        gpart = Part(out, a.model, "gen", sh, _unit_cand, f"gen_{a.model}_shard{sh}.jsonl")
        rec["gen"] = gen_part(scorer, a.model, gpart, smp, conds, env, "1", clock)
        rc = EXIT_G0 if rec["gen"]["violations"] else (
            EXIT_STOP if rec["dev_blind"]["stopped"] or rec["gen"]["stopped"] else 0)
    else:
        dev = [s for s in job_states if s["partition"] == DEV]
        conf = [s for s in job_states if s["partition"] == CONF]
        p_dev = Part(out, a.model, "s2dev", sh, _unit_state)
        rec["dev_other"] = score_states(scorer, a.model, p_dev, dev, [c for c in conds if c != "blind"], env, "2",
                                        clock)
        p_conf = Part(out, a.model, "s2conf", sh, _unit_state)
        rec["conf"] = score_states(scorer, a.model, p_conf, conf, conds, env, "2", clock)
        rc = EXIT_STOP if rec["dev_other"]["stopped"] or rec["conf"]["stopped"] else 0
    viol = rec.get("gen", {}).get("violations") or []
    if viol:
        pub_v, sealed_v = split_violations(viol)
        rec["gen"]["violations"] = pub_v
        (out / SEALED_DIR).mkdir(parents=True, exist_ok=True)
        write_atomic(out / SEALED_DIR / f"violations_{a.model}_{a.stage}_shard{sh}_{job}.json",
                     {"model": a.model, "params_sha256": params["sha256"], "gen_consistency_violations": sealed_v})
    meta.update({"status": {0: "done", EXIT_STOP: "time_limit_stop", EXIT_G0: "g0_failed"}[rc], "record": rec,
                 "end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.monotonic() - t0, 3)})
    if viol:
        meta["g0"]["gen_consistency"] = {"ok": False, "violations": rec["gen"]["violations"]}
        print(f"[exp3] G0 generation consistency violated ({len(viol)}): stopped as a bug",
              file=sys.stderr, flush=True)
    write_atomic(meta_path, meta)
    counts = {k: {kk: v[kk] for kk in ("queries", "replies", "stopped") if kk in v} for k, v in rec.items()
              if isinstance(v, dict)}
    print(f"[exp3] {a.model} stage {a.stage} shard {a.shard}: rc={rc} {json.dumps(counts)}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
