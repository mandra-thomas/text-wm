"""MXK scoring (MXK_design.md, sections 3, 5 and 9).

    python -m wf.research.mxk.run score --model TAG --root RUNS --stop-epoch S
    python -m wf.research.mxk.run plan                 run order, expected time

Per model: both goal-free lines for all worlds, then the stage 2 gate (RUNS/scores/<model>/gate.json, atomic), then the goal lines only
if it passes. Loader, scorer (bf16 body, float32 answer head, one unpadded sequence per pass), tokenization gate, repeat check and
append/atomic-write helpers are MX's. One record per item and stage, appended with fsync; a rerun resumes and refuses another GPU type,
format, code, prompt or item hash. Exit code 3: stopped cleanly before the limit. DONE.json is written for a finished model and for one
refused by stage 2 (`status`). Nothing about a goal line is ever printed except counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mxk import eligibility as E
from wf.research.mxk import items as I

NOT_CONFIRMED = "not confirmed on held-out items"
KEYS = ("study", "model", "revision", "format", "conditions", "lock", "gpu", "n_worlds")      # must not change on resume


def ell(v: dict) -> float:
    return v["a"] - v["b"]


def arrays(its: list[dict], scores: dict[str, dict], stage: str, conds) -> dict[str, np.ndarray]:
    """lc, lr: [line, action, state, cond, world]; b1, b2: [line, state, cond, world], raw option log-odds of the two orders."""
    worlds = sorted({t["world"] for t in its})
    ix = {(t["world"], t["h_state"], t["cond"]): t["id"] for t in its}
    cube = lambda f: np.array([[[f(scores[ix[w, s, c]]) for w in worlds] for c in conds] for s in I.STATES])  # noqa: E731
    out = {n: np.array([[cube(lambda r: ell(r[f"{q}|{a}|{ln}|-"])) for a in I.ACTIONS] for ln in I.STAGES[stage]])
           for n, q in (("lc", "OC"), ("lr", "OR"))}
    return {**out, **{f"b{o}": np.array([cube(lambda r: ell(r[f"FC|-|{ln}|{o}"])) for ln in I.STAGES[stage]]) for o in "12"}}


def stage_rows(out: Path, its: list[dict], stage: str, fmt: str) -> dict[str, dict]:
    """Complete, checked rows of one stage."""
    rows = {r["id"]: r for r in S.read_jsonl(out / f"{stage}.jsonl")}
    want = {I.key(u) for u in I.units(stage)}
    if set(rows) != {t["id"] for t in its}:
        raise SystemExit(f"{out.name} {stage}: incomplete or foreign items")
    for t in its:
        if rows[t["id"]]["hash"] != I.unit_sha(t, stage, fmt) or set(rows[t["id"]]["s"]) != want:
            raise SystemExit(f"{t['id']} {stage}: saved scores belong to other prompts: refused")
    return {i: r["s"] for i, r in rows.items()}


def score_stage(its: list[dict], stage: str, fmt: str, out: Path, fn, meta: dict, stop: float | None) -> None:
    sp = out / f"{stage}.jsonl"
    S.repair_tail(sp)
    rows = {r["id"]: r for r in S.read_jsonl(sp)}
    if any(r["gpu"] != meta["gpu"] for r in rows.values()):
        raise SystemExit(f"{out.name}: saved scores come from another GPU type: refused")
    t0, n = time.time(), 0
    try:
        for i, t in enumerate(its):
            sha = I.unit_sha(t, stage, fmt)
            if t["id"] in rows:
                if rows[t["id"]]["hash"] != sha:
                    raise SystemExit(f"{t['id']} {stage}: saved scores belong to other prompts: refused")
                continue
            if stop and time.time() > stop:
                raise S.Stop
            res = {}
            for u in I.units(stage):
                v = fn(I.messages(t, u, fmt), P.answers(u[0]))
                if not (math.isfinite(v["a"]) and math.isfinite(v["b"])):
                    raise SystemExit(f"{t['id']} {u}: non-finite score")
                res[I.key(u)] = v
                n += 1
            S.append_jsonl(sp, {"id": t["id"], "hash": sha, "gpu": meta["gpu"], "s": res})
            if i % 64 == 0:
                print(f"[{meta['model']} {stage}] item {i + 1}/{len(its)}, {n} prompts, {time.time() - t0:.0f}s", flush=True)
    finally:
        if n:
            S.append_jsonl(out / "timing.jsonl", {"stage": stage, "n_prompts": n, "score_s": round(time.time() - t0, 2),
                                                  "load_s": meta.get("load_s"), "gpu": meta["gpu"]})


def check_meta(out: Path, meta: dict) -> None:
    mp, job = out / "run_meta.json", {"job": os.environ.get("SLURM_JOB_ID"), "gpu": meta["gpu"]}
    jobs = []
    if mp.exists():
        old = json.loads(mp.read_text())
        bad = [k for k in KEYS if old.get(k) != meta.get(k)]
        if bad:
            raise SystemExit(f"{out.name}: resumed with a different {bad}: refused")
        jobs = old["jobs"]
    S.write_atomic(mp, {**meta, "jobs": jobs + [job]})


def run_model(root: Path, fn, meta: dict, stop: float | None = None) -> dict:
    """The whole sequence for one model; `fn(messages, answers)` scores one prompt."""
    out, fmt, conds = root / "scores" / meta["model"], meta["format"], meta["conditions"]
    out.mkdir(parents=True, exist_ok=True)
    check_meta(out, meta)
    its = I.build(meta["n_worlds"], tuple(conds))
    score_stage(its, "free", fmt, out, fn, meta, stop)
    x = arrays(its, stage_rows(out, its, "free", fmt), "free", conds)
    g = {"model": meta["model"], "free_sha256": S.file_sha(out / "free.jsonl"), "format": fmt, "conditions": conds,
         **E.gate2((x["lc"] - x["lr"]) / 2, (x["b1"] - x["b2"]) / 2, conds)}
    gp = out / "gate.json"
    if gp.exists() and json.loads(gp.read_text()) != json.loads(json.dumps(g)):
        raise SystemExit(f"{out.name}: the saved gate differs from the goal-free scores: refused")
    S.write_atomic(gp, g)
    print(f"[{meta['model']}] stage 2 gate (goal-free): confirmed={g['confirmed']} {g['reason'] or ''}", flush=True)
    files = ["free"]
    if g["confirmed"]:
        score_stage(its, "goal", fmt, out, fn, meta, stop)
        stage_rows(out, its, "goal", fmt)
        files.append("goal")
    d = {k: meta[k] for k in KEYS} | {"status": "complete" if g["confirmed"] else NOT_CONFIRMED,
                                      "sha256": {f: S.file_sha(out / f"{f}.jsonl") for f in files}}
    S.write_atomic(out / "DONE.json", d)
    print(f"[{meta['model']}] DONE: {d['status']}", flush=True)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mxk.run")
    ap.add_argument("stage", choices=("score", "plan"))
    ap.add_argument("--model")
    ap.add_argument("--root")
    ap.add_argument("--stop-epoch", type=float)
    a = ap.parse_args(argv)
    el = E.load()
    if a.stage == "plan":
        for m in el["run_order"]:
            x = el["models"][m]
            print(f"{m} {x['format']} {'+'.join(x['conditions'])} prompts={x['n_prompts']} seconds={x['expected_scoring_seconds']}")
        s = sum(el["models"][m]["expected_scoring_seconds"] for m in el["run_order"])
        print(f"scoring {s / 3600:.2f} GPU-h; with 90 s per model for loading and checks {(s + 90 * len(el['run_order'])) / 3600:.2f} GPU-h")
        return 0
    if a.model not in el["run_order"] or not a.root:
        raise SystemExit(f"--root and --model (one of {el['run_order']}) are required")
    git = S.git_state()
    if not git["clean"] or os.environ.get("WF_MOCK_SCORE"):
        raise SystemExit("uncommitted changes or WF_MOCK_SCORE: refused")
    lock, root, x = I.require_frozen(), Path(a.root), el["models"][a.model]
    for p in (root / "scores").glob("*/run_meta.json"):
        if json.loads(p.read_text())["lock"] != lock:
            raise SystemExit(f"{p.parent.name} already has scores under other hashes: refused")
    if (root / "scores" / a.model / "DONE.json").exists():
        print(f"[{a.model}] finished earlier; nothing to do", flush=True)
        return 0
    import torch

    from wf.research.ls.models import ROSTER

    spec = ROSTER[a.model]
    if torch.cuda.get_device_properties(0).total_memory / 1e9 < spec.gpu_min_gb * 0.93:
        raise SystemExit("card too small")
    sc = S.Scorer(spec)
    meta = {"study": "MXK", "model": a.model, "revision": spec.revision, "spec": spec.record(), "format": x["format"],
            "conditions": x["conditions"], "n_worlds": I.N_WORLDS, "lock": lock, "commit": git["commit"], "tag": git["tag"],
            "gpu": S.gpu_name(), "env": S.environment(sc.model), "load": sc.load_info, "load_s": round(sc.load_s, 1)}
    out = root / "scores" / a.model
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text())["gpu"] != meta["gpu"]:
        raise SystemExit(f"{a.model}: started on another GPU type: refused")
    out.mkdir(parents=True, exist_ok=True)
    smp = [(I.messages(t, u, x["format"]), P.answers(u[0])) for t in I.build(2, tuple(x["conditions"])) for u in I.units("free")]
    S.write_atomic(out / "tokenization.json", sc.tokens([m for m, _ in smp]))
    num = sc.numerics(smp[:S.N_NUMERICS])
    S.write_atomic(out / "numerics.json", num)
    if num["repeat"]["max"] > 0:
        raise SystemExit(f"{a.model}: the same prompt scored twice differs: refused")
    try:
        run_model(root, sc, meta, a.stop_epoch)
    except S.Stop:
        print(f"[{a.model}] stopped before the time limit; rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
