"""MX scoring (MX_design.md, sections 5 and 8).

    python -m wf.research.mx.score practice --model TAG --root RUNS --stop-epoch S    (both formats as needed, then the gate)
    python -m wf.research.mx.score eval     --model TAG --root RUNS --worlds N --stop-epoch S
    python -m wf.research.mx.score readout  --root RUNS --worlds N --models a:b       (contrast-blind)

One unpadded sequence per forward pass, bf16 weights, and the answer logits in float32: the final hidden state (the input
of the output head) is cast to float32 and multiplied by a float32 copy of the head. The bf16 log-odds is kept beside it.
Reused unchanged from LS (wf/research/ls, reviewed): the roster, the chat rendering and tokenization gate, the loader, the
append/atomic-write helpers and the node-local weights route.
Output RUNS/<stage>/<model>/[<format>/]scores.jsonl: one record per item, appended with fsync; DONE.json is written
atomically when every item is present. Exit code 3: stopped cleanly before the time limit (rerun to resume).
Locks.
- The practice gate (RUNS/gates/<model>.json) records two hashes: `practice_prompt_sha` (every rendered practice prompt, both
  formats, and the practice items) and `gate_code_sha` (gate, answer scoring, loader, encoder, roster). `eval` and the analysis refuse if either differs.
- `frozen.json`, committed at the freeze, holds the hashes of the evaluation items, arms and rendered prompts and of the
  measuring and analysis files. `eval` and the analysis refuse if the code gives anything else.
- Evaluation scores record `measure_sha` (all files that define items, prompts, gate and scoring) and `analysis_sha` (analysis
  and predictions, i.e. the primary family and its readings). Once any evaluation folder exists under RUNS, `eval` refuses for
  every model if either hash differs from the recorded one, and the analysis refuses scores made under other hashes.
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
from typing import Any, Callable

from wf.research.ls.models import ROSTER as LS_ROSTER
from wf.research.ls.score import append_jsonl, environment, git_state, gpu_name, read_jsonl, repair_tail, write_atomic
from wf.research.mx import gate as G
from wf.research.mx import prompts as P
from wf.research.mx.lm import Scorer
from wf.research.mx import world as W

MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b")
GROUPS = {"a": MODELS[:3], "b": MODELS[3:5], "large": MODELS[5:]}
REPO = Path(__file__).resolve().parents[3]
MEASURE_FILES = ("wf/research/mx/world.py", "wf/research/mx/prompts.py", "wf/research/mx/gate.py",
                 "wf/research/mx/lm.py", "wf/research/ls/encode.py", "wf/research/ls/models.py")
MEASURE_FILES += ("wf/research/mx/score.py", "wf/research/ls/score.py")
GATE_FILES = ("wf/research/mx/gate.py", "wf/research/mx/lm.py", "wf/research/ls/encode.py", "wf/research/ls/models.py",
              "wf/research/ls/score.py")
ANALYSIS_FILES = ("wf/research/mx/analysis.py", "wf/research/mx/predictions.py")
FROZEN = Path(__file__).with_name("frozen.json")      # written by `score lock`, committed at the freeze
EVAL_WORLDS = (48, 96)     # the ends of the two fixed blocks; the analysis reads the largest finished block
N_NUMERICS = 24


class Stop(Exception):
    pass


def _files_sha(files) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + (REPO / f).read_bytes())
    return h.hexdigest()


def measure_sha() -> str:
    return _files_sha(MEASURE_FILES)


def analysis_sha() -> str:
    return _files_sha(ANALYSIS_FILES)


def practice_lock() -> dict[str, str]:
    h = hashlib.sha256()
    its = W.items("practice", G.N_PRACTICE, P.PRACTICE_CONDS)
    h.update(W.items_sha(its).encode())
    for f in P.FORMATS:
        h.update(P.prompt_sha(its, "practice", f).encode())
    return {"practice_prompt_sha": h.hexdigest(), "gate_code_sha": _files_sha(GATE_FILES)}


def eval_lock() -> dict[str, str]:
    """Items, arms and rendered prompts of the evaluation (96 worlds; 48 is its first half), by hash."""
    its = W.items("eval", max(EVAL_WORLDS), P.EVAL_CONDS)
    arms = hashlib.sha256(json.dumps([[t["id"], P.units(t, "eval")] for t in its]).encode()).hexdigest()
    return {"eval_items_sha": W.items_sha(its), "eval_arms_sha": arms,
            **{f"eval_prompt_sha_{f}": P.prompt_sha(its, "eval", f) for f in P.FORMATS}}


def require_frozen() -> dict[str, str]:
    """The evaluation must equal the hashes committed in frozen.json before any evaluation score."""
    want = json.loads(FROZEN.read_text())
    have = {**eval_lock(), "measure_sha": measure_sha(), "analysis_sha": analysis_sha()}
    bad = [k for k in have if want.get(k) != have[k]]
    if bad:
        raise SystemExit(f"evaluation differs from the committed frozen.json in {bad}: refused")
    return have


def require_eval_lock(root: Path, measure: str, analysis: str) -> None:
    """No evaluation under other items, prompts, gates, scoring, primary family or predictions once any score exists."""
    for p in sorted((root / "eval").glob("*/run_meta.json")):
        old = json.loads(p.read_text())
        for k, v in (("measure_sha", measure), ("analysis_sha", analysis)):
            if old.get(k) != v:
                raise SystemExit(f"{p.parent.name} already has evaluation scores under another {k}: refused")


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------- scoring loop (model-free) ----------------

def run_items(items: list[dict], stage: str, fmt: str, out: Path, fn: Callable[[list[dict], tuple[str, str]], dict],
              meta: dict, stop: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sha = W.items_sha(items)
    key = {"stage": stage, "format": fmt, "model": meta["model"], "measure_sha": meta["measure_sha"], "items_sha": sha,
           "analysis_sha": meta.get("analysis_sha"), "n_items": len(items), "gpu": meta.get("gpu"),
           "commit": meta.get("commit")}
    done_p, sp, mp = out / "DONE.json", out / "scores.jsonl", out / "run_meta.json"
    for p in [x for x in (done_p, *out.glob("DONE_block_*.json")) if x.exists()]:      # every finished block must be ours
        d = json.loads(p.read_text())
        n_ = min(d["n_items"], len(items))
        if any(d[k] != key[k] for k in ("model", "stage", "measure_sha", "analysis_sha", "format")) or (
                d["n_items"] <= len(items) and W.items_sha(items[:n_]) != d["items_sha"]):
            raise SystemExit(f"{out}: {p.name} is for other items or measuring code: refused")
    big = largest_block(out)
    if big is not None:
        d = json.loads(big.read_text())
        if d["n_items"] >= len(items):     # covered, also while a later block is in progress: check the saved items, return
            saved = load_rows(out, big)
            if any(saved.get(t["id"], {}).get("hash") != t["hash"] for t in items):
                raise SystemExit(f"{out}: the finished block does not hold the requested items: refused")
            return d
        if list(out.parents[1].glob("analysis_*")):
            raise SystemExit(f"{out}: the evaluation cannot be extended once an analysis exists: refused")
    if done_p.exists():      # start the next block: keep the finished one's marker first, then withdraw DONE (safe if killed
        d = json.loads(done_p.read_text())                                # between the two: both markers describe the block)
        write_atomic(out / f"DONE_block_{d['n_items']}.json", d)
        done_p.unlink()
    if mp.exists():
        old = json.loads(mp.read_text())
        ok_items = {sha} | ({d["items_sha"]} if big else set())    # the finished block's, or ours
        for k in ("stage", "format", "model", "measure_sha", "analysis_sha", "items_sha"):
            if old[k] != key[k] and not (k == "items_sha" and old[k] in ok_items):
                raise SystemExit(f"{out}: resumed with a different {k}")
        key["jobs"] = old.get("jobs", [])
    key["jobs"] = key.get("jobs", []) + [{"job": os.environ.get("SLURM_JOB_ID"), "gpu": meta.get("gpu"),
                                          "commit": meta.get("commit")}]
    write_atomic(mp, {**meta, **key})
    repair_tail(sp)
    have = {r["id"]: r["hash"] for r in read_jsonl(sp)}
    t0, n = time.time(), 0
    try:
        for i, t in enumerate(items):
            if t["id"] in have:
                if have[t["id"]] != t["hash"]:
                    raise SystemExit(f"{t['id']}: saved scores belong to another item")
                continue
            if stop and time.time() > stop:
                raise Stop
            res = {}
            for u in P.units(t, stage):
                v = fn(P.messages(t, u[1], u[0], u[2], fmt), P.answers(u[0]))
                if not (math.isfinite(v["a"]) and math.isfinite(v["b"])):
                    raise SystemExit(f"{t['id']} {u}: non-finite score")
                res[P.unit_key(u)] = v
                n += 1
            append_jsonl(sp, {"id": t["id"], "hash": t["hash"], "gpu": meta.get("gpu"), "s": res})
            if i % 50 == 0:
                print(f"[{meta['model']} {stage} {fmt}] item {i + 1}/{len(items)}, {n} units, {time.time() - t0:.0f}s",
                      flush=True)
    finally:
        if n:
            append_jsonl(out / "timing.jsonl", {"n_units": n, "score_s": round(time.time() - t0, 2),
                                                "load_s": meta.get("load_s"), "gpu": meta.get("gpu")})
    rows = {r["id"]: r for r in read_jsonl(sp)}
    for t in items:
        if set(rows[t["id"]]["s"]) != {P.unit_key(u) for u in P.units(t, stage)}:
            raise SystemExit(f"{t['id']}: incomplete unit set; DONE not written")
    gpus = sorted({str(r.get("gpu")) for r in rows.values()})
    d = {**key, "gpus": gpus, "n_units": sum(len(r["s"]) for r in rows.values()), "scores_sha256": file_sha(sp), "scores_bytes": sp.stat().st_size}
    write_atomic(done_p, d)
    return d


def largest_block(d: Path) -> Path | None:
    """The marker of the largest finished block: DONE.json, else the block that was finished before an extension."""
    ps = [d / "DONE.json", *d.glob("DONE_block_*.json")]
    ps = [p for p in ps if p.exists()]
    return max(ps, key=lambda p: json.loads(p.read_text())["n_items"]) if ps else None


def evaluate_blocks(root: Path, model: str, fmt: str, worlds: int, fn, meta: dict, stop: float | None = None,
                    sizes: tuple[int, ...] = EVAL_WORLDS) -> dict:
    """The evaluation of one model: the fixed blocks in order, up to `worlds`. Rerunning it after any stop continues."""
    d: dict = {}
    for n in [x for x in sizes if x <= worlds]:
        d = run_items(W.items("eval", n, P.EVAL_CONDS), "eval", fmt, root / "eval" / model, fn, meta, stop)
        print(f"[{model}] evaluation complete to {n} worlds", flush=True)
    return d


def load_rows(d: Path, marker: Path | None = None) -> dict[str, dict]:
    """The records of a finished block: appends only, so they are the first `scores_bytes` of the file."""
    done = json.loads((marker or d / "DONE.json").read_text())
    # markers written by the practice tag (5ba50d4) have no scores_bytes: the whole file is the block (slice to None)
    raw = (d / "scores.jsonl").read_bytes()[: done.get("scores_bytes")]
    if hashlib.sha256(raw).hexdigest() != done["scores_sha256"]:
        raise SystemExit(f"{d}: scores changed after the block was finished")
    return {r["id"]: r for r in map(json.loads, raw.decode().splitlines())}


def load_scores(d: Path, marker: Path | None = None) -> dict[str, dict]:
    return {i: r["s"] for i, r in load_rows(d, marker).items()}


def practice(root: Path, model: str, fn, meta: dict, stop: float | None = None, n_worlds: int = G.N_PRACTICE) -> dict:
    """Score the rules format; the examples format only if a rung fails; write the gate atomically."""
    gp = root / "gates" / f"{model}.json"
    items = W.items("practice", n_worlds, P.PRACTICE_CONDS)
    fmts = {}
    for f in P.FORMATS:
        d = root / "practice" / model / f
        run_items(items, "practice", f, d, fn, meta, stop)
        fmts[f] = G.format_gate(items, load_scores(d))
        if f == "rules" and len(fmts[f]["rungs"]) == len(W.RUNGS):
            break
    g = {"model": model, **meta["practice_lock"], "practice_items_sha": W.items_sha(items),
         "commit": meta.get("commit"), **G.choose(fmts)}
    gp.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(gp, g)
    return g


def require_gate(root: Path, model: str, lock: dict[str, str]) -> dict:
    gp = root / "gates" / f"{model}.json"
    if not gp.exists():
        raise SystemExit(f"{model}: no practice gate: nothing scored")
    g = json.loads(gp.read_text())
    for k, v in {**lock, "model": model}.items():
        if g.get(k) != v:
            raise SystemExit(f"{model}: the practice gate was made under another {k}: refused (practice must be repeated)")
    return g


# ---------------- contrast-blind readout ----------------

def readout(root: Path, worlds: int, models: list[str]) -> dict:
    per_world = sum(len(P.units(t, "eval")) for t in W.items("eval", 8, P.EVAL_CONDS)) / 8
    out: dict[str, Any] = {"contrast_blind": True, "eval_worlds": worlds, "eval_units_per_world": per_world, "models": {}}
    for m in models:
        r: dict[str, Any] = {"gate": None, "formats": {}}
        for f in P.FORMATS:
            d = root / "practice" / m / f
            tim = read_jsonl(d / "timing.jsonl")
            if tim:
                r["formats"][f] = {"done": (d / "DONE.json").exists(), "gpu": tim[-1]["gpu"], "load_s": tim[-1]["load_s"],
                                   "s_per_unit": sum(x["score_s"] for x in tim) / sum(x["n_units"] for x in tim)}
        num = root / "practice" / m / "numerics.json"
        r["numerics"] = json.loads(num.read_text()) if num.exists() else None
        gp = root / "gates" / f"{m}.json"
        if gp.exists():
            g = json.loads(gp.read_text())
            r["gate"] = {k: g[k] for k in ("evaluate", "format", "rungs", "belief_rungs", "shown_valid")}
            r["per_rung"] = {f: {c: {"outcome_auc": round(x["outcome"]["auc"], 3),
                                     "auc_kind": {k: round(v, 3) for k, v in x["outcome"]["auc_kind"].items()},
                                     "outcome_balanced_accuracy": round(x["outcome"]["balanced_accuracy"], 3),
                                     "belief_balanced_accuracy": round(x["belief"]["balanced_accuracy"], 3),
                                     "belief_yes_no": round(x["belief"]["yes_no_balanced_accuracy"], 3),
                                     "pass": [x["outcome"]["pass"], x["belief"]["pass"]]}
                                 for c, x in fg["per_rung"].items()} for f, fg in g["formats"].items()}
            if g["evaluate"]:
                r["eval_gpu_h"] = round(worlds * per_world * r["formats"][g["format"]]["s_per_unit"] / 3600, 2)
        out["models"][m] = r
    # job limits from the measured rates: 1.25 x scoring, plus 12 minutes per model for loading, checks and downloads, plus the
    # clean-stop margin; rounded up to 5 minutes
    out["limits"] = {}
    for grp, ms in GROUPS.items():
        hs = [out["models"][m].get("eval_gpu_h") for m in ms if m in out["models"]]
        if any(hs):
            mins = math.ceil((sum(60 * 1.25 * h + 12 for h in hs if h) + 8) / 5) * 5
            out["limits"][grp] = f"{mins // 60}:{mins % 60:02d}:00"
    out["total_eval_gpu_h"] = round(sum(r.get("eval_gpu_h", 0) for r in out["models"].values()), 2)
    out["complete"] = all(r["gate"] is not None for r in out["models"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.mx.score")
    ap.add_argument("stage", choices=("practice", "eval", "readout", "lock"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--models", default=":".join(MODELS))
    ap.add_argument("--root")
    ap.add_argument("--worlds", type=int, default=0)
    ap.add_argument("--stop-epoch", type=float, default=None)
    a = ap.parse_args(argv)
    if a.stage == "lock":
        write_atomic(FROZEN, {**eval_lock(), "measure_sha": measure_sha(), "analysis_sha": analysis_sha()})
        print(FROZEN.read_text())
        return 0
    if not a.root:
        raise SystemExit("--root is required")
    root = Path(a.root)
    if a.stage == "readout":
        r = readout(root, a.worlds, a.models.split(":"))
        write_atomic(root / "gates" / "readout.json", r)
        print(json.dumps(r, indent=1))
        return 0
    if a.model is None or (a.stage == "eval" and a.worlds not in EVAL_WORLDS):
        raise SystemExit(f"--model is required; eval needs --worlds in {EVAL_WORLDS}")
    g0 = git_state()
    if not g0["clean"]:
        raise SystemExit("the working tree has uncommitted changes: refused")
    if os.environ.get("WF_MOCK_SCORE"):
        raise SystemExit("WF_MOCK_SCORE is set: refused")
    lock = practice_lock()
    # practice scores are keyed by what practice measured; evaluation scores by every measuring file
    sha = "|".join(lock.values()) if a.stage == "practice" else measure_sha()
    asha = None if a.stage == "practice" else analysis_sha()
    if a.stage == "practice" and (root / "gates" / f"{a.model}.json").exists():
        require_gate(root, a.model, lock)
        print(f"[{a.model}] practice gate present for this measuring code; nothing to do", flush=True)
        return 0
    fmt = None
    if a.stage == "eval":
        elock = require_frozen()
        require_eval_lock(root, sha, asha)
        g = require_gate(root, a.model, lock)
        if not g["evaluate"]:
            print(f"[{a.model}] practice gate not passed: not assessable (competence); nothing scored", flush=True)
            return 0
        fmt = g["format"]
    import torch

    spec = LS_ROSTER[a.model]
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if gb < spec.gpu_min_gb * 0.93:
        raise SystemExit(f"{a.model} needs a {spec.gpu_min_gb} GB card; this one has {gb:.0f}")
    sc = Scorer(spec)
    meta = {"study": "MX", "model": a.model, "revision": spec.revision, "spec": spec.record(), "measure_sha": sha,
            "analysis_sha": asha, "practice_lock": lock, "eval_lock": elock if a.stage == "eval" else None, "commit": g0["commit"], "tag": g0["tag"], "gpu": gpu_name(), "env": environment(sc.model),
            "load": sc.load_info, "load_s": round(sc.load_s, 1)}
    its = W.items("practice", 2, P.PRACTICE_CONDS)
    d = root / a.stage / a.model
    d.mkdir(parents=True, exist_ok=True)
    tk = sc.tokens([P.messages(t, u[1], u[0], u[2], f) for f in P.FORMATS for t in its for u in P.units(t, "practice")])
    write_atomic(d / "tokenization.json", tk)
    if a.stage == "practice":
        smp = [(P.messages(t, u[1], u[0], u[2], "rules"), P.answers(u[0])) for t in its for u in P.units(t, "practice")]
        num = sc.numerics(smp[:N_NUMERICS])
        write_atomic(d / "numerics.json", num)
        if num["repeat"]["max"] > 0:
            raise SystemExit(f"{a.model}: the same prompt scored twice differs ({num['repeat']}): refused")
    try:
        if a.stage == "practice":
            g = practice(root, a.model, sc, meta, a.stop_epoch)
            print(json.dumps({k: g[k] for k in ("evaluate", "format", "rungs", "belief_rungs")}), flush=True)
        else:
            evaluate_blocks(root, a.model, fmt, a.worlds, sc, meta, a.stop_epoch)
    except Stop:
        print(f"[{a.model}] stopped before the time limit; rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
