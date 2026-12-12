"""W8LM GPU stages (design section 7).

    python -m wf.research.w8lm.run smoke --run RUN --probes PROBES.jsonl [--models a,b] [--device cuda]
    python -m wf.research.w8lm.run main  --run RUN --probes PROBES.jsonl --budget-min M [--device cuda]

smoke  for every model in the fixed list (scorer.MODEL_ORDER): load at the pinned revision; the readout check (the
       tokens read are the template's single-token replies "Yes" and "No"); the shared prefix; agreement of the cached,
       batched scorer with one-prompt-at-a-time scoring (48 probes); all 1,200 LR9 `int` probes WITHOUT the task line;
       calibration and competence (wf.research.w8lm.compete); a closed loop of 20 smoke episodes in both conditions
       (calibrated) and 10 raw, for the pipeline and for timing. Writes RUN/smoke/<model>/... Nothing read here
       compares the two conditions.
main   only if RUN/gate.json passes at this commit. For each model in the gate's run list (`run_models`), in order: a
       scoring check against the smoke's stored probe scores; the 1,200 probes WITH the task line (descriptive); then
       primary blocks (calibrated) until N_TARGET episodes or the model's share of the time budget. Then the raw
       (secondary) blocks for the same models with the time left. Writes RUN/main/<model>/...
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import CHECK_TOL, agreement
from wf.research.w8.sim import git_head
from wf.research.w8lm import compete as CO
from wf.research.w8lm import loop as LP
from wf.research.w8lm import prompts as PR

N_AGREE = 48
SMOKE_EPISODES, SMOKE_RAW = LP.SMOKE_EPISODES, LP.SMOKE_RAW
N_CHECK = 64
AGREE_TOL = {"median_abs": 0.10, "p95_abs": 0.35, "pearson": 0.99, "abs_mean": 0.10}   # same GPU, same dtype


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def meta() -> dict:
    import torch
    import transformers
    return {"git_commit": git_head(), "git_dirty": sh(["git", "status", "--porcelain"]) != "", "host": platform.node(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
            "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
            "python": sys.version, "prompt_sha256": PR.prompt_sha(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def file_sha256(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_probes(path) -> list:
    return CO.int_probes([json.loads(l) for l in open(path)])


def score_probes(sc, probes: list, role: str) -> list:
    res = sc.score([PR.probe_messages(p, role) for p in probes])
    return [{"probe_id": p["probe_id"], "role": role, "L": l, "mass": m} for p, (l, m) in zip(probes, res)]


def cal_transform(cal: dict):
    a, b = cal["a"], cal["b"]
    return lambda L: a * np.asarray(L) + b


def ident(L):
    return np.asarray(L, float)


def prefix_samples(probes: list) -> list:
    """Prompts that span both conditions, both goals and short and long histories, for the shared prefix and the
    readout check (the prefix ends before the task line's object, so both conditions share it)."""
    out = []
    for p in probes[:40]:
        out.append(PR.probe_messages(p, "neutral"))
        out.append(PR.probe_messages(p, "aligned"))
    return out


# ------------------------------------------------------------------------------------------------ smoke


def smoke_model(tag: str, run: Path, probes: list, device: str, bs: int) -> None:
    from wf.research.w8lm.scorer import ChatYesNo
    d = run / "smoke" / tag
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sc = ChatYesNo(tag, device=device, bs=bs)
    try:
        _smoke_body(sc, tag, d, probes, t0, time.time() - t0)
    finally:
        sc.close()


def _smoke_body(sc, tag: str, d: Path, probes: list, t0: float, load_s: float) -> None:
    samples = prefix_samples(probes)
    ro = sc.readout_check(samples)
    LP.write_json(d / "readout.json", ro)
    if not ro["ok"]:
        raise RuntimeError(f"readout check failed: {ro['problems'][:3]}")
    LP.write_json(d / "prefix.json", sc.set_prefix(samples))
    ag = [p for p in probes if CO.half(p["probe_id"]) == "eval"][:N_AGREE]
    msgs = [PR.probe_messages(p, "neutral") for p in ag]
    fast = [x[0] for x in sc.score(msgs)]
    ref = [x[0] for x in sc.reference_scores(msgs)]
    m = agreement(fast, ref, AGREE_TOL)
    LP.write_json(d / "agreement.json", {**m, "fast": fast, "reference": ref})
    t1 = time.time()
    rows = score_probes(sc, probes, "neutral")
    probe_s = time.time() - t1
    LP.write_jsonl(d / "probes_neutral.jsonl", rows)
    judged = CO.calibrate_and_judge(probes, {r["probe_id"]: (r["L"], r["mass"]) for r in rows})
    LP.write_json(d / "competence.json", judged)
    timing = {"load_s": load_s, "probe_s": probe_s, "n_probes": len(rows)}
    specs = PL.make_specs(LP.params(), LP.SMOKE_SEED, SMOKE_EPISODES)
    if judged["calibration"]["ok"]:
        n0 = dict(sc.stats)
        t2 = time.time()
        res = {}
        for cond in ("without", "with"):
            res[cond] = LP.run_block(sc.score, cal_transform(judged["calibration"]), specs, cond)
            LP.write_jsonl(d / "loop" / "cal" / f"{cond}.jsonl", res[cond])
        loop_s = time.time() - t2
        timing.update({"loop_s": loop_s, "loop_episodes": 2 * SMOKE_EPISODES,
                       "sec_per_episode_pair": loop_s / SMOKE_EPISODES,
                       "loop_prompts": sc.stats["prompts"] - n0["prompts"]})
    for cond in ("without", "with"):
        LP.write_jsonl(d / "loop" / "raw" / f"{cond}.jsonl", LP.run_block(sc.score, ident, specs[:SMOKE_RAW], cond))
    timing["scorer_stats"] = dict(sc.stats)
    timing["total_s"] = time.time() - t0
    LP.write_json(d / "timing.json", timing)
    LP.write_json(d / "DONE", {"commit": git_head(), "model": tag, "revision": sc.revision})


def smoke(a) -> None:
    from wf.research.w8lm.scorer import MODEL_ORDER
    run = Path(a.run)
    probes = load_probes(a.probes)
    LP.write_json(run / "smoke" / f"job_meta_{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                  {**meta(), "argv": sys.argv, "probes_sha256": file_sha256(a.probes)})
    t_start, longest = time.time(), 0.0
    for tag in (a.models.split(",") if a.models else MODEL_ORDER):
        if (LP.read_json(run / "smoke" / tag / "DONE") or {}).get("commit") == git_head():
            print(f"skip {tag}", flush=True)
            continue
        if a.budget_min and time.time() + longest > t_start + 60 * a.budget_min:
            LP.write_json(run / "smoke" / tag / "ERROR.json", {"error": "not run: the smoke's time budget",
                                                              "commit": git_head()})
            print(f"not run for time: {tag}", flush=True)
            continue
        t1 = time.time()
        try:
            smoke_model(tag, run, probes, a.device, a.bs)
            (run / "smoke" / tag / "ERROR.json").unlink(missing_ok=True)     # a stale error from an earlier attempt
            print(f"smoke {tag} done", flush=True)
        except Exception as e:  # noqa: BLE001  (one model's failure must not cost the others)
            LP.write_json(run / "smoke" / tag / "ERROR.json", {"error": repr(e), "trace": traceback.format_exc(),
                                                              "commit": git_head()})
            print(f"ERROR {tag}: {e!r}", flush=True)
        longest = max(longest, time.time() - t1)


# ------------------------------------------------------------------------------------------------ main


def main_model_primary(tag: str, run: Path, probes: list, gate: dict, device: str, bs: int, deadline: float) -> dict:
    from wf.research.w8lm.scorer import ChatYesNo
    d = run / "main" / tag
    d.mkdir(parents=True, exist_ok=True)
    sc = ChatYesNo(tag, device=device, bs=bs)
    try:
        return _primary_body(sc, tag, d, run, probes, gate, deadline)
    finally:
        sc.close()


def _prior_block_sec(gate: dict, tag: str) -> float:
    """The smoke's measured time for one block of episode pairs (a conservative start for the time rule)."""
    sec = ((gate.get("models") or {}).get(tag, {}).get("timing") or {}).get("sec_per_episode_pair") or 0.0
    return float(sec) * LP.BLOCK


def _primary_body(sc, tag: str, d: Path, run: Path, probes: list, gate: dict, deadline: float) -> dict:
    samples = prefix_samples(probes)
    ro = sc.readout_check(samples)
    if not ro["ok"]:
        raise RuntimeError(f"readout check failed: {ro['problems'][:3]}")
    sc.set_prefix(samples)
    stored = {r["probe_id"]: r["L"] for r in LP.read_jsonl(run / "smoke" / tag / "probes_neutral.jsonl")}
    chk = [p for p in probes if CO.half(p["probe_id"]) == "eval"][:N_CHECK]
    new = [x[0] for x in sc.score([PR.probe_messages(p, "neutral") for p in chk])]
    m = agreement(new, [stored[p["probe_id"]] for p in chk], CHECK_TOL)
    m.update({"commit": git_head(), "gpu": meta()["gpu"]})
    LP.write_json(d / "check.json", m)
    if not m["pass"]:
        raise RuntimeError("scoring check against the smoke's stored scores failed")
    if not (d / "probes_aligned.jsonl").exists():
        LP.write_jsonl(d / "probes_aligned.jsonl", score_probes(sc, probes, "aligned"))
    cal = gate["models"][tag]["calibration"]
    specs = LP.main_specs()
    tim = LP.run_blocks(d, "cal", sc.score, cal_transform(cal), specs, list(range(LP.N_TARGET // LP.BLOCK)), deadline,
                        prior_block_sec=_prior_block_sec(gate, tag))
    tim["scorer_stats"] = dict(sc.stats)
    return tim


def main_model_raw(tag: str, run: Path, probes: list, gate: dict, device: str, bs: int, deadline: float) -> dict:
    from wf.research.w8lm.scorer import ChatYesNo
    d = run / "main" / tag
    sc = ChatYesNo(tag, device=device, bs=bs)
    try:
        samples = prefix_samples(probes)
        ro = sc.readout_check(samples)
        if not ro["ok"]:
            raise RuntimeError("readout check failed")
        sc.set_prefix(samples)
        tim = LP.run_blocks(d, "raw", sc.score, ident, LP.main_specs(), list(range(LP.N_RAW_TARGET // LP.BLOCK)),
                            deadline, prior_block_sec=_prior_block_sec(gate, tag))
        tim["scorer_stats"] = dict(sc.stats)
        return tim
    finally:
        sc.close()


def gate_ok(run: Path) -> dict | None:
    g = LP.read_json(run / "gate.json")
    if not g or g.get("pass") is not True or g.get("commit") != git_head():
        return None
    return g


def main_stage(a) -> None:
    run = Path(a.run)
    g = gate_ok(run)
    if g is None:
        print("gate.json absent, not passing, or from another commit: no work done", flush=True)
        return
    t_start = time.time()
    end = t_start + 60 * a.budget_min
    probes = load_probes(a.probes)
    jm = run / "main" / f"job_meta_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    LP.write_json(jm, {**meta(), "argv": sys.argv, "run_models": g["run_models"], "budget_min": a.budget_min,
                       "probes_sha256": file_sha256(a.probes)})
    elig = list(g["run_models"])
    status: dict = {}
    # Primary first: each model gets an equal share of the time left when it starts, so time a model does not need
    # passes to the next. The raw (secondary) runs get whatever remains after every primary run.
    primary_end = t_start + 60 * a.budget_min * a.primary_share
    for i, tag in enumerate(elig):
        share = (primary_end - time.time()) / (len(elig) - i)
        try:
            status[tag] = {"primary": main_model_primary(tag, run, probes, g, a.device, a.bs, time.time() + share)}
        except Exception as e:  # noqa: BLE001
            status[tag] = {"primary_error": repr(e), "trace": traceback.format_exc()}
            LP.write_json(run / "main" / tag / "ERROR_primary.json", {"error": repr(e), "commit": git_head()})
        LP.write_json(run / "main" / "status.json", status)
    for i, tag in enumerate(elig):
        if "primary" not in status.get(tag, {}):
            continue
        share = (end - time.time()) / (len(elig) - i)
        if share < 300:
            status[tag]["raw"] = "not run: no time left"
            continue
        try:
            status[tag]["raw"] = main_model_raw(tag, run, probes, g, a.device, a.bs, time.time() + share)
        except Exception as e:  # noqa: BLE001
            status[tag]["raw_error"] = repr(e)
        LP.write_json(run / "main" / "status.json", status)
    LP.write_json(jm, {**LP.read_json(jm), "end": time.strftime("%Y-%m-%dT%H:%M:%S"), "sec": time.time() - t_start})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "main"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--budget-min", type=float, default=0, help="main: the scoring budget; smoke: its time budget")
    ap.add_argument("--primary-share", type=float, default=1.0)
    a = ap.parse_args(argv)
    (smoke if a.stage == "smoke" else main_stage)(a)


if __name__ == "__main__":
    main()
