"""Run the lines of a W6 run list in parallel worker processes, one thread each (W6 design, section 9).

    python -m wf.research.w6.batch --runlist LIST --outroot ROOT --probes PROBES.jsonl --workers 24 \
        --gate GATE.json [--expansion-gate GATE2.json]

Run-list line:  STAGE GEN ARM SEED RENDERING CONFIG N_TRAIN [save]
Output:         ROOT/STAGE/RENDERING/CONFIG/n<N_TRAIN>/GEN/ARM/seed<SEED>/

Stages:
  pre   pretraining on goal-free history-focused tester trajectories (arm hist, LR1); the weights are always saved
  ft    training on an arm's trajectories, starting from the same seed's pre run (same rendering and configuration)
  scr   the same training from random weights
  lr    learning-rate and competence runs of the gate (written by scripts/research/W6_gate.py, not by run lists)

Gates (checked before any work; the process exits 0 with "no work done" if a gate does not pass):
  --gate            gate.json from scripts/research/W6_gate.py: must have "pass": true. Each line's learning rate is
                    gate["configs"]["<rendering>|<config>"]["lr_<stage>"]; a configuration that did not pass its own
                    competence check is skipped and logged.
  --expansion-gate  gate2.json from scripts/research/W6_analysis.py --stage screen: must have "pass": true.
An ft line whose pre run is missing fails and is logged. Each run resumes or is skipped by its DONE file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from wf.research.w6 import run as R

N_PRE = 80_000                        # goal-free pretraining trajectories
STEPS = {"pre": 4000, "ft": 2000, "scr": 2000}
CURVE_ARMS = ("P", "PR")              # learning curves are scored for these training runs only (disk space)
MAX_POOL_REBUILDS = 2


def gate_ok(path: str | None) -> bool:
    if not path:
        return True
    try:
        return json.load(open(path)).get("pass") is True
    except (OSError, json.JSONDecodeError):
        return False


def parse_runlist(path: str) -> list[dict]:
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = line.split()
        out.append({"stage": f[0], "gen": f[1], "arm": f[2], "seed": int(f[3]), "rendering": f[4], "config": f[5],
                    "n_train": int(f[6]), "save": len(f) > 7 and f[7] == "save"})
    return out


def run_dir(root: str, ln: dict) -> Path:
    return (Path(root) / ln["stage"] / ln["rendering"] / ln["config"] / f"n{ln['n_train']}" / ln["gen"] / ln["arm"]
            / f"seed{ln['seed']}")


def pre_line(ln: dict) -> dict:
    """The pretraining run an ft line starts from: same seed, rendering and configuration."""
    return {"stage": "pre", "gen": "LR1", "arm": "hist", "seed": ln["seed"], "rendering": ln["rendering"],
            "config": ln["config"], "n_train": N_PRE}


def argv_for(ln: dict, root: str, probes: str, probes_sha: str, lr: float) -> list[str]:
    argv = ["--out", str(run_dir(root, ln)), "--gen", ln["gen"], "--arm", ln["arm"], "--seed", str(ln["seed"]),
            "--probes", probes, "--probes-sha", probes_sha, "--rendering", ln["rendering"], "--config", ln["config"],
            "--n-train", str(ln["n_train"]), "--steps", str(STEPS[ln["stage"]]), "--lr", repr(lr)]
    if ln["stage"] == "ft":
        src = run_dir(root, pre_line(ln)) / "model_final.pt"
        if not src.exists():
            raise FileNotFoundError(f"pretraining run missing: {src}")
        argv += ["--init-from", str(src)]
    if ln["save"] or ln["stage"] == "pre":
        argv.append("--save-model")
    if ln["stage"] == "ft" and ln["arm"] in CURVE_ARMS:
        argv.append("--curve")
    return argv


def _one(ln, root, probes, probes_sha, lr):
    os.environ["W6_THREADS"] = "1"
    out = str(run_dir(root, ln))
    t = time.time()
    try:
        R.run(argv_for(ln, root, probes, probes_sha, lr))
        return out, "ok", round(time.time() - t, 1)
    except BaseException as e:  # noqa: BLE001  (one failed run must not stop the others)
        return out, f"FAILED {e!r}\n{traceback.format_exc()}", round(time.time() - t, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runlist", required=True)
    ap.add_argument("--outroot", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--gate", required=True)
    ap.add_argument("--expansion-gate", default=None)
    a = ap.parse_args(argv)
    if not gate_ok(a.gate):
        print(f"GATE {a.gate} absent or not passing: no work done"); return 0
    if a.expansion_gate and not gate_ok(a.expansion_gate):
        print(f"EXPANSION GATE {a.expansion_gate} absent or not passing: no work done"); return 0
    gate = json.load(open(a.gate))
    probes_sha = R.file_sha(a.probes)
    if gate.get("probes_sha") and gate["probes_sha"] != probes_sha:
        print("probe file differs from the one the gate used: no work done"); return 3
    todo, missing = [], 0
    lines = parse_runlist(a.runlist)
    for ln in lines:
        key = f"{ln['rendering']}|{ln['config']}"
        c = gate.get("configs", {}).get(key)
        if not c or c.get("pass") is not True or f"lr_{ln['stage']}" not in c:
            print(f"skip {run_dir(a.outroot, ln)}: configuration {key} did not pass its competence check")
            missing += 1
            continue
        if (run_dir(a.outroot, ln) / "DONE").exists():
            continue
        todo.append((ln, c[f"lr_{ln['stage']}"]))
    print(f"{len(lines)} lines: {len(todo)} to run, {missing} skipped by gate; {a.workers} workers", flush=True)
    # A worker killed outright (out of memory, a segfault) breaks the whole pool: rebuild it over the runs not yet
    # done, at most MAX_POOL_REBUILDS times, so one bad run cannot cost the rest. A run that raises an ordinary
    # Python error is not retried here (the resumed job may retry it once).
    failed: set = set()
    for attempt in range(MAX_POOL_REBUILDS + 1):
        pending = [(ln, lr) for ln, lr in todo if not (run_dir(a.outroot, ln) / "DONE").exists()
                   and str(run_dir(a.outroot, ln)) not in failed]
        if not pending:
            break
        if attempt:
            print(f"pool broke; rebuilding (attempt {attempt + 1}), {len(pending)} runs left", flush=True)
        try:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(_one, ln, a.outroot, a.probes, probes_sha, lr) for ln, lr in pending]
                for f in as_completed(futs):
                    out, status, sec = f.result()
                    print(f"{time.strftime('%m-%d %H:%M:%S')} {status.splitlines()[0]} {sec}s {out}", flush=True)
                    if status != "ok":
                        failed.add(out)
                        print(status, flush=True)
            break
        except BrokenProcessPool:
            continue
    n_done = sum((run_dir(a.outroot, ln) / "DONE").exists() for ln, _ in todo)
    print(f"finished: {n_done} of {len(todo)} done", flush=True)
    return 0 if n_done == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
