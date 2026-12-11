"""Run the lines of a W6 run list in parallel worker processes, one thread each (W6 design, section 7).

    python -m wf.research.w6.batch --runlist LIST --outroot ROOT --probes PROBES.jsonl --workers 12 \
        [--gate GATE.json] [--require-key sym|ref] [--expansion-gate GATE2.json]

Run-list line:  STAGE GEN ARM SEED RENDERING CONFIG N_TRAIN [save]
Output:         ROOT/STAGE/RENDERING/CONFIG/n<N_TRAIN>/GEN/ARM/seed<SEED>/

Gates (checked before any work; the job exits 0 with "no work done" if a gate does not pass):
  --gate            gate.json from scripts/research/W6_gate.py; must have "pass": true. The learning rate of each line
                    is gate["configs"]["<rendering>|<config>"]["lr"]; a line whose configuration did not pass its own
                    competence check is skipped and logged (never run with another rate).
  --expansion-gate  gate2.json from scripts/research/W6_analysis.py --stage 1; must have "pass": true.
Each run resumes or is skipped by its DONE file (wf.research.w6.run).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from wf.research.w6 import run as R

STEPS = 4000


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


def _one(ln, root, probes, probes_sha, lr, steps):
    os.environ["W6_THREADS"] = "1"
    out = run_dir(root, ln)
    argv = ["--out", str(out), "--gen", ln["gen"], "--arm", ln["arm"], "--seed", str(ln["seed"]),
            "--probes", probes, "--probes-sha", probes_sha, "--rendering", ln["rendering"], "--config", ln["config"],
            "--n-train", str(ln["n_train"]), "--steps", str(steps), "--lr", repr(lr)]
    if ln["save"]:
        argv.append("--save-model")
    t = time.time()
    try:
        R.run(argv)
        return str(out), "ok", round(time.time() - t, 1)
    except BaseException as e:  # noqa: BLE001  (one failed run must not stop the others)
        return str(out), f"FAILED {e!r}\n{traceback.format_exc()}", round(time.time() - t, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runlist", required=True)
    ap.add_argument("--outroot", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--gate", required=True)
    ap.add_argument("--expansion-gate", default=None)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args(argv)
    if not gate_ok(a.gate):
        print(f"GATE {a.gate} absent or not passing: no work done"); return 0
    if a.expansion_gate and not gate_ok(a.expansion_gate):
        print(f"EXPANSION GATE {a.expansion_gate} absent or not passing: no work done"); return 0
    gate = json.load(open(a.gate))
    probes_sha = R.file_sha(a.probes)
    if gate.get("probes_sha") and gate["probes_sha"] != probes_sha:
        print("probe file differs from the one the gate used: no work done"); return 3
    lines = parse_runlist(a.runlist)
    todo = []
    for ln in lines:
        key = f"{ln['rendering']}|{ln['config']}"
        c = gate.get("configs", {}).get(key)
        if not c or c.get("pass") is not True:
            print(f"skip {run_dir(a.outroot, ln)}: configuration {key} did not pass its competence check")
            continue
        if (run_dir(a.outroot, ln) / "DONE").exists():
            print(f"done {run_dir(a.outroot, ln)}")
            continue
        todo.append((ln, c["lr"]))
    print(f"{len(lines)} lines, {len(todo)} to run, {a.workers} workers, steps {a.steps}", flush=True)
    n_fail = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, ln, a.outroot, a.probes, probes_sha, lr, a.steps) for ln, lr in todo]
        for f in as_completed(futs):
            out, status, sec = f.result()
            print(f"{time.strftime('%H:%M:%S')} {status.splitlines()[0]} {sec}s {out}", flush=True)
            if status != "ok":
                n_fail += 1
                print(status, flush=True)
    print(f"finished: {len(todo) - n_fail} ok, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
