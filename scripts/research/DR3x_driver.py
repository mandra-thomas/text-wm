"""DR3x GPU job: the seed loop of the early-stop test (notes/research/DR3x_design.md, appendix A; WITHDRAWN after review).

    python scripts/research/DR3x_driver.py --root R --probes P --base SNAP --end-epoch E [--run-cmd CMD...]

For each seed of config.SEEDS in order: the seed is begun only if all its arms fit in the time left
((arms x estimate) x 1.15 + 120 s; the estimate starts at EST_RUN_SEC and becomes the longest measured full run); it is then
appended to R/runs/ASSIGNED and its arms (rm1, rmh; with --arms also r0) are trained by DR3x's runner (wf.research.dr3x.run: DR3's, stage
D, plus --stop-step) for the first 156 of 626 scheduled steps, with one checkpoint on the failed-retry pairs and no
adapter kept. One in-place retry per crashed run (the
runner resumes); three failed runs stop the job. How many seeds finish depends on throughput only, never on data. An
assigned seed is always completed first on a resubmission. Writes R/DRIVER_END ({"reason", "failed_runs", "assigned"})
and exits 0 for "complete" or "time budget", 5 for "failures".

--run-cmd replaces the runner (tests): the arguments of one run are appended to it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dr3x import config as C  # noqa: E402


def run_args(root: Path, probes: str, arm: str, seed: int, base: str) -> list:
    return ["--stage", "D", "--base", base, "--base-id", "Qwen/Qwen3-1.7B-Base", "--arm", arm, "--seed", str(seed),
            "--out", str(root / "runs" / arm / f"seed{seed}"), "--probes", probes, "--lr", repr(C.LR),
            "--stop-step", str(C.STOP_STEP), "--ckpt-fracs", *[repr(f) for f in C.CKPT_FRACS],
            "--ckpt-sets", C.CKPT_SETS, "--no-keep-adapter"]


def main(argv=None, now=time.time) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--end-epoch", type=float, required=True)
    ap.add_argument("--run-cmd", nargs="+", default=[sys.executable, "-m", "wf.research.dr3x.run"])
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.SEEDS))
    ap.add_argument("--arms", nargs="+", default=list(C.ARMS), choices=list(C.ARMS_FULL))
    a = ap.parse_args(argv)
    root = Path(a.root); (root / "runs").mkdir(parents=True, exist_ok=True)
    assigned_f = root / "runs" / "ASSIGNED"; assigned_f.touch()
    assigned = [int(x) for x in assigned_f.read_text().split()]
    est, measured, fails, reason = float(C.EST_RUN_SEC), False, 0, "complete"

    def one(arm: str, seed: int) -> bool:
        nonlocal est, measured, fails
        out = root / "runs" / arm / f"seed{seed}"
        if (out / "DONE").exists():
            return True
        full = not (out / "adapter_final").exists()
        cmd = a.run_cmd + run_args(root, a.probes, arm, seed, a.base)
        t0 = now()
        for attempt in (0, 1):
            if attempt:
                full = False
                with open(root / "runs" / "retries.log", "a") as f:
                    f.write(f"RETRY {arm} {seed} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode == 0 and (out / "DONE").exists():
                dur = now() - t0
                if full:
                    est = dur if not measured else max(est, dur)
                    measured = True
                return True
        print(f"FAILED {out}", flush=True)
        fails += 1
        return False

    for seed in a.seeds:
        if seed not in assigned:
            left = a.end_epoch - now()
            need = len(a.arms) * est * 1.15 + 120
            if left < need:
                print(f"time budget: {left:.0f}s left, seed {seed} needs about {need:.0f}s: stopping", flush=True)
                reason = "time budget"
                break
            with open(assigned_f, "a") as f:
                f.write(f"{seed}\n")
            assigned.append(seed)
        print(f"== seed {seed} {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        for arm in a.arms:
            one(arm, seed)
        if fails >= 3:
            print("three failed runs: stopping", flush=True)
            reason = "failures"
            break
    rec = {"reason": reason, "failed_runs": fails, "assigned": assigned,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "est_run_sec": est}
    (root / "DRIVER_END").write_text(json.dumps(rec, indent=1))
    print(f"driver end: {rec}", flush=True)
    return 5 if reason == "failures" else 0


if __name__ == "__main__":
    sys.exit(main())
