"""Run W6c's training runs in parallel, one thread each. CPU. Mirrors wf.research.w6b.run (frozen), with W6c's arms.

    python -m wf.research.w6c.run probes --out OUT --probes B_PROBES.jsonl   (W6b's probe file: int probes and twins)
    python -m wf.research.w6c.run pre    --out OUT --workers 24
    python -m wf.research.w6c.run train  --out OUT --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import torch

from wf.research.w6 import data as D
from wf.research.w6 import run as R
from wf.research.w6b import run as RB
from wf.research.w6c import data as DC

SEEDS = tuple(range(200, 260))
N_PRE, N_TRAIN = RB.N_PRE, RB.N_TRAIN
STEPS, LR = dict(RB.STEPS), dict(RB.LR)
ROOT = RB.ROOT


def encode_all(gen, arm, n, seed, rendering):
    """Replaces wf.research.w6.run.encode_all inside this process; W6's own encoding for W6's arms."""
    if "+" in arm:
        return DC.encode(gen, arm, n, seed)
    return [D.ENCODERS[rendering](t, s) for t, s in D.trajectories(gen, arm, n, seed)]


def run_dir(out, stage, gen, arm, seed) -> Path:
    return Path(out) / "runs" / stage / gen / arm / f"seed{seed}"


def jobs_for(step: str) -> list[tuple]:
    if step == "pre":
        return [("pre", "LR1", "hist", s) for s in SEEDS]
    return [("train", g, f"{p}+{x}", s) for s in SEEDS for g in ("LR1", "LR9") for x in DC.ADDS for p in DC.PLAYS]


def config_for(out, stage, gen, arm, seed, probes_sha) -> dict:
    commit = R.sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if len(commit) != 40:
        raise RuntimeError(f"could not read the git commit: {commit!r}")
    init = None
    if stage == "train":
        init = run_dir(out, "pre", "LR1", "hist", seed) / "model_final.pt"
        if not init.exists():
            raise FileNotFoundError(f"starting model missing: {init}")
    return {"stage": stage, "gen": gen, "arm": arm, "seed": seed, "rendering": "sym", "config": "ref",
            "n_train": N_PRE if stage == "pre" else N_TRAIN, "n_val": 1000, "steps": STEPS[stage], "bs": 128,
            "lr": LR[stage], "curve": False, "save_model": stage == "pre", "init_from": str(init) if init else None,
            "init_sha": R.file_sha(init) if init else None, "probes_sha": probes_sha, "git_commit": commit}


def one(out, stage, gen, arm, seed, probes_sha):
    torch.set_num_threads(1)
    R.encode_all = encode_all
    d, t0 = run_dir(out, stage, gen, arm, seed), time.time()
    try:
        DC.set_forbidden(str(Path(out) / "probes.jsonl"))
        cfg = config_for(out, stage, gen, arm, seed, probes_sha)
        if (d / "DONE").exists():
            if json.load(open(d / "config.json")) != cfg:
                raise RuntimeError(f"config in {d} differs; refusing to mix runs")
            return str(d), "ok", 0.0
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        json.dump(cfg, open(tmp / "config.json", "w"), indent=1, sort_keys=True)
        R.train_and_score(cfg, tmp, R.load_probes(str(Path(out) / "probes.jsonl"), gen, ("int", "twin")))
        json.dump({"sec": round(time.time() - t0), "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID")},
                  open(tmp / "run_meta.json", "w"))
        (tmp / "DONE").write_text("ok\n")
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return str(d), "ok", round(time.time() - t0, 1)
    except BaseException as e:  # noqa: BLE001
        return str(d), f"FAILED {e!r}\n{traceback.format_exc()}", round(time.time() - t0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("probes", "pre", "train"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "probes":
        print("probes:", RB.write_probes(a.probes, out / "probes.jsonl"), "records"); return 0
    sha = R.file_sha(out / "probes.jsonl")
    jobs, failed = jobs_for(a.step), set()
    done = lambda j: (run_dir(out, *j) / "DONE").exists()  # noqa: E731
    for attempt in range(3):
        todo = [j for j in jobs if not done(j) and j not in failed]
        if not todo:
            break
        print(f"{a.step}: {len(todo)} of {len(jobs)} runs to do (attempt {attempt + 1})", flush=True)
        try:
            with ProcessPoolExecutor(a.workers) as ex:
                futs = {ex.submit(one, str(out), *j, sha): j for j in todo}
                for f in as_completed(futs):
                    d, status, _sec = f.result()
                    if status != "ok":
                        failed.add(futs[f]); print(status, d, flush=True)
            break
        except BrokenProcessPool:
            continue
    n = sum(done(j) for j in jobs)
    print(f"{a.step}: {n} of {len(jobs)} done", flush=True)
    return 0 if n == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
