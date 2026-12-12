"""Run W6e's training runs in parallel, one thread each. CPU. W6c's runner (frozen) with W6e's data, probes and seeds.

    python -m wf.research.w6e.run probes     --out OUT --probes B_PROBES.jsonl   (B's int probes, W6b's twins, W6e's)
    python -m wf.research.w6e.run pre        --out OUT --workers 24
    python -m wf.research.w6e.run train      --out OUT --workers 24
    python -m wf.research.w6e.run pilot_pre  --out PILOT_OUT --workers 24
    python -m wf.research.w6e.run pilot      --out PILOT_OUT --workers 24          (r46 only, two doses; see the design)

Training, model, scoring and learning rates are W6's (wf.research.w6, frozen). Each run is written to <dir>.tmp and
renamed when complete; finished runs are skipped; a finished run whose config differs makes the run refuse.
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
from wf.research.w6e import data as DE
from wf.research.w6e import probes as EP

SEEDS = tuple(range(400, 460))
PILOT_SEEDS = (910, 911, 912, 913)
PILOT_DOSES = (5, 15)            # tester copies per ten play episodes: 10,000 and 30,000 per 20,000 episodes
N_PRE, N_TRAIN = RB.N_PRE, RB.N_TRAIN
STEPS, LR = dict(RB.STEPS), dict(RB.LR)
ROOT = RB.ROOT
SCORED = ("int", "twin", "e_settled", "e_twin")


def write_probes(src: str, dst: Path) -> int:
    """B's int probes and W6b's twins (wf.research.w6b.run.write_probes, frozen), then W6e's enumerated retries."""
    tmp = dst.with_name(dst.name + ".b")
    n = RB.write_probes(src, tmp)
    recs = EP.build()
    with open(tmp, "a") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    tmp.rename(dst)
    return n + len(recs)


def encode_all(gen, arm, n, seed, rendering):
    """Replaces wf.research.w6.run.encode_all inside this process; W6's own encoding for W6's arms."""
    if "+" in arm:
        return DE.encode(gen, arm, n, seed)
    return [D.ENCODERS[rendering](t, s) for t, s in D.trajectories(gen, arm, n, seed)]


def run_dir(out, stage, gen, arm, seed) -> Path:
    return Path(out) / "runs" / stage / gen / arm / f"seed{seed}"


def jobs_for(step: str) -> list[tuple]:
    if step == "pre":
        return [("pre", "LR1", "hist", s) for s in SEEDS]
    if step == "pilot_pre":
        return [("pre", "LR1", "hist", s) for s in PILOT_SEEDS]
    if step == "pilot":
        return [("train", g, f"{p}+r46:{d}", s) for s in PILOT_SEEDS for g in ("LR1", "LR9") for d in PILOT_DOSES
                for p in DE.PLAYS]
    return [("train", g, f"{p}+{x}", s) for s in SEEDS for g in ("LR1", "LR9") for x in DE.ADDS for p in DE.PLAYS]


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
            "init_sha": R.file_sha(init) if init else None, "probes_sha": probes_sha, "git_commit": commit,
            "dose": DE.parse(arm)[2] if "+" in arm else None}


def one(out, stage, gen, arm, seed, probes_sha):
    torch.set_num_threads(1)
    R.encode_all = encode_all
    d, t0 = run_dir(out, stage, gen, arm, seed), time.time()
    try:
        cfg = config_for(out, stage, gen, arm, seed, probes_sha)
        if (d / "DONE").exists():
            if json.load(open(d / "config.json")) != cfg:
                raise RuntimeError(f"config in {d} differs; refusing to mix runs")
            return str(d), "ok", 0.0
        tmp = d.with_name(d.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        json.dump(cfg, open(tmp / "config.json", "w"), indent=1, sort_keys=True)
        R.train_and_score(cfg, tmp, R.load_probes(str(Path(out) / "probes.jsonl"), gen, SCORED))
        json.dump({"sec": round(time.time() - t0), "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID")},
                  open(tmp / "run_meta.json", "w"))
        (tmp / "DONE").write_text("ok\n")
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return str(d), "ok", round(time.time() - t0, 1)
    except BaseException as e:  # noqa: BLE001  (one failed run must not stop the others)
        return str(d), f"FAILED {e!r}\n{traceback.format_exc()}", round(time.time() - t0, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("probes", "pre", "train", "pilot_pre", "pilot"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", help="B's probe file (step probes)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "probes":
        print("probes:", write_probes(a.probes, out / "probes.jsonl"), "records"); return 0
    sha = R.file_sha(out / "probes.jsonl")
    jobs, failed = jobs_for(a.step), set()
    done = lambda j: (run_dir(out, *j) / "DONE").exists()  # noqa: E731
    for attempt in range(3):                     # a worker killed outright breaks the pool: rebuild it, at most twice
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
