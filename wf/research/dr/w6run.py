"""DR on W6's from-scratch platform (notes/research/DR_design.md, section 7). CPU.

    python -m wf.research.dr.w6run --runlist LIST --outroot ROOT --probes PROBES.jsonl --workers 24

W6's frozen code (wf/research/w6/, copied unchanged from research-W6-design-frozen-2026-12-11; a test checks the
bytes) trains a small Transformer (2 layers, width 128, 4 heads, about 0.41 million weights) from random weights on
atomic symbols ("sym" rendering: one token per task, per action and per outcome) and scores probes in B's score
format. Its function train_and_score(cfg, tmp, probes) is called unchanged. The only addition is the source of
trajectories: W6's data module gives trajectories for W6's arms only, so this module installs a wrapper around
wf.research.w6.data.trajectories that returns DR's episodes (wf.research.dr.family.episodes) for DR's arm names and
calls W6's own function otherwise. The training data of a DR arm and seed are therefore the same episodes as the OLMo
run of that arm and seed, in W6's symbolic rendering.

Run-list line:  ARM SEED N_TRAIN STEPS LR INIT
  INIT  scratch  random weights (W6's seed-dependent initialization)
        w6pre    W6's goal-free stage-1 model of the same seed (W6's main recipe: 80,000 goal-free tester episodes,
                 4,000 steps), read from W6's outputs at W6_PRE_ROOT; its SHA-256 is recorded in config.json
Output:         ROOT/n<N_TRAIN>_s<STEPS>_lr<LR>_<INIT>/ARM/seed<SEED>/ with W6's files (scores_final.jsonl.gz in B's score
                format).
A run is written to DIR.tmp and renamed to DIR when complete; a run with DIR/DONE is skipped (W6's semantics).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from wf.research.dr import family as F

_W6_TRAJECTORIES = None


def install():
    """Import W6's platform (it needs torch) and route its trajectory function to DR's episodes for DR's arm names.
    Idempotent; called in every worker process before training."""
    global _W6_TRAJECTORIES
    from wf.research.w6 import data as W6D
    from wf.research.w6 import run as W6R
    if _W6_TRAJECTORIES is None:
        _W6_TRAJECTORIES = W6D.trajectories

        def _trajectories(gen: str, arm: str, n: int, seed: int):
            if arm in F.ARMS:
                if gen != F.GEN:
                    raise ValueError("DR arms exist for LR1 only")
                return [(task, steps) for task, steps, _ in F.episodes(arm, n, seed)]
            return _W6_TRAJECTORIES(gen, arm, n, seed)

        W6D.trajectories = _trajectories        # W6R.encode_all looks it up on the module at call time
    return W6D, W6R

W6_PRE_ROOT = os.environ.get("W6_PRE_ROOT",
                             "/storage/ice1/2/1/gmat3/research/W6/out/runs/pre/sym/ref/n80000/LR1/hist")
CONFIG = "ref"
RENDERING = "sym"
BS = 128


def parse_runlist(path: str) -> list[dict]:
    out = []
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            arm, seed, n, steps, lr, init = line.split()
            if init not in ("scratch", "w6pre"):
                raise ValueError(f"INIT must be scratch or w6pre: {line}")
            out.append({"arm": arm, "seed": int(seed), "n_train": int(n), "steps": int(steps), "lr": float(lr),
                        "init": init})
    return out


def run_dir(root: str | Path, ln: dict) -> Path:
    return (Path(root) / f"n{ln['n_train']}_s{ln['steps']}_lr{ln['lr']:g}_{ln['init']}" / ln["arm"]
            / f"seed{ln['seed']}")


def init_path(ln: dict) -> str | None:
    return None if ln["init"] == "scratch" else str(Path(W6_PRE_ROOT) / f"seed{ln['seed']}" / "model_final.pt")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def one_run(ln: dict, root: str, probes_path: str, probes_sha: str, commit: str) -> str:
    import torch
    torch.set_num_threads(1)
    _, W6R = install()
    out = run_dir(root, ln)
    init = init_path(ln)
    if init is not None and not Path(init).exists():
        raise FileNotFoundError(init)
    cfg = {"gen": F.GEN, "arm": ln["arm"], "seed": ln["seed"], "rendering": RENDERING, "config": CONFIG,
           "n_train": ln["n_train"], "n_val": 1000, "steps": ln["steps"], "bs": BS, "lr": ln["lr"],
           "save_model": False, "curve": True, "init_from": init, "probes_sha": probes_sha,
           "init_sha": hashlib.sha256(open(init, "rb").read()).hexdigest() if init else None,
           "git_commit": commit, "platform": "w6-scratch"}
    if (out / "DONE").exists():
        if json.load(open(out / "config.json")) != cfg:
            raise RuntimeError(f"config in {out} differs from this invocation; refusing to mix runs")
        return "skip"
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    json.dump(cfg, open(tmp / "config.json", "w"), indent=1, sort_keys=True)
    probes = [json.loads(l) for l in open(probes_path)]
    probes = [p for p in probes if p["gen"] == F.GEN]
    t0 = time.time()
    res = W6R.train_and_score(cfg, tmp, probes)
    meta = {"start_unix": t0, "sec": round(time.time() - t0, 1), "host": os.uname().nodename,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__, **res}
    json.dump(meta, open(tmp / "run_meta.json", "w"), indent=1)
    (tmp / "DONE").write_text("ok\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return "done"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runlist", required=True)
    ap.add_argument("--outroot", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--gate", default=None, help="gate file that must say pass: true (else no work)")
    a = ap.parse_args(argv)
    if a.gate and json.load(open(a.gate)).get("pass") is not True:
        print("gate absent or not passing: no work done"); return 0
    commit = git_commit()
    if len(commit) != 40:
        raise SystemExit(f"could not read the git commit: {commit!r}")
    sha = hashlib.sha256(open(a.probes, "rb").read()).hexdigest()
    lines = parse_runlist(a.runlist)
    errors = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one_run, ln, a.outroot, a.probes, sha, commit): ln for ln in lines}
        for fu in as_completed(futs):
            ln = futs[fu]
            try:
                print(json.dumps({**ln, "status": fu.result()}), flush=True)
            except Exception:  # noqa: BLE001
                errors.append(ln)
                print(json.dumps({**ln, "status": "error"}), traceback.format_exc(), flush=True)
    print(f"{len(lines) - len(errors)} of {len(lines)} runs done or skipped; {len(errors)} errors", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
