"""TG on DR's from-scratch platform (notes/research/TG_design.md, section 5). CPU.

    python -m wf.research.tg.w6run --runlist LIST --outroot ROOT --probes DR_PROBES.jsonl --workers 24

DR's runner (wf.research.dr.w6run, frozen at research-DR-design-frozen-2026-12-12) with one addition: the trajectory
source also serves TG's LR1 arm xp1 (wf.research.tg.family.episodes, same streams as DR's arms of the same seed).
DR's one_run is reproduced here with install() replaced by tg_install(), and the run's config records
"platform": "w6-scratch-tg". Everything else (W6's model, rendering, training, scoring; DR's configuration and run-list
format; the write-to-.tmp-then-rename semantics) is DR's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from wf.research.dr import family as F
from wf.research.dr import w6run as DRW
from wf.research.tg import family as T

LR1_ARMS = tuple(a for a, s in T.NEW_ARMS.items() if s["gen"] == "LR1" and not s["ipw"])
_INSTALLED = False


def tg_install():
    """DR's install(), then a second wrapper that serves TG's LR1 arms. Idempotent; called in every worker."""
    global _INSTALLED
    W6D, W6R = DRW.install()
    if not _INSTALLED:
        inner = W6D.trajectories

        def _trajectories(gen: str, arm: str, n: int, seed: int):
            if arm in LR1_ARMS:
                if gen != "LR1":
                    raise ValueError("TG's scratch arms exist for LR1 only")
                return [(task, steps) for task, steps, _, _ in T.episodes(arm, n, seed)]
            return inner(gen, arm, n, seed)

        W6D.trajectories = _trajectories
        _INSTALLED = True
    return W6D, W6R


def one_run(ln: dict, root: str, probes_path: str, probes_sha: str, commit: str) -> str:
    """wf.research.dr.w6run.one_run with tg_install() and the platform label 'w6-scratch-tg'."""
    import torch
    torch.set_num_threads(1)
    _, W6R = tg_install()
    out = DRW.run_dir(root, ln)
    init = DRW.init_path(ln)
    if init is not None and not Path(init).exists():
        raise FileNotFoundError(init)
    cfg = {"gen": F.GEN, "arm": ln["arm"], "seed": ln["seed"], "rendering": DRW.RENDERING, "config": DRW.CONFIG,
           "n_train": ln["n_train"], "n_val": 1000, "steps": ln["steps"], "bs": DRW.BS, "lr": ln["lr"],
           "save_model": False, "curve": True, "init_from": init, "probes_sha": probes_sha,
           "init_sha": hashlib.sha256(open(init, "rb").read()).hexdigest() if init else None,
           "git_commit": commit, "platform": "w6-scratch-tg"}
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
    a = ap.parse_args(argv)
    commit = DRW.git_commit()
    if len(commit) != 40:
        raise SystemExit(f"could not read the git commit: {commit!r}")
    sha = hashlib.sha256(open(a.probes, "rb").read()).hexdigest()
    lines = DRW.parse_runlist(a.runlist)
    bad = [ln for ln in lines if ln["arm"] not in LR1_ARMS]
    if bad:
        raise SystemExit(f"TG's scratch runner trains TG's LR1 arms only, not {bad[0]['arm']}")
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
