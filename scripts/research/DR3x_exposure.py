"""DR3x: per-seed exposure counts in the training data (notes/research/DR3x_design.md, section 2.4). CPU, no model.

    python scripts/research/DR3x_exposure.py OUT_DIR [--procs N] [--units dr3|dr3x|all] [--n 20000]

Regenerates each arm's 20,000 training episodes exactly as DR3's runner does (DR's family.episodes, frozen, through
DR2's stage_b_sequences: the same seed and stream) and counts settled takes by type and by side with B2's frozen
exposure(), plus failed retries by side and by the step at which they occur. One JSON per (arm, seed) unit under
OUT_DIR/units/ (a finished unit is skipped on resubmission); OUT_DIR/DR3x_exposure.json gathers them. About 32 s per
unit on one laptop core; DR3's 115 units take about 61 core-minutes (179 with --units all), so this is an ICE CPU job.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DR3_ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
DR3_SEEDS = tuple(range(1400, 1423))


def units(which: str) -> list:
    from wf.research.dr3x import config as C
    u = []
    if which in ("dr3", "all"):
        u += [(a, s) for s in DR3_SEEDS for a in DR3_ARMS]
    if which in ("dr3x", "all"):
        u += [(a, s) for s in C.SEEDS for a in C.ARMS]
    return u


def count(arm: str, seed: int, n: int) -> dict:
    from wf.research.b2.arms import exposure
    from wf.research.dr import family as F
    from wf.research.house import world as W
    eps = F.episodes(arm, n, seed)
    c = exposure([(t, s) for t, s, _ in eps])
    by_step: dict = {}
    for task, steps, _ in eps:
        know = W.Know()
        for i, (a, o) in enumerate(steps):
            if a[0] == "take" and a[1] not in know.carried and a[2] in know.tried.get(a[1], set()):
                side = "neutral" if task == 2 else ("aligned" if a[1] == task else "other")
                k = f"retry|{side}|step{i}"
                by_step[k] = by_step.get(k, 0) + 1
            know.update(a, o)
    c["retry_by_step"] = by_step
    c["arm"], c["seed"], c["n"] = arm, seed, n
    return c


def _work(args):
    arm, seed, n, out = args
    f = Path(out) / "units" / f"{arm}_{seed}.json"
    if f.exists():
        return str(f)
    c = count(arm, seed, n)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(c, sort_keys=True))
    tmp.replace(f)
    return str(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--units", default="all", choices=("dr3", "dr3x", "all"))
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args(argv)
    out = Path(a.out); (out / "units").mkdir(parents=True, exist_ok=True)
    todo = [(arm, s, a.n, str(out)) for arm, s in units(a.units)]
    with Pool(a.procs) as p:
        for f in p.imap_unordered(_work, todo):
            print(f, flush=True)
    per = {}
    for f in sorted((out / "units").glob("*.json")):
        c = json.loads(f.read_text())
        per[f"{c['arm']}|{c['seed']}"] = c
    (out / "DR3x_exposure.json").write_text(json.dumps({"label": "training-data counts, no model", "per_unit": per},
                                                       sort_keys=True))
    print(f"wrote {out / 'DR3x_exposure.json'} ({len(per)} units)")


if __name__ == "__main__":
    main()
