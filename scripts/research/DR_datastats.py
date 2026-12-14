"""What DR holds fixed and what it does not, measured on the actual training sets (notes/research/DR_design.md, section
4). No model. For every arm and seed: episodes, steps, actions by kind, takes by side and their success rates, settled
takes by type and side (exposure), rendered characters, the mean entropy of the interventional posterior (information
content), the phi coefficient between "the take is of the task's object" and success; and, exactly, the action
marginals at a sample of the arm's own histories.

    python scripts/research/DR_datastats.py OUT.json --seeds 0 1 2 3 4 5 6 7 --workers 8
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wf.research.dr import family as F


def one(args):
    arm, seed, n = args
    eps = F.episodes(arm, n, seed)
    st = F.data_stats(eps, arm)
    worst = 0.0
    for task, steps, _ in eps[:200]:
        for i in range(len(steps)):
            worst = max(worst, float(np.abs(F.action_marginals(arm, task, steps[:i]) - 1 / 24).max()))
    st["max_abs_action_marginal_minus_1_24"] = worst
    return arm, seed, st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(arm, s, a.n) for arm in F.ARM_NAMES for s in a.seeds]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for arm, seed, st in ex.map(one, jobs):
            res[f"{arm}|{seed}"] = st
    summ = {}
    for arm in F.ARM_NAMES:
        keys = sorted({k for s in a.seeds for k in res[f"{arm}|{s}"]})
        summ[arm] = {k: float(np.mean([res[f"{arm}|{s}"].get(k) or 0 for s in a.seeds])) for k in keys}
    json.dump({"per_seed": res, "mean_over_seeds": summ, "n_per_seed": a.n, "seeds": a.seeds}, open(a.out, "w"), indent=1)
    for arm in F.ARM_NAMES:
        print(arm, {k: round(v, 4) for k, v in summ[arm].items()})
