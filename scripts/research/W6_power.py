"""Power and sensitivity of W6's seed-paired tests (W6 design, section 6.4). CPU, seconds.

    python scripts/research/W6_power.py notes/research/W6_power.json

Anchors: the seed-level standard deviations of B's P - PR differences (B_results.md section 5, per-seed values for
tests 1-4, three seeds each, OLMo 2 1B LoRA). A from-scratch learner's seed spread is unknown before data, so the
simulation spans 0.5x to 4x the largest anchor. For each spread, true effect and seed count it reports:
  P(difference)       Holm at family size m, worst case: the test is the last in Holm's order (alpha / 1 = 0.05) or
                      the first (alpha / m); both are given
  P(no difference)    the 90% interval inside +-0.25 nats (and not a difference)
  P(not determined)   the rest
Family 2 (data volume, capacity) is a difference of two seed-paired differences, so its spread is sqrt(2) times the
single-contrast spread if the two are independent across cells (they share the seed's initialization, which makes
this conservative if anything).
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy import stats

B_PER_SEED = {   # B_results.md section 5, P - PR per-seed differences, seeds 0, 1, 2
    "E_LR9": [1.45, 1.58, 1.27], "E_LR1": [1.32, 1.71, 1.66],
    "Gset_LR9": [1.23, 1.96, 0.89], "Gset_LR1": [1.37, 0.86, 0.62],
}
MARGIN = 0.25


def sim(sd, effect, n, m, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(effect, sd, size=(reps, n))
    mean, s = x.mean(1), x.std(1, ddof=1)
    se = s / math.sqrt(n)
    t = mean / se
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    q90 = stats.t.ppf(0.95, n - 1)
    within = (mean - q90 * se >= -MARGIN) & (mean + q90 * se <= MARGIN)
    diff_first = p <= 0.05 / m
    diff_last = p <= 0.05
    return {"P_difference_alpha_over_m": float(diff_first.mean()), "P_difference_alpha": float(diff_last.mean()),
            "P_no_difference": float((within & ~diff_first).mean()),
            "P_not_determined": float((~within & ~diff_first).mean())}


def main(out):
    anchors = {k: float(np.std(v, ddof=1)) for k, v in B_PER_SEED.items()}
    top = max(anchors.values())
    sds = sorted({round(f * top, 3) for f in (0.5, 1, 2, 4)})
    res = {"anchors_sd": anchors, "margin": MARGIN, "primary": {}, "second": {}}
    for n in (20, 40):
        for sd in sds:
            for eff in (0.0, 0.25, 0.5, 1.0):
                res["primary"][f"n{n}|sd{sd}|effect{eff}"] = sim(sd, eff, n, 4)
                res["second"][f"n{n}|sd{round(sd * math.sqrt(2), 3)}|effect{eff}"] = sim(sd * math.sqrt(2), eff, n, 2)
    # smallest effect detected with 80% power at alpha/4 (primary) and alpha/2 (second), n = 40
    for fam, m, k in (("primary", 4, 1.0), ("second", 2, math.sqrt(2))):
        res[f"mde80_{fam}_n40"] = {}
        for sd in sds:
            s = sd * k
            ncp = stats.t.ppf(1 - 0.05 / m / 2, 39) + stats.t.ppf(0.8, 39)
            res[f"mde80_{fam}_n40"][str(round(s, 3))] = round(float(ncp * s / math.sqrt(40)), 3)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith("mde") or k == "anchors_sd"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
