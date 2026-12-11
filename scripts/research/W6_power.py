"""Power and sensitivity of W6's seed-paired tests (W6 design, section 6). CPU, seconds.

    python scripts/research/W6_power.py notes/research/W6_power.json

Anchors: the seed-level standard deviations of B's privileged-minus-replayed differences. For the excess (nats) they
come from B's per-seed values (B_results.md section 5, tests 1 and 2). For the settled probability shift B reports the
privileged arm's seed mean and 95% interval (section 6.2, three seeds); the spread is the interval's half-width
divided by t(0.975, 2) / sqrt(3). Both are from a different learner (OLMo 2 1B with LoRA, three seeds), so the
simulation spans half to four times the largest anchor. Per spread, true effect and seed count it reports the
probability of each reading: difference (Holm's strictest step, alpha = 0.05 / 4), no difference (90% interval inside
the margin, not a difference), not determined.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy import stats

E_SD = {"LR9": float(np.std([1.45, 1.58, 1.27], ddof=1)), "LR1": float(np.std([1.32, 1.71, 1.66], ddof=1))}
_h = stats.t.ppf(0.975, 2) / math.sqrt(3)
GP_SD = {"LR9": (0.281 - 0.221) / _h, "LR1": (0.506 - 0.181) / _h}
QUANTITIES = {"excess_nats": (E_SD, 0.25, (0.0, 0.25, 0.5, 1.0)), "settled_shift": (GP_SD, 0.05, (0.0, 0.02, 0.05, 0.1))}


def sim(sd, eff, n, margin, reps=20000, seed=0):
    x = np.random.default_rng(seed).normal(eff, sd, size=(reps, n))
    m, se = x.mean(1), x.std(1, ddof=1) / math.sqrt(n)
    p = 2 * stats.t.sf(np.abs(m / se), n - 1)
    q = stats.t.ppf(0.95, n - 1)
    diff = p <= 0.05 / 4
    within = (m - q * se >= -margin) & (m + q * se <= margin)
    return {"difference": round(float(diff.mean()), 3), "no_difference": round(float((within & ~diff).mean()), 3),
            "not_determined": round(float((~within & ~diff).mean()), 3)}


def main(out):
    res = {}
    for q, (anchors, margin, effects) in QUANTITIES.items():
        top = max(anchors.values())
        res[q] = {"anchor_sd": {k: round(v, 4) for k, v in anchors.items()}, "margin": margin, "grid": {}}
        for f in (0.5, 1, 2, 4):
            sd = f * top
            ncp = stats.t.ppf(1 - 0.05 / 8, 59) + stats.t.ppf(0.8, 59)
            res[q]["grid"][f"sd {sd:.3f} ({f} x B's largest)"] = {
                **{f"effect {e}": sim(sd, e, 60, margin) for e in effects},
                "smallest effect detected with 80% power": round(float(ncp * sd / math.sqrt(60)), 4)}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
