"""ESp power and precision (notes/research/ESp_design.md, section 13). Laptop, a few seconds.

Paired t-test over n = 23 seeds; Holm's strictest level 0.05/4; equivalence by a TOST at the same level (the interval at
level 1 - 2 alpha inside the margin). The seed SD is drawn from its sampling distribution in each simulated study.
"""
import json
import sys

import numpy as np
from scipy import stats

N, M = 23, 4


def sim(delta, sd, margin, n=N, m=M, nsim=200_000, seed=1):
    rng = np.random.default_rng(seed)
    df = n - 1
    est = rng.normal(delta, sd / np.sqrt(n), nsim)
    se = sd * np.sqrt(rng.chisquare(df, nsim) / df) / np.sqrt(n)
    a = 0.05 / m
    p = 2 * stats.t.sf(np.abs(est / se), df)
    q = stats.t.ppf(1 - a, df)
    return float((p <= a).mean()), float(((est - q * se > -margin) & (est + q * se < margin)).mean())


ROWS = [("T1", 0.25, 0.25), ("T1", 0.35, 0.25), ("T2/T3", 0.35, 0.25), ("T2/T3", 0.50, 0.25),
        ("T4", 0.15, 0.15), ("T4", 0.25, 0.15)]

if __name__ == "__main__":
    out = {}
    for name, sd, margin in ROWS:
        for d in (0.0, 0.1, 0.25, 0.4):
            diff, eq = sim(d, sd, margin)
            out[f"{name}|sd{sd}|true{d}"] = {"difference": round(diff, 3), "no_difference": round(eq, 3)}
            print(f"{name} sd {sd} true {d}: difference {diff:.2f}, no difference {eq:.2f}")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1, sort_keys=True)
