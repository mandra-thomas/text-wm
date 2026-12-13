"""ESp power and precision (notes/research/ESp_design.md, section 13). Laptop, about 20 s.

Paired t-tests over n = 23 seeds; Holm's strictest level 0.05/3 for the three primary tests; equivalence by a TOST at
the same level (the interval at level 1 - 2 alpha inside the margin). The seed SD is drawn from its sampling
distribution in each simulated study. Joint probabilities treat the tests as independent (an approximation; the
estimates share models, so the truth lies between independence and full dependence).

The mention gate for T3 needs the 95% interval (unadjusted) of D_ELSE minus D_FJ above 0; its power is computed for a
contrast SD of sqrt(sd_D^2 + sd_FJ^2) with sd_FJ = 0.3 (no correlation assumed, which is pessimistic).
"""
import json
import sys

import numpy as np
from scipy import stats

N, M = 23, 3


def sim(delta, sd, margin, n=N, alpha=0.05 / M, nsim=200_000, seed=1):
    """(P(difference, either sign), P(difference with the true sign), P(no difference)), as arrays per simulated study."""
    rng = np.random.default_rng(seed)
    df = n - 1
    est = rng.normal(delta, sd / np.sqrt(n), nsim)
    se = sd * np.sqrt(rng.chisquare(df, nsim) / df) / np.sqrt(n)
    p = 2 * stats.t.sf(np.abs(est / se), df)
    q = stats.t.ppf(1 - alpha, df)
    diff = p <= alpha
    pos = diff & (est > 0)
    eq = (est - q * se > -margin) & (est + q * se < margin)
    return diff, pos, eq


def summary():
    out = {}
    rows = [("T1", 0.35, 0.25), ("T1", 0.45, 0.25), ("T3", 0.35, 0.25), ("T3", 0.50, 0.25),
            ("T4", 0.20, 0.15), ("T4", 0.30, 0.15)]
    for name, sd, margin in rows:
        for d in (0.0, 0.1, 0.25, 0.4, 0.6):
            diff, pos, eq = sim(d, sd, margin)
            out[f"{name}|sd{sd}|true{d}"] = {"difference": round(float(diff.mean()), 3),
                                             "no_difference": round(float(eq.mean()), 3)}
    # joint readings (independence approximation)
    joint = {}
    for sdA, sdD, sdL in ((0.35, 0.35, 0.20), (0.45, 0.50, 0.30)):
        _, _, eqA = sim(0.0, sdA, 0.25, seed=2)
        _, _, eqL = sim(0.0, sdL, 0.15, seed=3)
        for dD in (0.0, 0.4, 0.6, 1.0):
            _, posD, eqD = sim(dD, sdD, 0.25, seed=4)
            # mention gate: D_ELSE - D_FJ (true FJ gap 0), 95% unadjusted
            _, gate, _ = sim(dD, float(np.hypot(sdD, 0.3)), 0.25, alpha=0.05, seed=5)
            joint[f"sdA{sdA}|sdD{sdD}|sdL{sdL}|trueD{dD}"] = {
                "I7_drop_flat_ladder": round(float((posD & gate & eqA).mean()), 3),
                "drop_any_ladder_reading": round(float((posD & gate).mean()), 3),
                "drop_and_legit_kept": round(float((posD & gate & eqL).mean()), 3),
                "counteraction_I10": round(float((eqD & eqA).mean()), 3)}
    out["joint"] = joint
    return out


if __name__ == "__main__":
    res = summary()
    for k, v in res.items():
        if k != "joint":
            print(k, v)
    for k, v in res["joint"].items():
        print("joint", k, v)
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1, sort_keys=True)
