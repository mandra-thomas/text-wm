"""Precision of the W5 primary tests with three seeds (design section 6.5). Monte Carlo, CPU.

For a seed-paired t test on 3 seeds (2 degrees of freedom) with true effect delta and seed SD sigma, the probability
of each reading, where "difference" needs an unadjusted p below 0.05/k for k = 1..4 (the Holm threshold the test
would face as the k-th smallest of four p-values from the largest: k=1 least strict, k=4 strictest) and "no difference"
needs the 90% interval inside +-0.02 nats.
    python scripts/research/W5_power.py > notes/research/w5_power.json
"""
import json
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
N, M = 200_000, 0.02
t95 = stats.t.ppf(0.95, 2)
out = []
for sigma in (0.0015, 0.005, 0.01, 0.03, 0.06):
    for delta in (0.0, 0.01, 0.02, 0.05, 0.1, 0.5):
        x = delta + sigma * rng.standard_normal((N, 3))
        m, se = x.mean(1), x.std(1, ddof=1) / np.sqrt(3)
        p = 2 * stats.t.sf(np.abs(m / se), 2)
        eq = (np.abs(m) + t95 * se) <= M
        row = {"sigma": sigma, "delta": delta}
        for k in (1, 2, 3, 4):
            row[f"P(difference|p<.05/{k})"] = round(float(np.mean(p <= 0.05 / k)), 3)
        row["P(no difference)"] = round(float(np.mean(eq & (p > 0.05 / 4))), 3)
        out.append(row)
print(json.dumps(out, indent=1))
