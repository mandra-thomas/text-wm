"""Power by simulation for item B(ii) (notes/research/harm_causal_plan.md, section 3). Run before item B is computed.

    python scripts/research/hc_power.py --out notes/research/hc_power.json

Per game: pivotal decisions (aware and blind execute different actions) ~ negative binomial with mean mu (Paper A (d):
0.48 to 0.67 per episode at calibrated thresholds) and dispersion k (size parameter; 0.5 assumed, 0.11 = the natcons
archive's dispersion of settled-failing exposure, a pessimistic case). Each pivotal decision changes the executed
action's oracle regret by +1, 0 or -1; P(0) = 0.3 (both actions waste a step), and the net effect e per episode sets
P(+1) - P(-1) = e / mu. The per-game difference is tested with a one-sample t at Holm's first level (0.05 / 3) and the
90% interval half-width is recorded. B(i) power is analytic (section 4) and not simulated here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

G = 134
REPS = 4000


def sim(mu: float, k: float, e: float, rng: np.random.Generator, p0: float = 0.3) -> dict:
    d = e / mu
    p_pos = (1 - p0 + d) / 2
    p_neg = (1 - p0 - d) / 2
    if p_pos < 0 or p_neg < 0:
        return {"feasible": False}
    hits, half = 0, []
    for _ in range(REPS):
        n = rng.negative_binomial(k, k / (k + mu), size=G)
        x = np.array([rng.choice([1, 0, -1], size=m, p=[p_pos, p0, p_neg]).sum() if m else 0 for m in n], float)
        sd = x.std(ddof=1)
        if sd == 0:
            continue
        t = x.mean() / (sd / np.sqrt(G))
        p = 2 * stats.t.sf(abs(t), G - 1)
        hits += p <= 0.05 / 3
        half.append(stats.t.ppf(0.95, G - 1) * sd / np.sqrt(G))
    return {"feasible": True, "power": hits / REPS, "ci90_half_width_median": float(np.median(half))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(20261215)
    rows = []
    for mu in (0.48, 0.67):
        for k in (0.5, 0.11):
            for e in (0.1, 0.2, 0.3):
                rows.append({"mu": mu, "k": k, "effect_per_episode": e, **sim(mu, k, e, rng)})
    out = {"what": "B(ii) power by simulation; margin 0.25 actions per episode", "games": G, "reps": REPS,
           "seed": 20261215, "rows": rows}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
