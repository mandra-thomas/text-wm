"""Power for the post-ICE intervention-and-transfer milestone (notes/research/SI_next_milestone.md, section 7). CPU.

    python scripts/research/SI_next_power.py [--out notes/research/si_next_power.json]

Published seed-level numbers only (no score file is read):
  held-out twin dependence of the natural arm at SI2's mixture: SI2 seeds 0-2 (0.168, 0.199, 0.210: mean 0.19, SD 0.022)
  and SI2c level L2 (mean 0.262, SD about 0.041 from its 90% interval over three seeds); each pair is used as is;
  supported-twin dependence at SI2c's thin level L0 (0.153, 0.100, 0.259) for Part F;
  near-miss task gain on the held-out family: SI2 seeds 0-2 (0.050, 0.055, 0.053), information value V about 0.059.
Simulation (Monte Carlo, 20,000 studies). Per seed k and arm a, dependence = (mu + sd (sqrt(rho) z_k + sqrt(1-rho)
e_ak)) (1 - f_a), with f the share an arm removes; near-miss gain likewise with the gain SD and a true difference of 0.
The primary test for an intervention X (confirmatory, one of two, Holm) is the intersection of two one-sided paired t
tests against the natural arm N: removal (ID_N - ID_X > 0) and preservation (G_X - G_N > -0.1 V). The specificity
contrast against X's control C (ID_C - ID_X > 0) is reported separately, under three assumptions about the control:
it removes nothing, half of what X removes, or as much as X.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import stats

FAMILIES = {"held-out, SI2 seeds (mean 0.19, SD 0.022)": (0.19, 0.022),
            "held-out, SI2c L2 seeds (mean 0.26, SD 0.041)": (0.262, 0.041),
            "supported, thin L0 (mean 0.171, SD 0.081)": (0.171, float(np.std([0.153, 0.100, 0.259], ddof=1)))}
GAIN_MU, GAIN_SD, V = 0.053, float(np.std([0.050, 0.055, 0.053], ddof=1)), 0.059
SIMS = 20000


def p_one_sided(d, alt="greater"):
    n = d.shape[-1]
    t = d.mean(-1) / (d.std(-1, ddof=1) / np.sqrt(n))
    return stats.t.sf(t, n - 1)


def simulate(mu, sd, rho, n, fx, fc, alpha, rng):
    z = rng.standard_normal((SIMS, 1, n))
    e = rng.standard_normal((SIMS, 3, n))
    dep = (mu + sd * (np.sqrt(rho) * z + np.sqrt(1 - rho) * e)) * (1 - np.array([0.0, fx, fc]))[None, :, None]
    zg = rng.standard_normal((SIMS, 1, n))
    eg = rng.standard_normal((SIMS, 3, n))
    gain = GAIN_MU + GAIN_SD * (np.sqrt(rho) * zg + np.sqrt(1 - rho) * eg)
    N, X, C = dep[:, 0], dep[:, 1], dep[:, 2]
    rem = p_one_sided(N - X) <= alpha
    pres = p_one_sided(gain[:, 1] - gain[:, 0] + 0.1 * V) <= alpha
    spec = p_one_sided(C - X) <= alpha
    return {"p_primary": float((rem & pres).mean()), "p_removal_vs_natural": float(rem.mean()),
            "p_preservation": float(pres.mean()), "p_specificity_vs_control": float(spec.mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    rows = []
    for fam, (mu, sd) in FAMILIES.items():
        for rho in (0.0, 0.5):
            for fx in (0.25, 0.5):
                for fc_share in (0.0, 0.5, 1.0):
                    for n in (6, 8, 10):
                        r = simulate(mu, sd, rho, n, fx, fx * fc_share, 0.025, rng)
                        rows.append({"family": fam, "rho": rho, "share_removed_by_X": fx,
                                     "control_removes_share_of_X": fc_share, "seeds": n, "alpha": 0.025, **r})
                        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    if a.out:
        json.dump({"gain_sd": GAIN_SD, "V": V, "sims": SIMS, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
