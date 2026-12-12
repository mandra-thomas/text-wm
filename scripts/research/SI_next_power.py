"""Power for the post-ICE intervention-and-transfer milestone (notes/research/SI_next_milestone.md, section 7). CPU.

    python scripts/research/SI_next_power.py [--out notes/research/si_next_power.json]

Inputs are published seed-level numbers only (no score file is read):
  held-out twin dependence of the natural arm at SI2's mixture: SI2 seeds 0-2 (0.168, 0.199, 0.210) and SI2c level L2
  (mean 0.262, 90% interval 0.194 to 0.331 over three seeds, so SD about 0.041);
  supported-twin dependence at SI2c's thin level L0: 0.153, 0.100, 0.259;
  near-miss task gain on the held-out family: SI2 seeds 0-2 (0.050, 0.055, 0.053), information value V about 0.059.
Model: per seed, an arm's dependence = natural x (1 - f) + noise, paired with its control by a correlation rho; the
test is a one-sided paired t at alpha (0.025: Holm's first step over two primary arms, 0.05: second step). For the
preservation part (near-miss gain non-inferior to the control within delta = 0.1 V), the true difference is 0.
Reported: the chance the removal part passes, the preservation part passes, and both (taken as independent).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import stats

DEP_HO_SD = (0.022, 0.041)          # SI2's three seeds; SI2c L2's three seeds
DEP_HO_MEAN = 0.26
DEP_SUP_L0 = np.array([0.153, 0.100, 0.259])
GAIN_SD = float(np.std([0.050, 0.055, 0.053], ddof=1))
V = 0.059


def power_paired(effect, sd, rho, n, alpha):
    sd_d = sd * np.sqrt(2 * (1 - rho))
    if sd_d <= 0:
        return 1.0
    nc = effect / (sd_d / np.sqrt(n))
    crit = stats.t.ppf(1 - alpha, n - 1)
    return float(stats.nct.sf(crit, n - 1, nc))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows = []
    for fam, mean, sds in (("held-out twins, SI2 mixture", DEP_HO_MEAN, DEP_HO_SD),
                           ("supported twins, thin mixture L0", float(DEP_SUP_L0.mean()),
                            (float(DEP_SUP_L0.std(ddof=1)),))):
        for sd in sds:
            for rho in (0.0, 0.5):
                for f in (0.25, 0.5, 0.75):
                    for n in (5, 6, 8, 10):
                        for alpha in (0.025, 0.05):
                            rem = power_paired(f * mean, sd, rho, n, alpha)
                            pres = power_paired(0.1 * V, GAIN_SD, rho, n, alpha)   # non-inferiority at true 0
                            rows.append({"family": fam, "mean_dependence": mean, "sd": sd, "rho": rho,
                                         "share_removed": f, "seeds": n, "alpha": alpha, "p_removal": rem,
                                         "p_preservation": pres, "p_both": rem * pres})
    for r in rows:
        if r["alpha"] == 0.025:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    if a.out:
        json.dump({"gain_sd": GAIN_SD, "V": V, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
