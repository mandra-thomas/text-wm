"""Operating characteristics of SIcal's reliability rule (SIcal design, section 5.2). CPU, a few seconds.

    python scripts/research/SIcal_oc.py [--out notes/research/sical_oc.json]

Model: a fresh seed's AUC on the primary file F1 is 1 - exp(z), z ~ normal(mu, sd) over seeds; the twelve published
natural-arm AUCs give sd = 0.40 on this scale. Its AUC on the second file F2 differs by a file term, normal with SD
FILE_SD (0.01, about twice the Hanley-McNeil sampling SE of one AUC from 1,200 and 600 probes, a deliberately
generous choice). A seed fails SI2's rule when its AUC is below 0.90 (the KL part has never been close: 4% to 9% of
the baseline against a limit of 50%). For each scenario: q, the chance a single fresh seed passes 0.90; the chance a
three-seed gate passes (q^3); and the chance the rule certifies, with six seeds.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import stats

from wf.research.sical import analysis_cal as AC

HIST = np.array(AC.HISTORICAL)
FILE_SD = 0.01


def p_certify(mu: float, sd: float, n: int = 6, sims: int = 20000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(sims):
        f1 = 1 - np.exp(rng.normal(mu, sd, n))
        f2 = np.minimum(f1 + rng.normal(0, FILE_SD, n), 1.0)
        if (f1 >= 0.90).all():
            m, b, _ = AC.criteria(list(f1), list(f2))
            ok += m and b
    return ok / sims


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    z = np.log(1 - HIST)
    sd0 = float(z.std(ddof=1))
    rows = []
    for med in (0.92, 0.94, 0.95, 0.96, 0.97, 0.98):
        for k in (1.0, 0.6):
            mu, sd = float(np.log(1 - med)), sd0 * k
            q = float(stats.norm.cdf((np.log(0.10) - mu) / sd))
            rows.append({"median_auc": med, "sd_factor": k, "q_single_seed_passes": q, "three_seed_gate": q ** 3,
                         "p_certify_6": p_certify(mu, sd)})
    out = {"historical": {"mean_auc": float(HIST.mean()), "sd_auc": float(HIST.std(ddof=1)), "mean_log_1_minus_auc":
                          float(z.mean()), "sd_log_1_minus_auc": sd0, "passes_090": int((HIST >= 0.90).sum())},
           "file_sd": FILE_SD, "rows": rows}
    for r in rows:
        print(f"median {r['median_auc']:.2f} sd x{r['sd_factor']}: q={r['q_single_seed_passes']:.3f} "
              f"3-seed gate={r['three_seed_gate']:.3f} certify={r['p_certify_6']:.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
