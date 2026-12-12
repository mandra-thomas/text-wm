"""Operating characteristics of SIcal's reliability rule (SIcal design, section 5.2). CPU, about a minute.

    python scripts/research/SIcal_oc.py [--out notes/research/sical_oc.json]

Seed model. A fresh seed's AUC on the primary file F1 is 1 - exp(z). Two families:
  normal   z ~ normal(log(1 - median), sd), sd = factor x 0.40 (the twelve published values' log-scale SD) or
           factor x 0.30 (the six of SI2's own recipe);
  mixture  a share of "bad" seeds with AUC near 0.87 (normal on the log scale, sd 0.15) among good seeds of a given
           median and sd 0.25 (methods review point 1: a minority failure mode such as SI2c's seed 31).
The second fresh file F2 and SI2's file S differ from F1 by independent file terms with SD FILE_SD (0.01 and, as a
sensitivity, 0.02; the probe-sampling SE of one AUC from 1,200 and 600 probes is about 0.006). A seed fails SI2's rule
when its AUC on F1 is below 0.90 (the KL part has never been close). Reported per scenario: q, the chance a single fresh
seed passes 0.90; q^3, the chance a three-seed gate passes; and the chance the rule certifies with six seeds. The
rule's target is q >= 0.95 (analysis_cal.TARGET_Q).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from wf.research.sical import analysis_cal as AC

HIST = np.array(AC.HISTORICAL)
SAME = np.array(AC.HISTORICAL_SAME_RECIPE)
SIMS = 20000


def draw_normal(rng, med, sd, n):
    return 1 - np.exp(rng.normal(np.log(1 - med), sd, n))


def draw_mix(rng, med, bad_share, n):
    good = 1 - np.exp(rng.normal(np.log(1 - med), 0.25, n))
    bad = 1 - np.exp(rng.normal(np.log(1 - 0.87), 0.15, n))
    return np.where(rng.random(n) < bad_share, bad, good)


def evaluate(draw, file_sd, n=6, sims=SIMS, seed=0):
    rng = np.random.default_rng(seed)
    big = draw(rng, 400000)
    q = float((big >= 0.90).mean())
    ok = 0
    for _ in range(sims):
        f1 = draw(rng, n)
        if (f1 < 0.90).any():
            continue
        f2 = np.minimum(f1 + rng.normal(0, file_sd, n), 1.0)
        fs = np.minimum(f1 + rng.normal(0, file_sd, n), 1.0)
        m, b, _ = AC.criteria(list(f1), list(f2), list(fs))
        ok += m and b
    return {"q": q, "three_seed_gate": q ** 3, "p_certify": ok / sims}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    sd_all, sd_same = float(np.log(1 - HIST).std(ddof=1)), float(np.log(1 - SAME).std(ddof=1))
    rows = []
    for fsd in (0.01, 0.02):
        for base, bname in ((sd_all, "published 0.40"), (sd_same, "same-recipe 0.30")):
            for k in (0.6, 1.0, 1.5):
                for med in (0.92, 0.94, 0.95, 0.96, 0.97, 0.98):
                    r = evaluate(lambda rng, n, med=med, sd=base * k: draw_normal(rng, med, sd, n), fsd)
                    rows.append({"family": "normal", "sd_base": bname, "sd_factor": k, "median_auc": med,
                                 "file_sd": fsd, **r})
        for med in (0.955, 0.97):
            for bad in (0.05, 0.10, 0.15, 0.20):
                r = evaluate(lambda rng, n, med=med, bad=bad: draw_mix(rng, med, bad, n), fsd)
                rows.append({"family": "mixture", "good_median": med, "bad_share": bad, "file_sd": fsd, **r})
    below = [r for r in rows if r["q"] < AC.TARGET_Q]
    above = [r for r in rows if r["q"] >= 0.99]
    summ = {"max_p_certify_below_target": max(r["p_certify"] for r in below),
            "argmax_below_target": max(below, key=lambda r: r["p_certify"]),
            "min_p_certify_q_at_least_0.99": min(r["p_certify"] for r in above),
            "argmin_q_at_least_0.99": min(above, key=lambda r: r["p_certify"])}
    out = {"historical": {"mean_auc": float(HIST.mean()), "sd_log_1_minus_auc_all12": sd_all,
                          "sd_log_1_minus_auc_same_recipe6": sd_same, "passes_090": int((HIST >= 0.90).sum())},
           "target_q": AC.TARGET_Q, "sd_floor": AC.SD_FLOOR, "summary": summ, "rows": rows}
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("SUMMARY", json.dumps(summ, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
