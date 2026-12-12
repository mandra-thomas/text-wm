"""What SI2's competence AUC demands of a model (SIcal design, section 2). CPU, no model; exact oracle only.

    python scripts/research/SIcal_measure_sim.py PROBES_DIR/comp_F1.jsonl [--out notes/research/sical_measure_sim.json]

A stylised model: every unsettled probe's log-odds under the neutral U line is its exact log-odds plus normal noise
of SD s; every settled failure's is a location c plus normal noise of SD s. The AUC is computed with SI2's formula,
averaged over 5 draws. Location and noise are not separately identified from an AUC; the table shows the trade-off.
Also reported: the share of all unsettled-failure pairs that involve u_low, and the AUC of the exact answer.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from wf.research.sical import competence_cal as CC
from wf.research.sical import probes_cal as PC


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("probes")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    recs = PC.load(a.probes)
    pos = np.array([r["pi"]["ne_U"] for r in recs if r["stratum"] in PC.POS])
    nneg = sum(r["stratum"] in PC.NEG for r in recs)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    rng = np.random.default_rng(0)
    rows = []
    for s in (0.3, 0.6, 1.0):
        for c in (-4.0, -4.5, -5.0, -5.5, -6.0):
            v = [CC.auc(lg(pos) + rng.normal(0, s, pos.size), c + rng.normal(0, s, nneg)) for _ in range(5)]
            rows.append({"noise_sd": s, "failure_location": c, "auc": float(np.mean(v))})
            print(rows[-1])
    out = {"exact_auc": CC.auc(pos, np.zeros(nneg)), "rows": rows,
           "logodds_of_0.02": float(lg(np.array(0.02)))}
    print(out["exact_auc"], out["logodds_of_0.02"])
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
