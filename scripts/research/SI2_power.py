"""SI2 sensitivity analysis (SI2 design, section 8.5) from the SI pilot's seed-level variances. CPU.

    python scripts/research/SI2_power.py PILOT_ARCHIVE_DIR OUT.json

Reads the pilot's archived scores (21 stage-2 runs and 3 natural runs; OLMo-2-1B, the same backbone and recipe as SI2),
computes for every pilot arm and seed the SI2 primary quantities on the pilot's lock-family twins (removal of
dependence against N, and the selectivity advantage A against N's uniform shrink), and pools the within-arm spread
over arms (an arm's mean is its own; 7 arms x 3 seeds, 14 degrees of freedom). Reports, for n seeds, the smallest
true effect detected with 80% probability by a one-sided paired t-test at the Holm steps 0.05/4 ... 0.05, at the pilot's
spread and at half of it (SI2's shared natural stream should pair arms more tightly; that is an assumption until SI2
data exist). Pilot values are used for spread only, never for choosing arms, sets or thresholds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import analysis as SA
from wf.research.si import metrics as M
from wf.research.si2 import analysis2 as AN

ARMS = ("SEL", "DUP", "NSEL@0.0625", "NSEL@0.25", "NSEL@1", "SELX", "DUPX")


def pilot_table(archive: Path) -> dict:
    probes = [json.loads(l) for l in open(archive / "probes/probes_pilot.jsonl")]
    main = [r for r in probes if r["set"] == "main"]
    mk, PI = SA.masks(main), SA.oracle(main)
    P = {}
    for arm in ("N",) + ARMS:
        for s in (0, 1, 2):
            P[(arm, s)] = SA.matrix(main, SA.load_scores(archive / "runs" / arm / f"seed{s}")["p"])
    out = {"removal": [], "A": []}
    for arm in ARMS:
        rr, aa = [], []
        for s in (0, 1, 2):
            sa = AN.shrink_advantage(P[("N", s)], P[(arm, s)], PI, {"tw": mk["twins"], "U_rel": mk["U_rel"]}, "tw")
            idn = M.inappropriate_dependence(P[("N", s)], mk["twins"])["tv"]
            idx = M.inappropriate_dependence(P[(arm, s)], mk["twins"])["tv"]
            rr.append(idn - idx)
            aa.append(sa["A"])
        out["removal"].append(rr)
        out["A"].append(aa)
    return out


def pooled_sd(table: list) -> tuple[float, int]:
    t = np.array(table)
    df = (t.shape[1] - 1) * t.shape[0]
    return float(np.sqrt(((t - t.mean(1, keepdims=True)) ** 2).sum() / df)), df


def mde(sd: float, n: int, alpha: float, power: float = 0.8) -> float:
    """Smallest true mean detected with the given power by a one-sided one-sample t-test (exact, noncentral t)."""
    tc = stats.t.ppf(1 - alpha, n - 1)
    lo, hi = 0.0, 20 * sd
    for _ in range(80):
        mid = (lo + hi) / 2
        if 1 - stats.nct.cdf(tc, n - 1, mid / (sd / np.sqrt(n))) < power:
            lo = mid
        else:
            hi = mid
    return hi


def power(effect: float, sd: float, n: int, alpha: float) -> float:
    tc = stats.t.ppf(1 - alpha, n - 1)
    return float(1 - stats.nct.cdf(tc, n - 1, effect / (sd / np.sqrt(n))))


def main(argv=None):
    a = argv or sys.argv[1:]
    t = pilot_table(Path(a[0]))
    sr, df = pooled_sd(t["removal"])
    sa, _ = pooled_sd(t["A"])
    V, delta = 0.0235, 0.00235
    res = {"pilot_per_arm_seed": t, "pooled_sd_removal": sr, "pooled_sd_A": sa, "df": df, "n_seeds": 8,
           "mde": {}, "power": {}}
    for label, f in (("pilot spread", 1.0), ("half the pilot spread", 0.5)):
        for al in (0.05 / 4, 0.05 / 3, 0.05 / 2, 0.05):
            res["mde"][f"{label} alpha={al:.4f}"] = {"removal": mde(sr * f, 8, al), "A": mde(sa * f, 8, al),
                                                    "A_in_margins": mde(sa * f, 8, al) / delta}
        for eff in (0.04, 0.08, 0.12):
            res["power"][f"{label} removal={eff}"] = [power(eff, sr * f, 8, al) for al in (0.05 / 4, 0.05)]
        for eff in (1, 2, 3):
            res["power"][f"{label} A={eff} margins"] = [power(eff * delta, sa * f, 8, al) for al in (0.05 / 4, 0.05)]
    json.dump(res, open(a[1], "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("pooled_sd_removal", "pooled_sd_A", "mde", "power")}, indent=1))


if __name__ == "__main__":
    main()
