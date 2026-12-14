"""Compare the pre-registered length predictions (prereg.py, committed first) with DR3's per-length model excess.

Run: python -m wf.research.theory_ae.length_compare PATH/TO/DR3_metrics.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .prereg import predictions

T975_22 = 2.0739      # two-sided 95% t quantile, 22 degrees of freedom (23 seeds)


def ci(v):
    v = np.asarray(v, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    return {"mean": round(m, 4), "ci95": [round(m - T975_22 * se, 4), round(m + T975_22 * se, 4)], "n": len(v)}


def compare(metrics: dict) -> dict:
    sec = metrics["secondary"]
    E = {a: np.array([sec[f"{a}|E_len{L}"]["values"] for L in range(6)], float) for a in ("rm1", "r0", "rp1", "rmh", "rph")}
    A = E["rp1"] + E["rm1"] - 2 * E["r0"]                       # (6, seeds)
    L = np.arange(6)
    slopes = np.polyfit(L, A, 1)[0]                               # per-seed slope
    pred = predictions()
    side0 = pred["H_side (constant side-specific fractions 0.83 informed, 0.96 anti-informed at every length)"]["A_L"][0]
    uni_slope = pred["H_uniform (P-shrink, constant fraction 0.896 on both sides at every length)"]["slope_A_on_L"]
    a0 = ci(A[0])
    lo, hi = a0["ci95"]
    if lo <= 0 <= hi and not (lo <= side0 <= hi):
        r = "R1: H-side rejected at length 0; length account supported at length 0"
    elif lo <= side0 <= hi and not (lo <= 0 <= hi):
        r = "R2: length account fails at length 0"
    else:
        r = "R3: not determined at length 0"
    s = ci(slopes)
    r4 = ("steeper than uniform" if s["ci95"][1] < uni_slope else
          "consistent with uniform" if s["ci95"][0] <= uni_slope <= s["ci95"][1] else "shallower than uniform")
    from .prereg import X_LEN
    frac = {a: [round(float(E[a][l].mean() - E["r0"][l].mean()) / X_LEN[a][l], 4) for l in range(6)]
            for a in ("rm1", "rp1", "rmh", "rph")}
    return {"A_L": [ci(A[l]) for l in range(6)], "reading_R1_R3": r, "slope_A_on_L": s, "reading_R4": r4,
            "E_L_mean": {a: [round(float(E[a][l].mean()), 4) for l in range(6)] for a in E},
            "fraction_learned_by_length (offset-corrected mean / exact)": frac}


if __name__ == "__main__":
    print(json.dumps(compare(json.load(open(sys.argv[1]))), indent=1))
