"""Predictions for DR3's model excess by history length, computed from EXACT quantities only (no model output).

Written and committed before this session opened DR3's per-length model metrics (`secondary/<arm>|E_len<L>` in
`notes/research/DR3_analysis/DR3_metrics.json` on origin/research/DR3). See
`notes/research/theory_ae_preregistration_2026-12-14.md` for what was and was not known when these were written.

Run: python -m wf.research.theory_ae.prereg   (prints JSON; instantaneous)
"""
from __future__ import annotations

import json

import numpy as np

# Exact excess of a perfect learner of each arm's data, by history length L = 0..5, nats. Copied from the EXACT section
# `exact_excess_by_length` of DR3_metrics.json (origin/research/DR3, commit 35904ff); this section contains no model
# output.
X_LEN = {
    "rm1": [-2.080363002567594, -2.047665469513848, -1.9973761234259515, -1.9610588107331854, -1.8903034508595142,
            -1.8193915943343233],
    "rp1": [2.0841861338477727, 1.8963647619892687, 1.7160447479457113, 1.543397672871817, 1.3985236159652632,
            1.2202089358446242],
    "rmh": [-1.0403907755668544, -1.016144421081938, -0.9858996829801165, -0.9624385152068922, -0.9286712587193181,
            -0.8939541214767052],
    "rph": [1.0413387366342448, 0.9800196333006486, 0.922767495970184, 0.8718350574950555, 0.8287054508218439,
            0.7769383080049962],
}
# Learner parameters fixed from DR3's POOLED primary results (read before this file; post hoc in that sense):
UNIFORM_FRACTION = 0.896          # DR3's T1 slope = 1 - lambda of the uniform-shrinkage learner P-shrink
SIDE_FRACTION = {"rp1": 0.83, "rm1": 0.96}   # DR3's pooled per-side fractions learned in nats (theory note 4.3)


def predictions() -> dict:
    L = np.arange(6)
    xp, xm = np.array(X_LEN["rp1"]), np.array(X_LEN["rm1"])
    a_exact = xp + xm
    a_uniform = UNIFORM_FRACTION * a_exact
    a_side = SIDE_FRACTION["rp1"] * xp + SIDE_FRACTION["rm1"] * xm

    def slope(y):
        return float(np.polyfit(L, y, 1)[0])

    return {
        "quantity": "A_L = E_L(rp1) + E_L(rm1) - 2 E_L(r0), the side asymmetry of the model excess at history length L "
                    "(nats), per seed, then mean and 95% t interval over DR3's 23 complete seeds",
        "exact_A_L": a_exact.round(4).tolist(),
        "H_uniform (P-shrink, constant fraction 0.896 on both sides at every length)": {
            "A_L": a_uniform.round(4).tolist(), "slope_A_on_L": round(slope(a_uniform), 4),
            "F_L(rp1)": [UNIFORM_FRACTION] * 6, "F_L(rm1)": [UNIFORM_FRACTION] * 6},
        "H_side (constant side-specific fractions 0.83 informed, 0.96 anti-informed at every length)": {
            "A_L": a_side.round(4).tolist(), "slope_A_on_L": round(slope(a_side), 4),
            "F_L(rp1)": [0.83] * 6, "F_L(rm1)": [0.96] * 6},
        "H_length (the asymmetry is a history-length effect: symmetric learning where the exact excess equals beta)": {
            "A_0": "within +-0.10 of 0 (exact A_0 = 0.004)",
            "slope_A_on_L": f"more negative than H_uniform's {slope(a_uniform):.4f} per step"},
        "decision_rule": [
            "R1: if the 95% interval of A_0 contains 0 and excludes H_side's A_0, H_side is rejected at length 0 and the "
            "length account is supported at length 0.",
            "R2: if the 95% interval of A_0 contains H_side's A_0 and excludes 0, the length account fails at length 0.",
            "R3: otherwise not determined at length 0.",
            "R4: the per-seed least-squares slope of A_L on L (L = 0..5): 'steeper than uniform' if its 95% interval lies "
            "below H_uniform's slope; 'consistent with uniform' if the interval contains it.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(predictions(), indent=1))
