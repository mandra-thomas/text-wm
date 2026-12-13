"""DR3p power and precision simulation (notes/research/DR3p_design.md, section 11). CPU, seconds.

Simulates seed-level values of every primary quantity under stated scenarios and seed-level SDs, applies the frozen
analysis (wf.research.dr3p.analysis: slopes, one-sample t, Holm over four, W8c's readings) and reports how often each
reading occurs. The SDs come from W8c's symbolic DR models (per-seed SDs of the take-first shifts and line costs,
computed from W8c's run records on ICE for this design; see the design note) rescaled to DR3p's 150 episodes per
stratum, and are stated as assumptions.

    python scripts/research/DR3p_power.py [--reps 4000] [--out notes/research/DR3p_power.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from wf.research.dr3p import analysis as A
from wf.research.dr3p import config as K

A.sign_flip_p = lambda x: None      # the permutation p-value is reported, never read; skipped in the simulation
X = K.EXACT_EXCESS
ARMS = K.COUPLING_ARMS

# seed-level SDs (assumptions; design section 11)
SD_DT = {"rm1": 0.10, "rmh": 0.08, "r0": 0.05, "rph": 0.07, "rp1": 0.07}      # line's shift of take-first share, T
SD_DL = {"rm1": 0.04, "rmh": 0.03, "r0": 0.02, "rph": 0.06, "rp1": 0.15}      # the same, L
SD_C = {"rm1": 1.2, "rmh": 0.8, "r0": 0.5, "rph": 0.9, "rp1": 1.2}            # line cost, natural weights, points

SCENARIOS = {
    "as predicted": {"dT": {"rm1": -0.30, "rmh": -0.10, "r0": 0, "rph": 0, "rp1": 0},
                     "dL": {"rm1": 0, "rmh": 0, "r0": 0, "rph": 0.07, "rp1": 0.37},
                     "c": {"rm1": 0.3, "rmh": 0.1, "r0": 0, "rph": 0.6, "rp1": 1.8}},
    "symbolic-like (W8c)": {"dT": {"rm1": -0.03, "rmh": -0.015, "r0": 0, "rph": 0.01, "rp1": 0.025},
                            "dL": {"rm1": 0.023, "rmh": 0.018, "r0": 0, "rph": 0.067, "rp1": 0.405},
                            "c": {"rm1": 0.7, "rmh": 0.1, "r0": 0, "rph": 0.6, "rp1": 1.8}},
    "small": {"dT": {"rm1": -0.08, "rmh": -0.03, "r0": 0, "rph": 0, "rp1": 0},
              "dL": {"rm1": 0, "rmh": 0, "r0": 0, "rph": 0.03, "rp1": 0.10},
              "c": {"rm1": 0.2, "rmh": 0.1, "r0": 0, "rph": 0.2, "rp1": 0.6}},
    "null": {"dT": {a: 0 for a in ARMS}, "dL": {a: 0 for a in ARMS}, "c": {a: 0 for a in ARMS}},
}


def simulate(sc: dict, n: int, reps: int, rng, arms=ARMS, sd_scale: float = 1.0) -> dict:
    counts: dict = {k: {} for k in ("H1", "H2", "H3", "H4")}
    for _ in range(reps):
        M = {}
        for s in range(n):
            for a in arms:
                dT = sc["dT"][a] + sd_scale * SD_DT[a] * rng.standard_normal()
                dL = sc["dL"][a] + sd_scale * SD_DL[a] * rng.standard_normal()
                c = sc["c"][a] + sd_scale * SD_C[a] * rng.standard_normal()
                plan = {"S": 0.5 * (dT + dL), "d": {"T": dT, "L": dL},
                        "line_cost": {"natural": c},
                        "aligned": {"take_first": {"T": 0.5, "L": 0.1}, "regret": {"natural": c}},
                        "neutral": {"take_first": {"T": 0.9, "L": 0.05}, "regret": {"natural": 0.0}}}
                M[(a, s)] = {"voi": plan}
        P = A.primary(M, list(range(n)), X, "voi", min_seeds=min(n, K.MIN_SEEDS_PRIMARY), arms=arms)
        for k in counts:
            r = P[k]["reading"].replace("seeds disagree in sign; ", "")
            counts[k][r] = counts[k].get(r, 0) + 1
    return {k: {r: v / reps for r, v in sorted(d.items())} for k, d in counts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="*", default=[8, 10, 12, 16])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--sd-scale", type=float, default=1.0,
                    help="multiplies every SD (1.15 for 100 episodes per stratum instead of 150; design section 11)")
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(20261213)
    out = {"assumptions": {"sd_dT": SD_DT, "sd_dL": SD_DL, "sd_c": SD_C, "sd_scale": a.sd_scale, "arms": a.arms,
                           "reps": a.reps}, "scenarios": SCENARIOS, "results": {}}
    for name in a.scenarios:
        sc = SCENARIOS[name]
        for n in a.seeds:
            r = simulate(sc, n, a.reps, rng, tuple(a.arms), a.sd_scale)
            out["results"][f"{name}|{n}"] = r
            print(name, n, json.dumps(r), flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
