"""DR3p power and precision simulation (notes/research/DR3p_design.md, section 11; revised after the methodological
review, findings 6 and 9). CPU.

Simulates every seed-level input of the frozen analysis (wf.research.dr3p.analysis.primary and dose_family) for each
arm and seed: the line's take-first shifts d_L and d_T*, the take-first shares and the regret WITHOUT the line (so that
the attributable rule and the regret condition are simulated, not assumed), and the line cost by stratum, natural-
weighted. Each seed-level value is its true effect plus a between-seed (heterogeneity) part plus an episode-sampling
part whose SD shrinks with the episodes per stratum. Both parts come from W8c's symbolic DR runs
(notes/research/DR3p_w8c_sds.json, scripts/research/DR3p_w8c_sds.py): the sampling part from W8c's per-episode SDs,
the heterogeneity part from W8c's between-seed variance minus its sampling variance. Two brackets: 'upper' uses W8c's
heterogeneity; 'lower' uses 0.3 of it (DR3's dose slope had d_z 15.9, which suggests far less seed-to-seed spread on the
pretrained platform). Per-episode SDs of the line cost: with exact policy values the perfect and partial learners show
0.3 to 2.6 points per episode (notes/research/DR3p_episode_sds.json); the main runs use 5 points for every arm and
stratum (about twice the largest learner value, for the trained models' extra errors), and the 'path' runs use W8c's
path-measure values (15 to 37 points), a conservative bracket.

Reports, per scenario, design (seeds, episodes per stratum) and bracket: the probability of each reading of H1 to H4
(and G1 to G4 for five arms), of each prediction being confirmed (with the qualifiers applied), and of each qualifier.

    python scripts/research/DR3p_power.py --out notes/research/DR3p_power.json [--reps 400]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from wf.research.dr3p import analysis as A
from wf.research.dr3p import config as K

A.sign_flip_p = lambda x: None      # reported, never read; skipped in the simulation
ROOT = Path(__file__).resolve().parents[2]
ARMS = K.COUPLING_ARMS
WT = K.NATURAL_T_SHARE["LR1"]        # the frozen natural share of T (100,000 independent candidates)
T_STAR = 4771 / 5518                 # share of T that is decision-bearing, on the same candidates (0.865)
# The simulation draws seed-level shares as continuous values. The analysis's take-first shares are counts out of 50
# (about 43 in T*); a seed-level value that is identical across all seeds (zero spread) reads "not determined" there
# and cannot occur here (review I8).
SDS: dict = {}
EP_R = 5.0


EP_C_EXACT = 5.0     # per-episode SD of the exact-regret line cost (points), main runs
EP_R_EXACT = 5.0     # per-episode SD of the exact regret without the line (points), main runs


def load_sds(cost_source: str = "exact") -> dict:
    d = json.loads((ROOT / "notes/research/DR3p_w8c_sds.json").read_text())["cells"]
    out = {a: {k: {"ep": d[f"{a}|voi"][k]["ep_sd"], "het": d[f"{a}|voi"][k]["sd_between"]}
               for k in ("d_T", "d_L", "c_T", "c_L")} for a in ARMS}
    if cost_source == "exact":
        for a in ARMS:
            for k in ("c_T", "c_L"):
                out[a][k]["ep"] = EP_C_EXACT
    return out


SC_BASE = {
    "as predicted": {"dT": {"rm1": -0.30, "rmh": -0.10}, "dL": {"rph": 0.07, "rp1": 0.37},
                     "cT": {"rm1": 1.0, "rmh": 0.3}, "cL": {"rm1": 0.2, "rmh": 0.1, "rph": 0.6, "rp1": 1.8}},
    "symbolic-like (W8c)": {"dT": {"rm1": -0.03, "rmh": -0.015, "rph": 0.008, "rp1": 0.025},
                            "dL": {"rm1": 0.023, "rmh": 0.018, "rph": 0.067, "rp1": 0.405},
                            "cT": {"rm1": 6.0, "rmh": 3.0, "rph": -0.2, "rp1": 0.4},
                            "cL": {"rm1": 0.39, "rmh": -0.09, "rph": 0.66, "rp1": 1.92}},
    "small": {"dT": {"rm1": -0.10, "rmh": -0.03}, "dL": {"rph": 0.02, "rp1": 0.12},
              "cT": {"rm1": 0.3, "rmh": 0.1}, "cL": {"rm1": 0.07, "rph": 0.2, "rp1": 0.6}},
    "null": {},
}


def scenario(name: str) -> dict:
    s = SC_BASE[name]
    return {q: {a: s.get(q, {}).get(a, 0.0) for a in ARMS} for q in ("dT", "dL", "cT", "cL")}


def rp1_grid(dl: float) -> dict:
    s = scenario("as predicted")
    s["dL"]["rp1"] = dl
    s["cL"]["rp1"] = 1.8 * dl / 0.37
    return s


RHO = 0.7       # correlation, across arms of one seed, of the without-line quantities' episode-sampling part: the
                # arms share every episode, and DR3's neutral-line predictions are nearly equal across arms
                # (calibration in the large -0.020 to +0.004 in every arm). RHO = 0 is reported as a bracket.


def draw(sc, n_per, het, rng, arms, rho=None) -> dict:
    rho = RHO if rho is None else rho
    nT, nTs, nL = n_per, max(1, round(T_STAR * n_per)), n_per
    shared = rng.standard_normal(3)
    M = {}
    for a in arms:
        S = SDS[a]

        def g(q, n):
            return het * S[q]["het"] * rng.standard_normal() + S[q]["ep"] / math.sqrt(n) * rng.standard_normal()
        dT = sc["dT"][a] + g("d_T", nTs)
        dL = sc["dL"][a] + g("d_L", nL)
        cT = sc["cT"][a] + g("c_T", nT)
        cL = sc["cL"][a] + g("c_L", nL)
        c = WT * cT + (1 - WT) * cL
        z = math.sqrt(rho) * shared + math.sqrt(1 - rho) * rng.standard_normal(3)
        tfL = 0.05 + het * 0.03 * rng.standard_normal() + math.sqrt(0.05 * 0.95 / nL) * z[0]
        tfT = 0.90 + het * 0.05 * rng.standard_normal() + math.sqrt(0.09 / nTs) * z[1]
        rN = 3.0 + het * 0.5 * rng.standard_normal() + EP_R / math.sqrt(nL) * z[2]
        M[a] = {"voi": {"d": {"L": dL, "T*": dT, "T": dT}, "S": 0.5 * (dL + dT),
                        "line_cost": {"natural": c, "T": cT, "L": cL},
                        "neutral": {"take_first": {"L": tfL, "T*": tfT}, "regret": {"natural": rN}},
                        "aligned": {"take_first": {"L": tfL + dL, "T*": tfT + dT}, "regret": {"natural": rN + c}}}}
    return M


def simulate(sc, n_seeds, n_per, het, reps, rng, arms, rho=None) -> dict:
    tally: dict = {}

    def add(k, v):
        tally.setdefault(k, {})
        tally[k][v] = tally[k].get(v, 0) + 1
    mins = min(n_seeds, K.MIN_SEEDS_PRIMARY)
    for _ in range(reps):
        M = {}
        for s in range(n_seeds):
            for a, m in draw(sc, n_per, het, rng, arms, rho).items():
                M[(a, s)] = m
        P = A.primary(M, list(range(n_seeds)), "voi", min_seeds=mins)
        for k in A.PRIMARY:
            add(k, A.core(P[k]["reading"]))
            add(f"{k} attribution", P[k]["attribution"])
            for q in P[k]["qualifiers"]:
                add(f"{k} qualifier", q.split(":")[0])
        for k, v in A.score_predictions({"primary": P}).items():
            add(k, v)
        if all(x in arms for x in ("rmh", "rph")):
            G = A.dose_family(M, list(range(n_seeds)), K.EXACT_EXCESS, "voi", min_seeds=mins)
            for k in A.DOSE:
                add(k, A.core(G[k]["reading"]))
            for k, v in G["shape"].items():
                add(f"shape {k}", v["shape"])
    return {k: {v: c / reps for v, c in sorted(d.items())} for k, d in sorted(tally.items())}


def main():
    global SDS, EP_R
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--out")
    a = ap.parse_args()
    SDS = load_sds("exact")
    rng = np.random.default_rng(20261213)
    designs = [(10, 50), (12, 50), (16, 50), (20, 50), (10, 100)]
    out = {"assumptions": {"sds": SDS, "natural_T_share": WT, "T_star_share": T_STAR,
                           "brackets": {"upper": 1.0, "lower": 0.3}, "reps": a.reps, "rho_without_line": RHO,
                           "per_episode_cost_sd": {"main (exact policy values)": EP_C_EXACT,
                                                   "path bracket": "W8c's path-measure values"},
                           "neutral_line": f"take-first L 0.05 (between-seed 0.03), T* 0.90 (0.05); regret 3 points "
                                           f"(between-seed 0.5, per-episode {EP_R_EXACT})"},
           "scenarios": {k: scenario(k) for k in SC_BASE}, "results": {}}
    for name in SC_BASE:
        for n_seeds, n_per in designs:
            for br, hs in (("upper", 1.0), ("lower", 0.3)):
                r = simulate(scenario(name), n_seeds, n_per, hs, a.reps, rng, ARMS)
                out["results"][f"{name}|{n_seeds}x{n_per}|{br}"] = r
                print(name, n_seeds, n_per, br, json.dumps({k: v for k, v in r.items()
                                                            if k[0] in "PHG" and "qualifier" not in k}), flush=True)
    path_sds = load_sds("path")
    for n_seeds, n_per in designs:
        keep, SDS, EP_R = SDS, path_sds, 10.0
        r = simulate(scenario("as predicted"), n_seeds, n_per, 1.0, a.reps, rng, ARMS)
        SDS, EP_R = keep, EP_R_EXACT
        out["results"][f"as predicted|{n_seeds}x{n_per}|upper, path SDs"] = r
        print("path", n_seeds, n_per, json.dumps({k: v for k, v in r.items() if k[0] in "PH"}), flush=True)
        r = simulate(scenario("as predicted"), n_seeds, n_per, 1.0, a.reps, rng, ARMS, rho=0.0)
        out["results"][f"as predicted|{n_seeds}x{n_per}|upper, rho 0"] = r
        print("rho0", n_seeds, n_per, json.dumps({k: v for k, v in r.items() if k[0] in "PH"}), flush=True)
    for dl in (0.0, 0.1, 0.2, 0.37, 0.5):
        for n_seeds, n_per in designs:
            r = simulate(rp1_grid(dl), n_seeds, n_per, 1.0, a.reps, rng, ("rm1", "r0", "rp1"))
            out["results"][f"rp1 d_L grid {dl}|{n_seeds}x{n_per}|upper"] = r
            print("grid", dl, n_seeds, n_per, json.dumps({k: r[k] for k in ("H1", "H3", "P3")}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
