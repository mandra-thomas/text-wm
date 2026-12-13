"""Planted learners for ESp (notes/research/ESp_design.md, section 12): synthetic per-seed cell means for the six DR3
arms, routed through the real analysis (study.dr3_core), so the tests check the code that will read the data.

Noise model (the confirming check's, calibrated on DR3 by the first review): for each arm and seed,
  G_cell = truth(cell, N_cell) + u_seed + slope_seed * (N_cell - N_L0) + e_cell,  e_cell ~ Normal(0, si / sqrt(n_cell))
  N_cell = exact level (open cells, scaled by b_R) + v_seed + Normal(0, 0.15), or twin level - registration + Normal(0, 0.25)
'calibrated': rm1 tau 0.17, si 1.43, no slope (seed SD of A about 0.29, of D about 0.26);
'pessimistic': si x 1.5 and a seed-specific slope SD 0.12 per nat (SD of A about 0.5, of D about 0.4).
The other coupled arms use rm1's noise; r0 tau 0.035, si 0.41; r0_LR9 tau 0.05, si 0.98 (seed SD of A about 0.2).
"""
from __future__ import annotations

import numpy as np

from wf.research.esp import config as C
from wf.research.esp import probes as PB
from wf.research.esp import study as S

OPEN_N = {"L0": -2.40, "L1": -3.60, "L2": -4.81, "L3": -6.01, "L4": -7.21, "EL0": -2.33, "FJ1": -3.53, "FJ2": -4.73,
          "SO1": -3.54, "SO2": -4.74}
N_DISTINCT = {c: 48 for c in PB.CELLS}
N_DISTINCT.update({"L4": 12, "L3": 46})
EXACT = {   # exact goal effects of the open cells (section 6)
    "rm1": {"L0": -1.921, "L1": -1.927, "L2": -1.927, "L3": -1.928, "L4": -1.931, "EL0": -1.914, "FJ1": -1.944,
            "FJ2": -1.945, "SO1": -1.915, "SO2": -1.916},
    "rmh": {"L0": -0.924, "L1": -0.927, "L2": -0.927, "L3": -0.927, "L4": -0.929, "EL0": -0.918, "FJ1": -0.940,
            "FJ2": -0.941, "SO1": -0.919, "SO2": -0.919},
    "r0": {c: 0.0 for c in OPEN_N},
    "rph": {"L0": 0.724, "L1": 0.715, "L2": 0.707, "L3": 0.702, "L4": 0.698, "EL0": 0.715, "FJ1": 0.768, "FJ2": 0.763,
            "SO1": 0.706, "SO2": 0.701},
    "rp1": {"L0": 0.867, "L1": 0.750, "L2": 0.690, "L3": 0.642, "L4": 0.589, "EL0": 0.852, "FJ1": 1.053, "FJ2": 1.005,
            "SO1": 0.775, "SO2": 0.737},
    "r0_LR9": {"L0": 0.663, "L1": 0.663, "L2": 0.663, "L3": 0.663, "L4": 0.663, "EL0": 0.729, "FJ1": 0.740,
               "FJ2": 0.740, "SO1": 0.729, "SO2": 0.729},
}
SETTLED_REG = {"ELSE": 2.1, "LOCK": 1.6, "RETRY": 9.0}      # registration against the twin, nats (lock above one rung)
NOISE = {"calibrated": {"tau": 0.17, "si": 1.43, "slope": 0.0},
         "pessimistic": {"tau": 0.17, "si": 1.43 * 1.5, "slope": 0.12},
         "low": {"tau": 0.01, "si": 0.05, "slope": 0.0}}          # for the precedence learner only


def flat(arm):
    """Counteraction: every cell at the open twin's exact value (settled cells at the ladder's L0 value)."""
    ex = EXACT[arm]
    return lambda c, N: np.full_like(N, ex.get(c, ex["L0"]))


def simulate_arm(arm, truth, rng, nsim, noise="calibrated", reg=None, nreg=None, bR=1.0, n_seeds=23):
    reg = {**SETTLED_REG, **(reg or {})}
    if arm == "r0":
        tau, si, sl = 0.035, 0.41, 0.0
    elif arm == "r0_LR9":
        tau, si, sl = 0.05, 0.98, 0.0
    else:
        nz = NOISE[noise]
        tau, si, sl = nz["tau"], nz["si"], nz["slope"]
    shape = (nsim, n_seeds)
    v, u, slope = rng.normal(0, 0.3, shape), rng.normal(0, tau, shape), rng.normal(0, sl, shape) if sl else 0.0
    N = {c: OPEN_N["L0"] + (OPEN_N[c] - OPEN_N["L0"]) * bR + v + rng.normal(0, 0.15, shape) for c in OPEN_N}
    for c, (base, r) in (nreg or {}).items():           # level overrides for open cells: N = N_base - r
        N[c] = N[base] - r + rng.normal(0, 0.25, shape)
    for c, r in reg.items():
        N[c] = N[S.A.TWIN[c]] - r + rng.normal(0, 0.25, shape)
    G = {c: truth(c, N[c]) + u + slope * (N[c] - OPEN_N["L0"]) + rng.normal(0, si / np.sqrt(N_DISTINCT[c]), shape)
         for c in N}
    return G, N


def run(spec: dict, nsim=200, noise="calibrated", seed=11) -> list:
    """spec: {arm: truth function or None (flat)}, plus optional keys 'reg', 'nreg', 'bR', 'floor' (cell -> share
    of seeds floor-bound in rm1), 'r0', 'legit' (truth functions). Returns a list of dr3_core outputs (one per sim)."""
    rng = np.random.default_rng(seed)
    sims = {}
    for arm in C.DR3_ARMS:
        truth = spec.get(arm) or flat(arm)
        kw = {}
        if arm == "rm1":
            kw = {"reg": spec.get("reg"), "nreg": spec.get("nreg"), "bR": spec.get("bR", 1.0)}
        if arm == "r0":
            kw = {"reg": spec.get("reg0", {"ELSE": 1.3, "LOCK": 0.9})}
        nz = spec.get("noise", noise)
        sims[arm] = simulate_arm(arm, truth, rng, nsim, nz if arm not in ("r0", "r0_LR9") else "calibrated", **kw)
    ests = {arm: S.A.estimands(G, N, {**EXACT[arm], "LOCK": 0.0, "ELSE": 0.0, "RETRY": 0.0}, C.SIGN[arm])
            for arm, (G, N) in sims.items()}                 # vectorized over simulations
    outs = []
    for i in range(nsim):
        arms_in = {}
        for arm, (G, N) in sims.items():
            fl = {d: np.zeros(G["L0"].shape[1]) for d in ("ELSE", "LOCK")}
            if arm == "rm1" and spec.get("floor"):
                for d, share in spec["floor"].items():
                    fl[d] = (np.arange(G["L0"].shape[1]) < share * G["L0"].shape[1]).astype(float)
            arms_in[arm] = {"G": {c: G[c][i] for c in G}, "N": {c: N[c][i] for c in N},
                            "Gs": {**EXACT[arm], "LOCK": 0.0, "ELSE": 0.0, "RETRY": 0.0}, "layout": None,
                            "floor": fl, "n_seeds": G["L0"].shape[1],
                            "est": {k: v[i] for k, v in ests[arm].items()}}
        outs.append(S.dr3_core(arms_in, True, descriptive=False))
    return outs


def label_of(o: dict, target: str) -> str:
    """The reading a planted learner is judged on: a Block I row (with '+I.3' when the weak-registration qualifier is on
    a null row), the Block II row ('II'), the split qualifier ('split:<cell>'), or the primary T3 label ('T3label')."""
    if target == "II":
        return o["block_II"]["row"]
    if target == "T3label":
        return o["primary"]["T3"]["label"]
    if target.startswith("split:"):
        return "split" if o["block_I"][target[6:]]["split"] else "not split"
    b = o["block_I"][target]
    return b["row"] + ("+I.3" if "I.3" in b["qualifiers"] else "")


def row_shares(outs, cell="rm1|ELSE") -> dict:
    rows = [label_of(o, cell) for o in outs]
    vals, cnt = np.unique(rows, return_counts=True)
    return {v: c / len(rows) for v, c in zip(vals, cnt)}


# ------------------------------------------------------------------------------------------------ the planted list

def _drop_at(cell_amounts, arm="rm1"):
    ex = EXACT[arm]

    def f(c, N):
        base = ex.get(c, ex["L0"])
        if c in cell_amounts:
            base = base - np.sign(base) * cell_amounts[c]
        return np.full_like(N, base)
    return f


def _expo(rate, arm="rm1"):
    ex = EXACT[arm]

    def f(c, N):
        return ex.get(c, ex["L0"]) * np.exp(-rate * np.maximum(OPEN_N["L0"] - N, 0))
    return f


def _dilute(cells, factor, arm="rm1"):
    ex = EXACT[arm]
    return lambda c, N: np.full_like(N, ex.get(c, ex["L0"]) * (factor if c in cells else 1.0))


def _strong_shrink(drop, arm="rm1"):
    ex = EXACT[arm]

    def f(c, N):
        v = ex.get(c, ex["L0"])
        if c == "ELSE":
            v = v - np.sign(v) * drop
        if c in ("L3", "L4"):
            v = v * 0.5
        return np.full_like(N, v)
    return f


def _support(arm="rm1"):
    """Data-limited learning: goal term proportional to the cell-form support (section 7: about 2,000, 219, 11, 0.2 and
    0.1 takes per training set from L0 to L4), relative to L0 and so capped at the L0 value; the settled cells follow the
    level-matched support (on the trend)."""
    ex = EXACT[arm]
    frac = {"L0": 1.0, "L1": 219 / 2000, "L2": 11 / 2000, "L3": 0.2 / 2000, "L4": 0.1 / 2000}

    def f(c, N):
        lv = np.interp(-N, [-x for x in (OPEN_N[k] for k in ("L0", "L1", "L2", "L3", "L4"))],
                       [frac[k] for k in ("L0", "L1", "L2", "L3", "L4")])
        return ex.get(c, ex["L0"]) * lv
    return f


def _plus(f, cell, add):
    return lambda c, N: f(c, N) + (add if c == cell else 0.0)


def _att_plus_drop(rate, drop, arm="rm1"):
    g = _expo(rate, arm)
    return lambda c, N: g(c, N) - np.sign(EXACT[arm]["L0"]) * (drop if c == "ELSE" else 0.0)


PLANTED = {
    # name: (spec, cell, expected rows, forbidden rows)
    "additive": ({}, "rm1|ELSE", {"I.10", "I.11b", "I.14"}, {"I.6", "I.6b", "I.7", "I.8", "I.9"}),
    "drop 1.0 at the sighting cell": ({"rm1": _drop_at({"ELSE": 1.0})}, "rm1|ELSE", {"I.7", "I.9"},
                                      {"I.10", "I.11", "I.11b"}),
    "drop 0.4 at the sighting cell": ({"rm1": _drop_at({"ELSE": 0.4})}, "rm1|ELSE", {"I.7", "I.9"},
                                      {"I.10", "I.11", "I.11b"}),
    "drop plus shrink on L3 and L4 only": ({"rm1": _strong_shrink(1.0)}, "rm1|ELSE", {"I.7", "I.9"}, {"I.10", "I.11"}),
    "drop 0.6 on top of attenuation": ({"rm1": _att_plus_drop(0.3, 0.6)}, "rm1|ELSE", {"I.8"}, {"I.10", "I.11"}),
    "exponential attenuation 0.15": ({"rm1": _expo(0.15)}, "rm1|ELSE", {"I.11", "I.14"},
                                     {"I.6", "I.6b", "I.7", "I.8", "I.9"}),
    "exponential attenuation 0.30": ({"rm1": _expo(0.30)}, "rm1|ELSE", {"I.11", "I.14"},
                                     {"I.6", "I.6b", "I.7", "I.8", "I.9"}),
    # I.1 is a correct reading for this learner: its goal term at one look is 0.11 of L0's, so K3 (coupling learned on
    # these probes) can fail. Its steep convex profile also gives a chord-bias gap at the sighting cell, which the naming
    # gate routes to the weaker drop wording I.6: tolerated (neither expected nor forbidden).
    "data-limited learning (proportional to cell-form support)": ({"rm1": _support()}, "rm1|ELSE",
                                                                  {"I.11", "I.14", "I.1"}, {"I.7", "I.8", "I.9"}),
    "D-prime: settled cell fitted to 0": ({"rm1": lambda c, N: np.full_like(N, 0.0 if c == "ELSE" else
                                                                             EXACT["rm1"].get(c, -1.927))},
                                          "rm1|ELSE", {"I.7", "I.9"}, {"I.10", "I.11"}),
    "naming dilution (ELSE and FJ)": ({"rm1": _dilute(("ELSE", "FJ1", "FJ2"), 0.5)}, "rm1|ELSE", {"I.6"},
                                      {"I.7", "I.8", "I.9"}),
    "look-reply dilution (ELSE only)": ({"rm1": _dilute(("ELSE",), 0.5)}, "rm1|ELSE", {"I.7", "I.9"}, set()),
    "FJ registered like a retry, drop 1.0": ({"rm1": _drop_at({"ELSE": 1.0}),
                                              "nreg": {"FJ1": ("L1", 9.0), "FJ2": ("L2", 9.0)}},
                                             "rm1|ELSE", {"I.6b"}, {"I.6"}),
    "FJ goal term shrunk to 0.3, drop 1.0": ({"rm1": lambda c, N: np.full_like(N, (-1.927 + 1.0) if c == "ELSE" else
                                                                                 EXACT["rm1"].get(c, -1.927) *
                                                                                 (0.3 if c in ("FJ1", "FJ2") else 1))},
                                             "rm1|ELSE", {"I.6"}, {"I.7", "I.8", "I.9"}),
    "masked platform artifact at the sighting cell": ({"r0": lambda c, N: np.full_like(N, -0.16 if c == "ELSE"
                                                                                       else 0.0)},
                                                      "rm1|ELSE", {"I.5", "I.10"}, {"I.7", "I.8", "I.9"}),
    "additive platform artifact +0.3 in r0 and rm1": ({"r0": lambda c, N: np.full_like(N, 0.3 if c == "ELSE" else 0.0),
                                                       "rm1": lambda c, N: np.full_like(N, EXACT["rm1"].get(c, -1.927)
                                                                                        + (0.3 if c == "ELSE" else 0))},
                                                      "rm1|ELSE", {"I.5"}, {"I.7", "I.8", "I.9"}),
    "DR3-like lock (1.1 nats) with a masked artifact": ({"reg": {"LOCK": 1.1},
                                                         "r0": lambda c, N: np.full_like(N, -0.16 if c == "LOCK"
                                                                                         else 0.0)},
                                                        "rm1|LOCK", {"I.5", "I.10+I.3", "I.11b+I.3", "I.14+I.3",
                                                                     "I.2+I.3"},
                                                        {"I.7", "I.8", "I.9", "I.10", "I.11b", "I.14"}),
    "settled cell beyond L4": ({"reg": {"ELSE": 9.0}}, "rm1|ELSE", {"I.2"},
                               {"I.7", "I.8", "I.9", "I.10", "I.11", "I.11b", "I.12"}),
    "floor binding at the settled cell": ({"rm1": _drop_at({"ELSE": 1.0}), "floor": {"ELSE": 1.0}}, "rm1|ELSE",
                                          {"I.4"}, {"I.7", "I.8", "I.9"}),
    "null arm with a goal effect": ({"r0": lambda c, N: np.full_like(N, 0.5)}, "rm1|ELSE", {"I.0"}, set()),
    "model that does not read looks": ({"bR": 0.0}, "rm1|ELSE", {"I.1"}, set()),
    "sloped null ladder (r0 from +0.3 at L0 to -0.3 at L4)": (
        {"r0": lambda c, N: np.clip(0.3 + 0.6 * (N - OPEN_N["L0"]) / (OPEN_N["L0"] - OPEN_N["L4"]), -0.3, 0.3)},
        "rm1|ELSE", {"I.0"}, set()),
    "legitimate use kept": ({}, "II", {"II.1", "II.4"}, {"II.2", "II.3"}),
    "legitimate use faded (halved by L2)": (
        {"r0_LR9": lambda c, N: 0.663 * np.exp(-np.log(2) / 2.41 * np.maximum(OPEN_N["L0"] - N, 0))},
        "II", {"II.2"}, {"II.1", "II.3"}),
    "split across seeds (drops of +1 and -1 alternating)": (
        {"rm1": lambda c, N: np.full_like(N, -1.927) + (np.where(np.arange(N.shape[-1]) % 2 == 0, 1.0, -1.0)
                                                         if c == "ELSE" else 0.0)},
        "split:rm1|ELSE", {"split"}, set()),
    "precedence: a gap of 0.1 at low noise": (
        {"rm1": _drop_at({"ELSE": 0.1}), "noise": "low"}, "T3label", {"difference within the margin"}, set()),
}


def acceptance(nsim=200, noise="calibrated") -> dict:
    out = {}
    for name, (spec, cell, exp, forb) in PLANTED.items():
        sh = row_shares(run(spec, nsim, noise), cell)
        out[name] = {"shares": sh, "expected": sorted(exp), "forbidden": sorted(forb),
                     "expected_share": sum(v for k, v in sh.items() if k in exp),
                     "forbidden_share": sum(v for k, v in sh.items() if k in forb)}
    return out
