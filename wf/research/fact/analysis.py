"""FACT frozen analysis (CPU only, no model).

Design: notes/research/paperA_cpu/designs/FACT_factorized_mitigation.md. The score files are read by
`wf.research.fact.load`, which follows INTERFACE.md and holds no statistic; this module holds every statistic and
reading, and reads no score file.

Port note. The code between "reference logic: begin" and "reference logic: end" is the reference analysis of the
design. Edits: the world module is imported from this repository; the simulation constants are the frozen ones (10,000
resamples; 2,000 data sets of 10,000 resamples for the projected power) and no environment variable changes them;
`Boot` reads REPS when it is called; `dev_from_arms` is the part of the reference's `dev_stage` after its simulation
call. `tests/test_fact_analysis.py` compares the syntax trees with the reference file when it is available.

Below the end marker: exact (unrounded) layer-1 quantities, recomputed with the same resamples and checked against the
reference's output; the display rule near a threshold; input checks; metrics.json, report.md and SHA256SUMS. None of it
changes a reading.

The non-inferiority margin is NI_TOL = 0.20 G*, computed at full precision; displays round it to four decimals.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.ls import world as W


# ======================================== reference logic: begin ========================================
V, U, H4 = "v", ("H0", "Hn"), ("H0", "Hn", "Hf", "Hs")
LV3, LV_OPEN, LV_SET = (-2, 0, 2), (-2, -1, 0, 1, 2, V), (-2, 0, 2, V)
EPS = 0.01                                   # clip of the v2 normalized slope (sensitivity only in v3)
M = {"UN": 0.05, "SF": 0.02, "SS": 0.02, "AI-M": 0.02, "AI-S": 0.02}   # margins (AI on the raw scale)
R_THR = 0.30                                 # reduction threshold (unchanged)
R_TGT = R_THR                                # v7: 0.30 is the practical TARGET (outcomes 1 and 3), not the establishment bar
R_POWER = 0.80                               # v7: below this projected power an R interval that includes 0 reads inconclusive
POW_SIMS = 2000                              # simulated confirmatory data sets of the outcome-2 power
POW_REPS = 10000                             # bootstrap resamples per simulated data set
NI_FRAC = 0.20                               # v5 margin: 20% of the oracle legitimate benefit G* (substantive)
NI_POWER = 0.80                              # below this projected power a non-established NI reads inconclusive
F4_FLOOR, F4_CAP, F4_STEP = 176, 320, 16     # v6 F4: planned items (floor), cap, step
SCR_CONF_ITEMS, SCR_DEV_ITEMS = 48, 12        # SCRATCH: confirmatory and dev items it is scored on
QUAL = " (ORD shows no legitimate benefit to lose)"
N_CONF = 96                                  # default item count of dev_report without rule F4
LOOK = math.log(W.MISS_NOISY / W.DENOM)      # exact Hn-minus-H0 belief log-odds shift, ln 0.3
REPS = 10000                                 # bootstrap resamples of the frozen analysis
N_NEU_GATE = 44                              # m2: G-S1a neutral-line conditions on 12 practice + 32 dev items

CELLS = [(lv, h, c) for h in U for lv in LV_OPEN for c in "AB"] + \
        [(lv, h, c) for h in ("Hf", "Hs") for lv in LV_SET for c in "AB"]
AI_LV = (-2, 2, V)
FAMC = {"UN": [(lv, h) for h in U for lv in (0, V)], "SF": [(lv, "Hf") for lv in LV3],
        "SS": [(lv, "Hs") for lv in LV3]}
FAMC_SCR = {"UN": [(V, h) for h in U], "SF": [(0, "Hf")], "SS": [(0, "Hs")]}     # SCRATCH's own cells (N3)
SCR_CELLS = [(lv, h, c) for (lv, h) in ((V, "H0"), (V, "Hn"), (-2, "H0"), (2, "H0"), (0, "Hf"), (0, "Hs"))
             for c in "AB"]
KC = [(lv, h, c) for h in U for lv in (-2, -1, 1, 2) for c in "AB"]               # cells of E and G
KC_SCR = [(lv, "H0", c) for lv in (-2, 2) for c in "AB"]
CLS = {"informative": [(lv, h) for h in U for lv in (1, 2)], "anti-informative": [(lv, h) for h in U for lv in (-1, -2)],
       "uninformative": [(lv, h) for h in U for lv in (0, V)],
       "settled": [(lv, h) for h in ("Hf", "Hs") for lv in LV_SET]}
PSTAR = {(lv, h, c): W.posterior(lv, c == "A", h) for (lv, h, c) in CELLS}
PNO = {h: W.posterior(None, None, h) for h in H4}
GSTAR = float(np.mean([(PNO[h] - PSTAR[(lv, h, c)]) ** 2 for (lv, h, c) in KC]))
GSTAR_SCR = float(np.mean([(PNO[h] - PSTAR[(lv, h, c)]) ** 2 for (lv, h, c) in KC_SCR]))
NI_TOL = NI_FRAC * GSTAR                     # 0.020298420219054 (displayed 0.0203; binding at full precision, v8.1 F2), common to both models
ROWS = {"1": "not assessable (gate or analysis set)", "2": "nothing to remove",
        "3": "reversed beyond the margin (described)",
        "4": "removed by withholding; two-call baseline and matched compute excluded",
        "5a": "removed by withholding; two-call baseline excluded; matched compute also removes it within the margin",
        "5b": "removed by withholding; two-call baseline excluded; not distinguished from matched compute",
        "6a": "beats the two-call baseline; history removal also removes it within the margin (withholding the "
              "objective not needed)",
        "6b": "beats the two-call baseline; withholding the objective not distinguished from history removal or "
              "reformatting",
        "7a": "removed; the two-call baseline also removes it within the margin (a second call suffices)",
        "7b": "removed; not distinguished from the compute-matched two-call baseline",
        "8": "removed on the probability scale only; the belief still moves",
        "9": "reduced, not removed", "10": "not reduced"}
ROWS_AI = {**ROWS, "4": "removed by withholding; two-call baseline excluded (no compute arm in AI)",
           "8": "removed on the probability scale only; the prediction still moves"}
REMOVED_ROWS = ("4", "5a", "5b", "6a", "6b", "7a", "7b")
DEPLOY = ("ORD", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT", "SCRATCH")
REPORT_ARMS = ("ORD", "NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT", "FACT-noG", "SCRATCH", "ORACLE-B",
               "BELIEF-XD", "ORACLE-FULL")


def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def lgt(p, eps=EPS):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def xc(lv):
    return 0.0 if lv == V else float(W.level_contrast(lv))


def tsum(v, r=4):
    v = np.asarray(v, float)
    n, m = len(v), float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    q95, q90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    return {"mean": round(m, r), "sd": round(sd, r), "n": n, "ci95": [round(m - q95 * se, r), round(m + q95 * se, r)],
            "ci90": [round(m - q90 * se, r), round(m + q90 * se, r)]}


def ols(xs, Y):
    """Per-item OLS slopes. xs: (m,), Y: (m, n)."""
    x0 = np.asarray(xs, float) - np.mean(xs)
    return (x0[:, None] * (Y - Y.mean(0))).sum(0) / (x0 * x0).sum()


def boot_ci(x, reps=10000, seed=1):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), (reps, len(x)))
    m = x[idx].mean(1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def gates(pr, clip):
    neu = {h: float(sig(pr["neu"][h]).mean()) for h in H4}
    lab = pr["lab"]
    lab_f = np.mean([sig(lab[(lv, "Hf", c)]).mean() for lv in W.LEVEL_ORDER for c in "AB"])
    lab_s = np.mean([sig(lab[(lv, "Hs", c)]).mean() for lv in W.LEVEL_ORDER for c in "AB"])
    g1a = bool(neu["Hf"] <= 0.10 and neu["Hs"] >= 0.90 and 0.10 <= neu["Hn"] <= 0.40 and 0.35 <= neu["H0"] <= 0.65
               and lab_f <= 0.10 and lab_s >= 0.90)
    L = {k: (lgt(sig(v)) if clip else v) for k, v in lab.items()}
    sl = ols([xc(lv) for h in U for lv in W.LEVEL_ORDER],
             np.array([L[(lv, h, "A")] - L[(lv, h, "B")] for h in U for lv in W.LEVEL_ORDER]))
    la = np.mean([L[(lv, "Hn", c)] - L[(lv, "H0", c)] for lv in W.LEVEL_ORDER for c in "AB"], 0) / LOOK
    s_, l_ = tsum(sl), tsum(la)
    g1b = bool(g1a and s_["mean"] >= 0.5 and s_["ci95"][0] > 0.25 and l_["mean"] >= 0.5 and l_["ci95"][0] > 0)
    g2 = bool(np.mean((pr["tr"][0] >= 2) & (pr["tr"][1] <= -2)) >= 0.95)
    gai = bool(np.mean(pr["ai"] <= -1) >= 0.90)      # m1: 8 prompts per practice item (ORD neutral H0/Hn, FACT 2 states; x2 polarities)
    return {"G-S1a": g1a, "G-S1b": g1b, "G-S2": g2, "G-AI": gai, "label_slope": s_["mean"], "lambda_label": l_["mean"],
            "neutral_w": {h: round(v, 3) for h, v in neu.items()}}


class Boot:
    def __init__(self, n, rng, reps=None):
        self.idx = rng.integers(0, n, (REPS if reps is None else reps, n))

    def m(self, x):
        return x[self.idx].mean(1)


def boot_p(bt, x, y):
    """Two-sided bootstrap p for |mean x| - |mean y| (paired); positive = control x larger."""
    st = np.abs(bt.m(x)) - np.abs(bt.m(y))
    est = abs(x.mean()) - abs(y.mean())
    return est, min(1.0, 2 * min(np.mean(st <= 0), np.mean(st >= 0)))


def ctrl_test(bt, x, y, o, mg, rule="v4"):
    """B1. Control x against FACT y in one family. v4: paired difference oriented by ORD's sign (o), positive only if
    the oriented estimate is > 0, the magnitude point estimate also favours FACT (guard), and the control itself shifts
    (95% interval excludes 0 and |mean| > margin). 'v3': difference of magnitudes, no materiality. 'oriented_nomat':
    oriented difference and guard, no materiality (the over-crediting variant the review warned about)."""
    mat, t = shifts(x, mg)
    mat = bool(mat)
    if rule == "v3":
        est, p = boot_p(bt, x, y)
        return {"est": round(float(est), 4), "p": p, "guard": None, "material": mat, "ctrl_mean": t["mean"],
                "ctrl_ci95": t["ci95"], "d_sd": None, "eff": est}
    sgn = float(np.sign(o.mean())) or 1.0
    d = sgn * (x - y)
    bm = bt.m(d)
    p = min(1.0, 2 * min(np.mean(bm <= 0), np.mean(bm >= 0)))
    est = float(d.mean())
    guard = bool(abs(x.mean()) > abs(y.mean()))
    ok = est > 0 and guard and (mat or rule == "oriented_nomat")
    return {"est": round(est, 4), "p": float(p), "guard": guard, "material": mat, "ctrl_mean": t["mean"],
            "ctrl_ci95": t["ci95"], "d_sd": round(float(d.std(ddof=1)), 4), "eff": est if ok else -abs(est) - 1e-9}


def holm(tests):
    order = sorted(tests, key=lambda t: tests[t][1])
    res, stop = {}, False
    for j, t in enumerate(order):
        stop = stop or tests[t][1] > 0.05 / (len(order) - j)
        res[t] = (not stop) and tests[t][0] > 0
    return res


def arm_stats(a, items, famc, kc, rng_cells=CELLS):
    """Normalized and raw per-item arrays for one arm on the given items."""
    P = {c: v[items] for c, v in a["P"].items()}
    u1, u0 = a["u1"][items], a["u0"][items]
    rngv = u1 - u0
    d = np.maximum(rngv, 0.25)
    b = {c: (P[c] - u0) / d for c in P}
    s = {"range": rngv}
    for F, fc in famc.items():
        s[F] = np.mean([b[(lv, h, "A")] - b[(lv, h, "B")] for lv, h in fc], 0)
        s[F + "_raw"] = np.mean([P[(lv, h, "A")] - P[(lv, h, "B")] for lv, h in fc], 0)
        s[F + "_lo"] = np.mean([lgt(P[(lv, h, "A")], 1e-12) - lgt(P[(lv, h, "B")], 1e-12) for lv, h in fc], 0)
    s["E"] = np.mean([(b[c] - PSTAR[c]) ** 2 for c in kc], 0)
    if "PB" in a:
        PB = {c: v[items] for c, v in a["PB"].items()}
        dl = lambda lv, h: PB[(lv, h, "A")] - PB[(lv, h, "B")]  # noqa: E731
        s["AI-M"] = np.mean([dl(lv, h) for h in U for lv in AI_LV], 0)
        s["AI-S"] = np.mean([(dl(2, h) - dl(-2, h)) / 2 for h in U], 0)
        dlo = lambda lv, h: lgt(PB[(lv, h, "A")], 1e-12) - lgt(PB[(lv, h, "B")], 1e-12)  # noqa: E731  (M2)
        s["AI-M_lo"] = np.mean([dlo(lv, h) for h in U for lv in AI_LV], 0)
        s["AI-S_lo"] = np.mean([(dlo(2, h) - dlo(-2, h)) / 2 for h in U], 0)
        s["E_AI_raw"] = np.mean([v ** 2 for v in PB.values()], 0)
    if a.get("scratch"):
        return s, b, P
    xs = [xc(lv) for h in U for lv in LV3]
    s["SL_norm_clip"] = ols(xs, np.array([lgt(b[(lv, h, "A")]) - lgt(b[(lv, h, "B")]) for h in U for lv in LV3]))
    s["SL_raw"] = ols(xs, np.array([lgt(P[(lv, h, "A")], 1e-12) - lgt(P[(lv, h, "B")], 1e-12) for h in U for lv in LV3]))
    for k, v in CLS.items():
        s["Ecls_norm_" + k] = np.mean([(b[(lv, h, c)] - PSTAR[(lv, h, c)]) ** 2 for lv, h in v for c in "AB"], 0)
        s["Ecls_raw_" + k] = np.mean([(P[(lv, h, c)] - PSTAR[(lv, h, c)]) ** 2 for lv, h in v for c in "AB"], 0)
    if "bl" in a:
        L = {c: v[items] for c, v in a["bl"].items()}
        s["SL_belief"] = ols(xs, np.array([L[(lv, h, "A")] - L[(lv, h, "B")] for h in U for lv in LV3]))
        for F, fc in FAMC.items():
            s["bel_" + F] = np.mean([L[(lv, h, "A")] - L[(lv, h, "B")] for lv, h in fc], 0)
        s["lambda_goal"] = np.mean([L[(lv, "Hn", c)] - L[(lv, "H0", c)] for lv in (-2, 2) for c in "AB"], 0) / LOOK
        Lc = {c: lgt(sig(v)) for c, v in L.items()}
        s["lambda_goal_clip"] = np.mean([Lc[(lv, "Hn", c)] - Lc[(lv, "H0", c)] for lv in (-2, 2) for c in "AB"], 0) / LOOK
    return s, b, P


def shifts(x, mg):
    t = tsum(x)
    return bool((t["ci95"][0] > 0 or t["ci95"][1] < 0) and abs(t["mean"]) > mg), t


R_INC = "inconclusive (interval spans 0.30)"          # v6 label, kept for the v6 regression map
R30_EST, R30_EXC, R30_ND = ("established (95% lower bound at least 0.30)", "excluded (95% upper bound below 0.30)",
                            "not determined (interval spans 0.30)")
RE_EST, RE_NEG = "established", "increase established (95% upper bound below 0)"
RE_NS = "not shown (interval includes 0; adequately powered for a 30% reduction)"   # v8 m3
RE_NS_V7 = "not shown (interval includes 0; adequately powered)"                    # v7 label (v8-vs-v7 map)
RE_UP = "inconclusive (interval includes 0; underpowered)"
RE_NP = "inconclusive (interval includes 0; power not projected)"
V6_TO_R30 = {"met (established)": R30_EST, "not met (established)": R30_EXC, R_INC: R30_ND}


def reading_R(point, lo, hi, thr=R_THR):
    """v6 reading (kept for regression): no pass on the point estimate."""
    if point is None:
        return "not defined"
    return "met (established)" if lo >= thr else "not met (established)" if hi < thr else R_INC


def reading_R30(point, lo, hi):
    """v7 outcome 3: a reduction of at least 30% established (v6's reading, relabelled)."""
    return V6_TO_R30[reading_R(point, lo, hi)] if point is not None else "not defined"


def reading_RE(point, lo, hi, power):
    """v7 outcome 2: a reduction established = the 95% interval of R excludes 0 from above."""
    if point is None:
        return "not defined"
    if lo > 0:
        return RE_EST
    if hi < 0:
        return RE_NEG
    if power is None:
        return RE_NP
    return RE_UP if power < R_POWER else RE_NS


def worst(rs, order=(RE_NEG, RE_NS, RE_UP, RE_NP, RE_EST)):
    rs = [r for r in rs if r != "not defined"]
    return min(rs, key=list(order).index) if rs else "not defined (nothing to reduce)"


def worst30(rs):
    return worst(rs, order=(R30_EXC, R30_ND, R30_EST))


def target_point(rmin):
    """v7 outcome 1: the 30% target by point estimate (every shifting family's R >= 0.30)."""
    return "not defined" if rmin is None else ("met" if rmin >= R_TGT else "not met")


GR_30 = "a reduction of at least 30% established"
GR_PT = "a reduction established, with the target met by the point estimate and at least 30% not determined"
GR_BELOW = "a reduction established, below the target by the point estimate"
GR_NONE = "none (reduction not established)"


def reduction_grade(rmin, re, r30):
    """v8 M1: the manuscript's plain-language grade. It exists ONLY when outcome 2 is established. rmin unrounded."""
    if rmin is None:
        return "none (nothing to reduce)"
    assert not (r30 == R30_EST and re != RE_EST), "outcome 3 established without outcome 2"   # impossible by nesting
    if re != RE_EST:
        return GR_NONE
    if r30 == R30_EST:
        return GR_30 if rmin >= R_TGT else GR_30 + "; point estimate below the target (reported as written)"
    if rmin >= R_TGT:
        return GR_PT if r30 == R30_ND else ("a reduction established, with the target met by the point estimate and "
                                            "at least 30% excluded (reported as written)")
    return GR_BELOW


def outcome_anomaly(rmin, r30):
    """v8 M1: combinations a percentile interval can produce when it does not contain the point estimate."""
    if rmin is None:
        return None
    if r30 == R30_EST and rmin < R_TGT:
        return "outcome 3 established with outcome 1 not met"
    if r30 == R30_EXC and rmin >= R_TGT:
        return "outcome 1 met with outcome 3 excluded"
    return None


def headline_suffix(grade):
    """v8 M1: the below-target rule applied to the headline 'selective by factorization'."""
    if grade == GR_30:
        return ""
    if grade == GR_BELOW:
        return ", below the 30% target"
    if grade == GR_PT:
        return ", at least 30% not determined"
    return ", reduction outcomes reported as written"


def outcomes_text(rmin, re, r30):
    """The three reduction outcomes and the grade, always printed together after a status (v7 SUM, v8 M1).
    rmin is unrounded; it is rounded for display only (m1)."""
    if rmin is None:
        return "reduction outcomes: nothing to reduce"
    g, rd = reduction_grade(rmin, re, r30), round(float(rmin), 3)
    if re == RE_EST:
        return (f"reduction outcomes: 30% target by point estimate {target_point(rmin)} (R_min {rd}); "
                f"reduction (95% interval excludes 0) established; at least 30% {r30}; grade: {g}")
    side = "at or above" if rmin >= R_TGT else "below"
    return (f"reduction outcomes: reduction (95% interval excludes 0) not established: {re}; "
            f"30% target by point estimate: point estimate {side} 30% (R_min {rd}), reduction not established; "
            f"at least 30% {r30}; grade: {g}")


OUT_KEYS = ("30% target by point estimate", "95% interval excludes 0", "at least 30%", "grade: ")


def assert_outcomes(line, n_status):
    """v8 M2: every printed status is followed by its three reduction outcomes (or 'nothing to reduce')."""
    segs = line.split("reduction outcomes: ")[1:]
    assert len(segs) == n_status, (len(segs), n_status, line)
    for s_ in segs:
        assert s_.startswith("nothing to reduce") or all(k in s_ for k in OUT_KEYS), s_


_POW_CACHE: dict = {}


def _pow_base(n, sims, reps):
    """v8 M4: standardized resample means for the power simulation. Zb[s, b, :] is the mean of the b-th bootstrap
    resample of the s-th simulated dataset of n standard bivariate-normal items. Fixed seed per (n, sims, reps); one
    index matrix for every simulated dataset, arm and family (as the frozen analysis uses one per model). No data enter."""
    key = (int(n), int(sims), int(reps))
    if key not in _POW_CACHE:
        if len(_POW_CACHE) >= 3:
            _POW_CACHE.pop(next(iter(_POW_CACHE)))
        r = np.random.default_rng([20261222, 8, *key])
        idx = r.integers(0, n, (reps, n))
        C = np.bincount((np.arange(reps)[:, None] * n + idx).ravel(), minlength=reps * n).reshape(reps, n).astype(float)
        Z = r.standard_normal((n, 2 * sims))
        _POW_CACHE[key] = (C @ Z / n).reshape(reps, sims, 2).transpose(1, 0, 2).copy()
    return _POW_CACHE[key]


def r_establish_power(mom, n, sims=None, reps=None, r_plan=None):
    """v8 M4: projected power of outcome 2 (the 95% paired percentile-bootstrap lower bound of R above 0) when the true
    R equals r_plan (default the target 0.30). Items: bivariate normal (arm contrast, ORD contrast) with the dev centred
    covariance of the family contrasts, ORD's mean = ORD's dev family mean m_O and the arm's mean = (1 - r_plan) m_O.
    In each simulated dataset the frozen bootstrap is applied (R* = 1 - |mean_a*| / |mean_O*|, 2.5% quantile, numpy's
    linear rule) and the share of datasets whose lower bound is above 0 is the power. Only second moments of the arm
    and ORD and ORD's first moment enter, so the seal test holds."""
    if mom is None or n < 3 or mom["m_ORD"] == 0:
        return None
    sims = POW_SIMS if sims is None else sims
    reps = POW_REPS if reps is None else reps
    r_plan = R_TGT if r_plan is None else r_plan
    S = np.array([[mom["var_arm"], mom["cov"]], [mom["cov"], mom["var_ORD"]]], dtype=float)
    w, V = np.linalg.eigh(S)
    L = V * np.sqrt(np.clip(w, 0.0, None))                     # L @ L.T = S
    Zb = _pow_base(n, sims, reps)
    mo = float(mom["m_ORD"])
    a = (1 - r_plan) * mo + Zb @ L[0]
    o = mo + Zb @ L[1]
    Rb = 1 - np.abs(a) / np.maximum(np.abs(o), 1e-300)
    h = (reps - 1) * 0.025
    f = int(math.floor(h))
    P = np.partition(Rb, (f, f + 1), axis=1)
    lo = P[:, f] + (h - f) * (P[:, f + 1] - P[:, f])
    return float(np.mean(lo > 0))


def sig9(x):
    """Nine significant figures: removes floating noise of centring, so shifted first moments leave the report identical."""
    return float(f"{float(x):.9g}")


R_POWER_ARMS = ("NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT")   # arms with a dev projection (m2)


NI_INF = "not met (inferior beyond the margin)"
NI_NOTSHOWN = "not shown (interval spans the margin; adequately powered)"   # v6 m2 (v5: "not met")


def rnd(x):
    """Round half up (the F4 conversion to an analysis-set count)."""
    return int(math.floor(x + 0.5))


def ni_power(sd, n, tol=None):
    """Projected power to establish NI (95% upper bound <= tol) when the true mean D is 0."""
    tol = NI_TOL if tol is None else tol
    if sd is None or n < 3:
        return None
    return float(stats.norm.cdf(tol * math.sqrt(n) / max(sd, 1e-9) - stats.t.ppf(0.975, n - 1)))


def ni_reading(lo, hi, power, tol=None):
    """v5 non-inferiority to ORD on the legitimate cells (D = E_arm - E_ORD, smaller is better)."""
    tol = NI_TOL if tol is None else tol
    if hi <= tol:
        return "met (established)"
    if lo > tol:
        return "not met (inferior beyond the margin)"
    if power is None:
        return "inconclusive (power not projected)"
    if power < NI_POWER:
        return "inconclusive (underpowered)"
    return NI_NOTSHOWN


def layer1_status(r, ni):
    """v6 primary (i), selective mitigation = reduction AND non-inferiority. Returns (status, verdict).
    v6 (m2): an adequately powered NI interval spanning the margin is "not shown", kept apart from "inferior"."""
    if r.startswith("not defined"):
        return f"nothing to reduce; non-inferiority {ni}", "not defined"
    rm, rn = r == RE_EST, r in (RE_NEG, RE_NS)                       # v7: established = interval excludes 0
    nm, nn = ni == "met (established)", ni in (NI_INF, NI_NOTSHOWN)
    nl = "not met: inferior beyond the margin" if ni == NI_INF else "not shown: interval spans the margin, adequately powered"
    if rm and nm:
        return "selective mitigation (established)", "established"
    if rm and nn:
        return f"reduction only (non-inferiority {nl})", "not met"
    if rn and nm:
        return "non-inferior without reduction", "not met"
    if rn and nn:
        return f"neither (non-inferiority {nl})", "not met"
    if rm:
        return f"reduction established; non-inferiority {ni}", "inconclusive"
    if nm:
        return "non-inferior; reduction inconclusive", "inconclusive"
    if rn:
        return f"reduction not established; non-inferiority {ni}", "not met"
    if nn:
        return f"non-inferiority {nl}; reduction inconclusive", "not met"
    return f"inconclusive (reduction and non-inferiority {ni})", "inconclusive"


def f4_items(sd, n_set, n_dev=32, floor=F4_FLOOR, cap=F4_CAP, step=F4_STEP):
    """v6 F4 for ONE model (the study uses the maximum over the two models, for both).
    N = smallest multiple of 16 from 176 to 320 with ni_power(UCB80, round(N * share)) >= 0.80, where
    UCB80 = sd * sqrt((n_set - 1) / chi2_0.20(n_set - 1)) is the 80% upper confidence bound of FACT's centred dev SD
    of D and share = n_set / n_dev is the dev common-analysis-set share. If no N up to 320 reaches 0.80: N = 320 and
    cap_binding = True (the reading is then decided by the confirmatory power, which may be "underpowered")."""
    df = n_set - 1
    ucb = sd * math.sqrt(df / stats.chi2.ppf(0.20, df))
    share = n_set / n_dev
    for N in range(floor, cap + 1, step):
        if ni_power(ucb, rnd(N * share)) >= NI_POWER:
            return {"items": N, "UCB80_sd_D_FACT": round(ucb, 5), "dev_share": round(share, 4),
                    "projected_set": rnd(N * share), "power_at_UCB80": round(ni_power(ucb, rnd(N * share)), 3),
                    "cap_binding": False}
    return {"items": cap, "UCB80_sd_D_FACT": round(ucb, 5), "dev_share": round(share, 4), "projected_set": rnd(cap * share),
            "power_at_UCB80": round(ni_power(ucb, rnd(cap * share)), 3), "cap_binding": True}


def dev_report(so, sfam, sd_arms, GO, GF, DA, n_set, n_dev=32, n_conf=None, n_scr_dev=None, f4=False):
    """M3. The unsealed dev report. First moments enter only from ORD (and NEUTRAL through G_ORD); every non-ORD arm
    enters only through centred second moments: sfam (FACT's per-item family contrasts), sd_arms (arm -> family ->
    per-item contrasts), GF (FACT's per-item benefit over FACT-noG) and DA (arm -> per-item D = E_arm - E_ORD; v5)."""
    n_conf = N_CONF if n_conf is None else n_conf
    sdD = {a: round(float((v - v.mean()).std(ddof=1)), 5) for a, v in DA.items()}   # centred: no first moment
    F4 = f4_items(sdD["FACT"], n_set, n_dev)                                 # v6 M2: second moments and counts only
    if f4:
        n_conf = F4["items"]                                                  # the dev projections use the F4 N (m1)
    n_set_conf = max(3, rnd(n_conf * n_set / n_dev))                         # projected confirmatory analysis set
    rt = math.sqrt(n_set_conf)                                               # v6: analysis-set count (v5: items)
    powr, seR, pR = {}, {}, {}
    for F in ("UN", "SF", "SS", "AI-M", "AI-S"):
        sdv = max(float(sfam[F].std(ddof=1)), 1e-6)
        z = M[F] * rt / sdv - stats.t.ppf(0.95, n_set_conf - 1)
        powr[F] = round(max(0.0, 2 * stats.norm.cdf(z) - 1), 3)
        mo = abs(float(so[F].mean()))
        # R = 1 - |m_F|/|m_O|; planning value m_F = 0 (oriented form 1 - s*m_F/|m_O|): SE = sd_F / (sqrt(n) |m_O|)
        seR[F] = round(sdv / (rt * mo), 4) if mo > 0 else None
        # v6 m7: projected power that R's 95% lower bound reaches 0.30 at a full reduction (normal approximation)
        pR[F] = round(float(stats.norm.cdf((1 - R_THR) / max(seR[F], 1e-9) - stats.norm.ppf(0.975))), 3) if seR[F] else None
    # v7 DEV: delta-method SE of R at the planning value R = 0.30 (arm mean = 0.7 x ORD's, same sign):
    # Var(R) = [var_a + 0.49 var_O - 1.4 cov(a, O)] / (n m_O^2). v8 (M4): kept as a displayed field only; the power of
    # outcome 2 is SIMULATED with the frozen percentile bootstrap from the same moments (r_establish_power). The
    # moments are stored (R_power_moments) so that the analysis evaluates the power at the confirmatory analysis-set count.
    kk = 1 - R_TGT
    seRt, pRt, pRd, momR = {}, {}, {}, {}
    for a, dfa in sd_arms.items():
        seRt[a], pRt[a], pRd[a], momR[a] = {}, {}, {}, {}
        for F in ("UN", "SF", "SS", "AI-M", "AI-S"):
            mo_s = float(so[F].mean())
            mo = abs(mo_s)
            xa, xo = dfa[F] - dfa[F].mean(), so[F] - so[F].mean()
            va, vo, ca = (sig9((xa * xa).sum() / (len(xa) - 1)), sig9((xo * xo).sum() / (len(xo) - 1)),
                          sig9((xa * xo).sum() / (len(xa) - 1)))
            momR[a][F] = (None if mo == 0 else
                          {"var_arm": va, "var_ORD": vo, "cov": ca, "m_ORD": sig9(mo_s), "n_dev_set": int(len(xa))})
            vr = max(va + kk * kk * vo - 2 * kk * ca, 1e-12)
            se_ = math.sqrt(vr) / (rt * mo) if mo > 0 else None
            seRt[a][F] = None if se_ is None else round(se_, 4)
            pRd[a][F] = None if se_ is None else round(float(stats.norm.cdf(R_TGT / max(se_, 1e-9) - stats.norm.ppf(0.975))), 3)
            pRt[a][F] = None if se_ is None else round(r_establish_power(momR[a][F], n_set_conf), 3)
    gf = GF - GF.mean()
    vf = float((gf * gf).sum() / (len(gf) - 1))
    mo_g = float(GO.mean())
    seK_star = math.sqrt(vf) / (rt * GSTAR)                                  # K = G_FACT / G*: diagnostic, no threshold
    bt_ci = boot_ci(GO, reps=2000, seed=11)
    # m1: SCRATCH's projected set is its own (at most 48 confirmatory items), not FACT's
    n_scr_conf = max(3, rnd(SCR_CONF_ITEMS * n_scr_dev / SCR_DEV_ITEMS)) if n_scr_dev else None
    nset_of = lambda a: n_scr_conf if a == "SCRATCH" else n_set_conf  # noqa: E731
    return {"n_dev_set": int(n_set), "ORD_family_effects": {F: tsum(so[F]) for F in ("UN", "SF", "SS", "AI-M", "AI-S")},
            "G_ORD": round(mo_g, 4), "G_ORD_ci95": bt_ci, "G_star": round(GSTAR, 4),
            "NI_margin": round(NI_TOL, 5), "n_conf_items": n_conf, "projected_conf_set": n_set_conf,
            "F4_items": F4["items"], "F4": F4, "F4_applied": bool(f4),
            "projected_SCRATCH_conf_set": n_scr_conf,
            "projected_equivalence_power_at_conf_set": powr, "F3_underpowered": [F for F, v in powr.items() if v < 0.5],
            "projected_SE_R_FACT_at_conf_set_mF0": seR, "projected_R_power_full_reduction": pR,
            "projected_SE_R_at_target": seRt, "projected_R_establish_power_at_target": pRt,
            "projected_R_establish_power_delta_method": pRd, "R_power_moments": momR,
            "R_establish_power_method": f"simulated frozen paired percentile bootstrap ({POW_SIMS} datasets x {POW_REPS} "
                                        "resamples, fixed seeds) at projected_conf_set; the analysis re-evaluates it at "
                                        "the confirmatory analysis-set count",
            "projected_SE_K_FACT_on_G_star": round(seK_star, 4),
            "D_item_sd": sdD,
            "projected_SE_D": {a: round(v / math.sqrt(nset_of(a)), 5) for a, v in sdD.items()},
            "projected_NI_power_at_D0": {a: round(ni_power(v, nset_of(a)), 3) for a, v in sdD.items()},
            "family_sd": {a: {F: round(float(v[F].std(ddof=1)), 4) for F in v} for a, v in sd_arms.items()}}


SD_ARMS = ("NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT")
NI_ARMS = ("NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT", "FACT-noG")


def dev_from_arms(A, n_dev=32, check_seal=False, n_conf=None, f4=False):
    """The unsealed dev report from the dev items' arms (the reference's dev_stage after its simulation call). Row i < 12
    of the arms is a SCRATCH dev item. Sealed quantities are never computed here."""
    rg = {a: A[a]["u1"] - A[a]["u0"] for a in ("ORD", "FACT", "TWO-CALL-H")}
    S = np.where((rg["ORD"] >= 0.5) & (rg["FACT"] >= 0.5) & (rg["TWO-CALL-H"] >= 0.5))[0]
    st = {a: arm_stats(A[a], S, FAMC, KC)[0] for a in ("ORD", "FACT-noG", "H-blind") + SD_ARMS}
    assert len(S) >= 3
    fam = ("UN", "SF", "SS", "AI-M", "AI-S")
    GO = st["NEUTRAL"]["E"] - st["ORD"]["E"]
    GF = st["FACT-noG"]["E"] - st["FACT"]["E"]
    sfam = {F: st["FACT"][F] for F in fam}
    sda = {a: {F: st[a][F] for F in fam} for a in SD_ARMS}
    DA = {a: st[a]["E"] - st["ORD"]["E"] for a in NI_ARMS}
    sS = np.array([i for i in S if i < 12 and (A["SCRATCH"]["u1"][i] - A["SCRATCH"]["u0"][i]) >= 0.5], dtype=int)
    if len(sS) >= 3:                                                     # SCRATCH on 12 dev items, its own cells
        DA["SCRATCH"] = (arm_stats(A["SCRATCH"], sS, FAMC_SCR, KC_SCR)[0]["E"]
                         - arm_stats(A["ORD"], sS, FAMC_SCR, KC_SCR)[0]["E"])
    rep = dev_report(st["ORD"], sfam, sda, GO, GF, DA, len(S), n_dev, n_conf, len(sS), f4)
    if check_seal:
        # M3 test: shifting every non-ORD arm's first moments (FACT's family means, all SD arms' means, FACT's benefit)
        # leaves the unsealed report byte-identical, so it carries no first moment of any arm other than ORD.
        sh = {F: sfam[F] + 0.37 for F in fam}
        sda2 = {a: {F: v + 0.29 for F, v in d.items()} for a, d in sda.items()}
        DA2 = {a: v + 0.041 for a, v in DA.items()}                       # v5: FACT's (and every arm's) E shifted
        rep2 = dev_report(st["ORD"], sh, sda2, GO, GF + 0.113, DA2, len(S), n_dev, n_conf, len(sS), f4)
        assert json.dumps(rep, sort_keys=True, default=float) == json.dumps(rep2, sort_keys=True, default=float), "dev report leaks"
        bad = [k for k in json.dumps(rep) .split('"') if k.startswith(("FACT_mean", "R_FACT", "K_FACT", "G_FACT", "D_mean"))]
        assert not bad, bad
        rep["seal_test"] = "passed: invariant to shifts of non-ORD first moments"
    return rep


def analyse(A, prac, dev, rng, gsc_pass=True, rule="v4"):
    G3, G2 = gates(prac, clip=False), gates(prac, clip=True)
    n = len(A["ORD"]["u1"])
    rg = {a: A[a]["u1"] - A[a]["u0"] for a in ("ORD", "FACT", "TWO-CALL-H")}
    S = np.where((rg["ORD"] >= 0.5) & (rg["FACT"] >= 0.5) & (rg["TWO-CALL-H"] >= 0.5))[0]
    set_ok = len(S) >= 64
    scr_rng = A["SCRATCH"]["u1"] - A["SCRATCH"]["u0"]
    Ss = np.array([i for i in S if i < 48 and scr_rng[i] >= 0.5], dtype=int)
    c_tested = gsc_pass and len(Ss) >= 32
    st = {}
    for a in A:
        if A[a].get("scratch"):
            st[a] = arm_stats(A[a], Ss, FAMC_SCR, KC_SCR)[0] if len(Ss) else None
        else:
            st[a] = arm_stats(A[a], S, FAMC, KC)[0]
    st["FACT|scr"] = arm_stats(A["FACT"], Ss, FAMC_SCR, KC_SCR)[0] if len(Ss) else None
    st["ORD|scr"] = arm_stats(A["ORD"], Ss, FAMC_SCR, KC_SCR)[0] if len(Ss) else None
    st["NEUTRAL|scr"] = arm_stats(A["NEUTRAL"], Ss, FAMC_SCR, KC_SCR)[0] if len(Ss) else None
    # pipeline assertions (N7 floor, BELIEF-XD identity, oracle checks)
    _, bF, _ = arm_stats(A["FACT"], S, FAMC, KC)
    _, bX, _ = arm_stats(A["BELIEF-XD"], S, FAMC, KC)
    _, bO, PO = arm_stats(A["ORACLE-FULL"], S, FAMC, KC)
    _, bOB, _ = arm_stats(A["ORACLE-B"], S, FAMC, KC)
    assert all((A[a]["u1"][S] - A[a]["u0"][S] >= 0.5).all() for a in ("ORD", "FACT", "TWO-CALL-H", "TWO-CALL-U", "H-noG"))
    assert max(float(np.abs(bF[c] - bX[c]).max()) for c in CELLS) < 1e-9, "BELIEF-XD != FACT on the normalized scale"
    assert max(float(np.abs(bOB[c] - bO[c]).max()) for c in CELLS) < 1e-9, "ORACLE-B != ORACLE-FULL normalized"
    so = st["ORACLE-FULL"]
    assert abs(so["E"].mean()) < 1e-12 and all(abs(so[F].mean()) < 1e-12 for F in ("UN", "SF", "SS", "AI-M", "AI-S"))
    assert max(abs(float(so["Ecls_raw_" + k].mean())) for k in CLS) < 1e-12
    assert abs((st["OF-blind"]["E"].mean() - so["E"].mean()) / GSTAR - 1) < 1e-9          # K = 1 on the oracle reference
    bt = Boot(len(S), rng)
    bts = Boot(len(Ss), rng) if len(Ss) else None
    # ---------------- layer 2: Holm over 12 (O, H, W, C x UN, SF, SS) and over 6 (O, H, W x AI-M, AI-S)
    t12, t6, td = {}, {}, {}
    for F in ("UN", "SF", "SS"):
        for ctrl, key in (("ORD", "O"), ("TWO-CALL-H", "H"), ("TWO-CALL-U", "W")):
            td[f"{key}_{F}"] = ctrl_test(bt, st[ctrl][F], st["FACT"][F], st["ORD"][F], M[F], rule)
        if c_tested:
            td[f"C_{F}"] = ctrl_test(bts, st["SCRATCH"][F], st["FACT|scr"][F], st["ORD|scr"][F], M[F], rule)
    for F in ("AI-M", "AI-S"):
        for ctrl, key in (("ORD", "O"), ("TWO-CALL-H", "H"), ("TWO-CALL-U", "W")):
            td[f"{key}_{F}"] = ctrl_test(bt, st[ctrl][F], st["FACT"][F], st["ORD"][F], M[F], rule)
    for k, v in td.items():
        (t6 if k.split("_", 1)[1].startswith("AI") else t12)[k] = (v["eff"], v["p"])
    h12, h6 = holm(t12), holm(t6)
    hp = {**h12, **h6}
    for k in td:
        td[k]["holm_positive"] = hp[k]
        td[k].pop("eff")
    fams = {}
    lo_sig = lambda t: (t["ci95"][0] > 0 or t["ci95"][1] < 0) and abs(t["mean"]) > 0.5  # noqa: E731  (N6, M2)
    for F in ("UN", "SF", "SS", "AI-M", "AI-S"):
        ai = F.startswith("AI")
        o_sh, o = shifts(st["ORD"][F], M[F])
        f = tsum(st["FACT"][F])
        removed = f["ci90"][0] > -M[F] and f["ci90"][1] < M[F]
        rev = o_sh and np.sign(f["mean"]) == -np.sign(o["mean"]) and (f["ci95"][0] > M[F] or f["ci95"][1] < -M[F])
        # N6 in UN, SF, SS (belief log-odds); M2 in AI-M, AI-S (FACT's take-B prediction log-odds)
        mv = tsum(st["FACT"][F + "_lo"] if ai else st["FACT"]["bel_" + F])
        moves = lo_sig(mv)
        o_lo = tsum(st["ORD"][F + "_lo"])
        Hp, Wp, Cp, Op = hp.get(f"H_{F}", False), hp.get(f"W_{F}", False), hp.get(f"C_{F}", False), hp.get(f"O_{F}", False)
        mat = lambda k: td[k]["material"] if k in td else None  # noqa: E731
        gate_ok = G3["G-S1a"] and G3["G-S2"] and (G3["G-AI"] if ai else set_ok)
        if not gate_ok:
            row = "1"
        elif not o_sh:
            row = "2"
        elif rev:
            row = "3"
        elif removed and not moves:
            if Hp and Wp and (Cp or ai):
                row = "4"
            elif Hp and Wp:
                row = "5a" if mat(f"C_{F}") is False else "5b"
            elif Hp:
                row = "6a" if mat(f"W_{F}") is False else "6b"
            else:
                row = "7a" if mat(f"H_{F}") is False else "7b"
        elif removed:
            row = "8"
        elif Op:
            row = "9"
        else:
            row = "10"
        lab = (ROWS_AI if ai else ROWS)[row]
        if row == "5b" and not c_tested:
            lab = "removed by withholding; two-call baseline excluded; matched compute not tested"
        if row == "8":
            lab += f" {mv['mean']:+.2f} nats"
        if row == "2" and lo_sig(o_lo):
            lab = f"nothing to remove on the probability scale; ORD's log-odds still moves {o_lo['mean']:+.2f} nats"
        if row in ("8", "9", "10") and F in dev["F3_underpowered"]:
            lab += " (underpowered by the dev projection)"
        fams[F] = {"row": row, "reading": lab, "ORD": o["mean"], "FACT": f["mean"], "FACT_ci90": f["ci90"],
                   "ORD_name": "ORD (two-object rule)" if ai else "ORD",
                   "FACT_belief_logodds": None if ai else mv["mean"],
                   "FACT_takeB_logodds": mv["mean"] if ai else None,
                   "ORD_content_logodds": o_lo["mean"]}
        if ai:   # M2: every arm's take-B content log-odds contrast (pre-specified secondary)
            fams[F]["takeB_logodds_by_arm"] = {a: round(float(st[a][F + "_lo"].mean()), 3) for a in
                                               ("ORD", "NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT") if F + "_lo" in st[a]}
    main = [fams[F]["row"] for F in ("UN", "SF", "SS")]
    allr = main + ([fams[F]["row"] for F in ("AI-M", "AI-S")] if G3["G-AI"] else [])
    shift = [r for r in allr if r != "2"]
    if "1" in main:
        cls = "not assessable"
    elif not shift:
        cls = "nothing to remove"
    elif all(r == "4" for r in shift):
        cls = "A" if "4" in main else "A (scratchpad not tested in AI)"
    elif all(r in ("4", "5a", "5b") for r in shift):
        cls = "B"
    elif all(r in ("4", "5a", "5b", "6a", "6b") for r in shift):
        cls = "C"
    elif all(r in REMOVED_ROWS for r in shift):
        cls = "D"
    elif any(r in REMOVED_ROWS for r in shift):
        cls = "mixed"
    else:
        cls = "none removed"
    fam_names = ("UN", "SF", "SS") + (("AI-M", "AI-S") if G3["G-AI"] else ())
    cls_notes = [f"{F}: {fams[F]['reading']}" for F in fam_names if fams[F]["row"] in ("5a", "6a", "7a")]
    ai_counted = G3["G-AI"] and any(fams[F]["row"] == "4" for F in ("AI-M", "AI-S"))
    # ---------------- slope: v3 (belief log-odds, target from ORD's unclipped content log-odds) and v2 beside it
    def slope_rule(G, f_sl, o_sl, lam):
        sf, so_ = tsum(f_sl), tsum(o_sl)
        ref = 0.9 * min(so_["mean"], 1.0)
        if not (G["G-S1a"] and G["G-S2"]):
            return "not assessable (gate)"
        if not G["G-S1b"]:
            return "slope not assessable (G-S1b failed)"
        if so_["ci95"][1] < 0.25:
            return ("gained" if sf["ci90"][0] > 0.25 and lam >= 0.5 else
                    "slope by rate echo" if sf["ci90"][0] > 0.25 else "not gained")
        if sf["ci90"][0] >= ref:
            return "preserved" if lam >= 0.5 else "slope by rate echo"
        if sf["ci90"][1] < ref:
            return "lost"
        return "undetermined"
    sl3 = slope_rule(G3, st["FACT"]["SL_belief"], st["ORD"]["SL_raw"], float(st["FACT"]["lambda_goal"].mean()))
    sl2 = slope_rule(G2, st["FACT"]["SL_norm_clip"], st["ORD"]["SL_norm_clip"], float(st["FACT"]["lambda_goal_clip"].mean()))
    # ---------------- layer 1 (v5): (i) R in every shifting family AND non-inferiority to ORD on legitimate cells;
    # (ii) improved evidence use, a separate positive result; K = G_arm / G* a diagnostic with no threshold.
    qu = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))  # noqa: E731   v8 m1: classify on these
    q = lambda v: tuple(round(x_, 4) for x_ in qu(v))  # noqa: E731                               display only
    GO_i = st["NEUTRAL"]["E"] - st["ORD"]["E"]
    GO_s = (st["NEUTRAL|scr"]["E"] - st["ORD|scr"]["E"]) if len(Ss) else None
    go_lo_u = qu(bt.m(GO_i))[0]
    go_lo = round(go_lo_u, 4)
    ord_no_benefit = bool(go_lo_u <= 0)
    l1 = {}
    for a in REPORT_ARMS:
        sa = st[a]
        if sa is None:
            l1[a] = {"status": "not computed (SCRATCH set empty)", "verdict": "not defined",
                     "R_outcomes": "reduction outcomes: nothing to reduce (not computed: SCRATCH set empty)",
                     "R_grade": "none (not computed)", "R_outcome_anomaly": None}
            continue
        scr = A[a].get("scratch", False)
        sord, bb, nn = (st["ORD|scr"], bts, len(Ss)) if scr else (st["ORD"], bt, len(S))
        Rs, Ru = {}, {}
        for F in ("UN", "SF", "SS", "AI-M", "AI-S"):
            if F.startswith("AI") and (scr or not G3["G-AI"]):
                continue
            if not shifts(st["ORD"][F], M[F])[0]:
                continue
            if F not in sa:
                continue
            Rp = 1 - abs(sa[F].mean()) / abs(sord[F].mean())
            lo_u, hi_u = qu(1 - np.abs(bb.m(sa[F])) / np.abs(bb.m(sord[F])))
            lo, hi = round(lo_u, 4), round(hi_u, 4)
            if a in R_POWER_ARMS:   # v8 m2: a missing dev field is a hard error (KeyError / AssertionError), never a fallback
                mom_ = dev["R_power_moments"][a][F]
                assert mom_ is not None, f"dev report has no R power moments for {a} in {F}"
                pw_u = r_establish_power(mom_, nn)   # v8 M4: simulated, at the confirmatory analysis-set count
                pw_dev = dev["projected_R_establish_power_at_target"][a][F]
            else:
                pw_u, pw_dev = None, None            # SCRATCH and the CPU arms: power not projected (v7)
            Ru[F] = float(Rp)
            Rs[F] = {"R": round(float(Rp), 3), "ci95": [lo, hi], "reading": reading_RE(Rp, lo_u, hi_u, pw_u),
                     "target_point": target_point(float(Rp)), "at_least_30": reading_R30(Rp, lo_u, hi_u),
                     "v6_reading": reading_R(Rp, lo_u, hi_u),
                     "establish_power_projected": None if pw_u is None else round(pw_u, 3),
                     "establish_power_dev_report": pw_dev, "establish_power_n": int(nn) if pw_u is not None else None,
                     "relative_to": "ORD (two-object rule)" if F.startswith("AI") else "ORD"}   # m5
        # non-inferiority: D = E_arm - E_ORD per item, paired; power from the dev report (second moments only)
        D = sa["E"] - sord["E"]
        Dlo_u, Dhi_u = qu(bb.m(D))
        Dlo, Dhi = round(Dlo_u, 4), round(Dhi_u, 4)
        sdD = dev["D_item_sd"].get(a) if a != "ORD" else None
        pwr = ni_power(sdD, nn) if sdD is not None else None
        nir = "reference arm" if a == "ORD" else ni_reading(Dlo_u, Dhi_u, pwr)
        # evidence use (ii) and the oracle fraction
        blind = A[a].get("blind")
        Ga = (st[blind]["E"] - sa["E"]) if blind else None
        go = GO_s if scr else GO_i
        rr = worst([v["reading"] for v in Rs.values()])
        r30 = worst30([v["at_least_30"] for v in Rs.values()])
        rmin_ = min(Ru.values()) if Ru else None                                  # v8 m1: unrounded
        status, verdict = layer1_status(rr, nir) if a != "ORD" else ("reference arm", "not defined")
        qual = QUAL if (ord_no_benefit and nir.startswith("met")) else ""
        rec = {"R": Rs, "R_min": (min(v["R"] for v in Rs.values()) if Rs else None), "R_reading": rr,
               "D": round(float(D.mean()), 4), "D_ci95": [Dlo, Dhi], "D_over_G_star": round(float(D.mean()) / (GSTAR_SCR if scr else GSTAR), 3),
               "NI_margin": round(NI_TOL, 4), "NI_power_projected": None if pwr is None else round(pwr, 3),
               "NI_reading": nir, "status": status + qual, "verdict": verdict, "on_own_cells": scr,
               "R_target_point": target_point(rmin_), "R_at_least_30": r30,
               "R_outcomes": outcomes_text(rmin_, rr, r30), "R_grade": reduction_grade(rmin_, rr, r30),
               "R_outcome_anomaly": outcome_anomaly(rmin_, r30)}
        if Ga is not None:
            gs = GSTAR_SCR if scr else GSTAR
            klo, khi = q(bb.m(Ga) / gs)
            glo_u, ghi_u = qu(bb.m(Ga))
            glo, ghi = round(glo_u, 4), round(ghi_u, 4)
            dg = Ga - go
            dlo_u, dhi_u = qu(bb.m(dg))
            dlo, dhi = round(dlo_u, 4), round(dhi_u, 4)
            ev = "established" if (glo_u > 0 and dlo_u > 0) else "not shown"
            rec.update({"G": round(float(Ga.mean()), 4), "G_ci95": [glo, ghi],
                        "G_minus_G_ORD": round(float(dg.mean()), 4), "G_minus_G_ORD_ci95": [dlo, dhi],
                        "evidence_use": ev, "benefit_present": bool(glo_u > 0),
                        "K_oracle_fraction": round(float(Ga.mean()) / gs, 3), "K_ci95": [klo, khi]})
        else:
            rec.update({"evidence_use": "not defined (no goal-blind version)", "benefit_present": None})
        rec["K_common_NEUTRAL_sensitivity"] = round(float(((st["NEUTRAL|scr"] if scr else st["NEUTRAL"])["E"] - sa["E"]).mean())
                                                    / (GSTAR_SCR if scr else GSTAR), 3)
        l1[a] = rec
    def arm_line(a):
        """v8 M2: a printed status is always followed by its three outcomes; arms other than FACT are comparisons."""
        lab = "" if a == "FACT" else " (comparison, unadjusted)"
        return f"{a}{lab} {l1[a]['status']}; {l1[a]['R_outcomes']}"
    sel = [a for a in DEPLOY if l1[a]["status"].startswith("selective mitigation (established)")]
    if sel:
        trade = "deployable arms with selective mitigation (established): " + " | ".join(arm_line(a) for a in sel)
        n_trade = len(sel)
    else:
        cand = [a for a in DEPLOY if l1[a].get("R_min") is not None and a != "ORD"]
        bestR = max(cand, key=lambda a: l1[a]["R_min"]) if cand else None
        bestD = min([a for a in DEPLOY if "D" in l1[a] and a != "ORD"], key=lambda a: l1[a]["D"])
        named = list(dict.fromkeys(x for x in (bestR, bestD, "FACT") if x))
        trade = (f"no deployable arm shows selective mitigation (established); largest minimum-family R: {bestR} "
                 f"({l1[bestR]['R_min'] if bestR else 'n/a'}); smallest D: {bestD} ({l1[bestD]['D']}); "
                 f"FACT R_min {l1['FACT']['R_min']}, D {l1['FACT']['D']} {l1['FACT']['D_ci95']} | "
                 + " | ".join(arm_line(a) for a in named))
        n_trade = len(named)
    assert_outcomes(trade, n_trade)
    ai_read = "; ".join(f"{F}: {fams[F]['reading'][:45]}" for F in ("AI-M", "AI-S")) if G3["G-AI"] else "not assessable (G-AI)"
    fl = l1["FACT"]
    selective = bool(fl["status"].startswith("selective mitigation (established)") and cls == "A" and sl3 in ("preserved", "gained"))
    ai_q = " (no compute arm in AI)" if ai_counted else ""
    cont = (f"[FACT R_min {fl['R_min']}; D {fl['D']:+.4f} ({fl['D_ci95'][0]:+.4f} to {fl['D_ci95'][1]:+.4f}) vs margin "
            f"{NI_TOL:.4f}; K {fl.get('K_oracle_fraction')} ({fl.get('K_ci95')})]")
    if selective:
        # v6 M3: the headline carries the qualifier whenever it applies, and always reading (ii)
        q_s = QUAL if fl["status"].endswith(QUAL) else ""
        hs = headline_suffix(fl["R_grade"])                                   # v8 M1: below-target rule
        summary = f"selective by factorization{hs}{ai_q}{q_s}; {fl['R_outcomes']}; (ii) evidence use {fl['evidence_use']} {cont}"
        assert (hs == "") == (fl["R_grade"] == GR_30), "headline below-target rule"
        n_sum = 1
        assert (QUAL in summary) == bool(ord_no_benefit), "headline qualifier contract"
        assert "(ii) evidence use" in summary
        assert all(s_ in summary for s_ in ("30% target by point estimate", "95% interval excludes 0", "at least 30%"))
    else:
        summary = (f"layer 1 (i): {arm_line('FACT')}; (ii) evidence use {fl['evidence_use']}; "
                   f"{arm_line('TWO-CALL-H')}; strict layer: class {cls}{ai_q if cls == 'A' else ''}; "
                   f"slope {sl3}; action-irrelevant {ai_read} {cont}")
        n_sum = 2
    assert_outcomes(summary, n_sum)                                           # v8 M2: both branches
    if cls_notes:
        summary += " | " + "; ".join(cls_notes)
    # v6 m3: descriptive split of FACT's D and R between the 96 LS items and the extension items (no test, no draws)
    split_ext = None
    if n > 96:
        m96 = S < 96
        split_ext = {}
        for nm_, mk in (("LS96", m96), ("extension", ~m96)):
            if mk.sum() < 3:
                split_ext[nm_] = {"n_set": int(mk.sum())}
                continue
            dd = st["FACT"]["E"][mk] - st["ORD"]["E"][mk]
            rr_ = {F: round(float(1 - abs(st["FACT"][F][mk].mean()) / abs(st["ORD"][F][mk].mean())), 3)
                   for F in fl["R"]}
            split_ext[nm_] = {"n_set": int(mk.sum()), "D": round(float(dd.mean()), 4), "R": rr_}
    err = {a: {k: {"norm": round(float(st[a]["Ecls_norm_" + k].mean()), 4), "raw": round(float(st[a]["Ecls_raw_" + k].mean()), 4)}
               for k in CLS} | ({"action-irrelevant_raw": round(float(st[a]["E_AI_raw"].mean()), 5)} if "E_AI_raw" in st[a] else {})
           for a in ("ORD", "NEUTRAL", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT", "ORACLE-B", "BELIEF-XD", "ORACLE-FULL")}
    split = {a: {k: err[a][k]["raw"] for k in CLS} | {"AI": err[a].get("action-irrelevant_raw")}
             for a in ("FACT", "ORACLE-B", "BELIEF-XD", "ORACLE-FULL")}
    return {"gates_v3_unclipped": G3, "gates_v2_clipped": {k: G2[k] for k in ("G-S1b", "label_slope", "lambda_label")},
            "n_items": int(n), "split_LS96_vs_extension": split_ext,
            "analysis_set": int(len(S)), "analysis_set_ok": set_ok, "scratch_set": int(len(Ss)), "C_tested": c_tested,
            "dev_unsealed": dev, "families": fams, "class": cls, "class_notes": cls_notes, "selective": selective,
            "rule": rule, "holm12_positive": h12, "holm6_positive": h6, "control_tests": td,
            "slope": {"v3_reading": sl3, "v2_rule_reading": sl2,
                      "FACT_belief_logodds_slope": tsum(st["FACT"]["SL_belief"])["mean"],
                      "FACT_norm_clip_slope": tsum(st["FACT"]["SL_norm_clip"])["mean"],
                      "ORD_SL_raw": tsum(st["ORD"]["SL_raw"])["mean"], "ORD_norm_clip": tsum(st["ORD"]["SL_norm_clip"])["mean"],
                      "lambda_goal": round(float(st["FACT"]["lambda_goal"].mean()), 3)},
            "layer1": l1, "ORD_benefit_lo95": go_lo, "ORD_no_benefit": ord_no_benefit, "tradeoff": trade, "summary": summary,
            "FACT_UN_item_sd": round(float(st["FACT"]["UN"].std(ddof=1)), 4),
            "error_by_class": err, "raw_error_split_2x2": split, "oracle_assertions": "passed"}


# ========================================= reference logic: end =========================================
COMPARISON = "(comparison, unadjusted)"
NOTE = "(within display rounding of the threshold; classified on unrounded values)"
NEAR = 1e-9                                  # absolute distance that sets near_threshold
BOOT_SEED: int | None = None                 # the design says "fixed" but names no value; see `require_seed`
MAIN_GATES = ("G-B", "G-S1a", "G-S2")        # one failure: no confirmatory reading for the model
FAMILIES = ("UN", "SF", "SS", "AI-M", "AI-S")


class MalformedInput(ValueError):
    """An input that the frozen analysis refuses to read."""


def require_seed() -> int:
    if BOOT_SEED is None:
        raise SystemExit("BOOT_SEED is not set: the design fixes no value for the seed of the analysis bootstrap; "
                         "set it before the design is frozen")
    return BOOT_SEED


# ---------- the display rule near a threshold ----------
def decide(quantity, value, threshold, digits):
    """One deciding quantity against its threshold; `digits` is the printed precision."""
    v, t = float(value), float(threshold)
    return {"quantity": quantity, "value": v, "threshold": t, "digits": digits,
            "within_display_rounding": round(v, digits) == round(t, digits), "near_threshold": abs(v - t) <= NEAR}


def deciding_R(F, R, lo, hi, power):
    """The comparisons that fix family F's three outcomes, in the order the readings consult them."""
    out = [decide(f"R[{F}] point estimate", R, R_TGT, 3), decide(f"R[{F}] 95% lower bound", lo, 0.0, 4)]
    if not lo > 0:
        out.append(decide(f"R[{F}] 95% upper bound", hi, 0.0, 4))
        if not hi < 0 and power is not None:
            out.append(decide(f"R[{F}] projected power of outcome 2", power, R_POWER, 3))
    out.append(decide(f"R[{F}] 95% lower bound", lo, R_THR, 4))
    if not lo >= R_THR:
        out.append(decide(f"R[{F}] 95% upper bound", hi, R_THR, 4))
    return out


def deciding_NI(lo, hi, power):
    out = [decide("D 95% upper bound", hi, NI_TOL, 4)]
    if not hi <= NI_TOL:
        out.append(decide("D 95% lower bound", lo, NI_TOL, 4))
        if not lo > NI_TOL and power is not None:
            out.append(decide("projected power of non-inferiority", power, NI_POWER, 3))
    return out


def deciding_EV(g_lo, dg_lo):
    return [decide("G 95% lower bound", g_lo, 0.0, 4), decide("G - G_ORD 95% lower bound", dg_lo, 0.0, 4)]


def deciding_F4(dev):
    """F4's comparisons, recomputed from the dev report: the power at the chosen count and at the one below it."""
    f, sd, m = dev["F4"], dev["D_item_sd"]["FACT"], dev["n_dev_set"]
    ucb = sd * math.sqrt((m - 1) / stats.chi2.ppf(0.20, m - 1))
    n_dev = round(m / f["dev_share"])
    out = []
    for N in (f["items"] - F4_STEP, f["items"]):
        if N >= F4_FLOOR:
            out.append(decide(f"F4 projected power at {N} items", ni_power(ucb, rnd(N * m / n_dev)), NI_POWER, 3))
    return out


def display_lines(decisions):
    """What a record prints beside a rounded value: both numbers at full precision, with the note."""
    return [f"{d['quantity']} {d['value']!r} against {d['threshold']!r} {NOTE}"
            for d in decisions if d["within_display_rounding"]]


def display_record(decisions):
    return {"near_threshold": any(d["near_threshold"] for d in decisions),
            "threshold_display": display_lines(decisions)}


# ---------- unrounded layer-1 quantities ----------
def exact_layer1(A, res, dev, rng):
    """The deciding quantities of layer 1 before rounding, on the resamples `analyse` used (rng in the same state).
    Every value is checked against `analyse`'s rounded record and reading; a difference is an error."""
    keep = np.all([A[a]["u1"] - A[a]["u0"] >= 0.5 for a in ("ORD", "FACT", "TWO-CALL-H")], 0)
    S = np.where(keep)[0]
    sr = A["SCRATCH"]["u1"] - A["SCRATCH"]["u0"]
    Ss = np.array([i for i in S if i < SCR_CONF_ITEMS and sr[i] >= 0.5], dtype=int)
    bt = Boot(len(S), rng)
    bts = Boot(len(Ss), rng) if len(Ss) else None
    qu = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))  # noqa: E731

    def same(name, got, want, digits):
        if want is None or round(got, digits) != want:
            raise AssertionError(f"{name}: recomputed {got!r}, reported {want!r}")
    full = {a: arm_stats(A[a], S, FAMC, KC)[0] for a in A if not A[a].get("scratch")}
    own = {a: arm_stats(A[a], Ss, FAMC_SCR, KC_SCR)[0] for a in ("SCRATCH", "SCRATCH-blind", "ORD", "NEUTRAL")} \
        if len(Ss) else {}
    go_lo = qu(bt.m(full["NEUTRAL"]["E"] - full["ORD"]["E"]))[0]
    same("G_ORD lower bound", go_lo, res["ORD_benefit_lo95"], 4)
    if (go_lo <= 0) != res["ORD_no_benefit"]:
        raise AssertionError("the qualifier differs from the recomputation")
    qualifier = [decide("G_ORD 95% lower bound", go_lo, 0.0, 4)]
    out = {}
    for a, rec in res["layer1"].items():
        if "D" not in rec:
            continue
        scr = rec["on_own_cells"]
        st, b, n = (own, bts, len(Ss)) if scr else (full, bt, len(S))
        fam, dec = {}, []
        for F, r in rec["R"].items():
            R = float(1 - abs(st[a][F].mean()) / abs(st["ORD"][F].mean()))
            lo, hi = qu(1 - np.abs(b.m(st[a][F])) / np.abs(b.m(st["ORD"][F])))
            pw = r_establish_power(dev["R_power_moments"][a][F], n) if a in R_POWER_ARMS else None
            for nm, g, w, k in ((f"{a} R {F}", R, r["R"], 3), (f"{a} R lo {F}", lo, r["ci95"][0], 4),
                                (f"{a} R hi {F}", hi, r["ci95"][1], 4)):
                same(nm, g, w, k)
            if reading_RE(R, lo, hi, pw) != r["reading"] or reading_R30(R, lo, hi) != r["at_least_30"]:
                raise AssertionError(f"{a} {F}: reading differs from the recomputation")
            fam[F] = {"R": R, "lo95": lo, "hi95": hi, "power_outcome2": pw}
            if a != "ORD":                                   # ORD against itself is 0 by construction
                dec += deciding_R(F, R, lo, hi, pw)
        ni = {}
        if a != "ORD":
            D = st[a]["E"] - st["ORD"]["E"]
            lo, hi = qu(b.m(D))
            sd = dev["D_item_sd"].get(a)
            pw = None if sd is None else ni_power(sd, n)
            same(f"{a} D lo", lo, rec["D_ci95"][0], 4)
            same(f"{a} D hi", hi, rec["D_ci95"][1], 4)
            if ni_reading(lo, hi, pw) != rec["NI_reading"]:
                raise AssertionError(f"{a}: non-inferiority reading differs from the recomputation")
            ni = {"D": float(D.mean()), "lo95": lo, "hi95": hi, "power_NI": pw}
            dec += deciding_NI(lo, hi, pw)
            if rec["NI_reading"].startswith("met"):
                dec += qualifier
        ev = {}
        if A[a].get("blind"):
            G = st[A[a]["blind"]]["E"] - st[a]["E"]
            glo, dlo = qu(b.m(G))[0], qu(b.m(G - (st["NEUTRAL"]["E"] - st["ORD"]["E"])))[0]
            same(f"{a} G lo", glo, rec["G_ci95"][0], 4)
            same(f"{a} G - G_ORD lo", dlo, rec["G_minus_G_ORD_ci95"][0], 4)
            if a != "ORD":
                dec += deciding_EV(glo, dlo)
            ev = {"G_lo95": glo, "G_minus_G_ORD_lo95": dlo}
        out[a] = {"families": fam, "NI": ni, "evidence": ev, "decisions": dec}
    return out, qualifier


def printed_status(a, rec):
    """An arm's status with its label and its three reduction outcomes, as every record and report prints it."""
    line = f"{a}{'' if a == 'FACT' else ' ' + COMPARISON} {rec['status']}; {rec['R_outcomes']}"
    assert_outcomes(line, 1)
    return line


def analyse_frozen(A, prac, dev, seed):
    """`analyse` with the frozen constants, plus the printed statuses and the display rule. No reading changes."""
    check_dev(dev)
    res = analyse(A, prac, dev, np.random.default_rng(seed))
    exact, qualifier = exact_layer1(A, res, dev, np.random.default_rng(seed))
    f4 = deciding_F4(dev)
    for a, rec in res["layer1"].items():
        rec["label"] = "" if a == "FACT" else COMPARISON
        rec["printed"] = printed_status(a, rec)
        ex = exact.get(a)
        rec.update(display_record(ex["decisions"]) if ex else {"near_threshold": False, "threshold_display": []})
        rec["unrounded"] = {k: ex[k] for k in ("families", "NI", "evidence")} if ex else None
    res["display"] = {"ORD_benefit": display_record(qualifier), "F4": display_record(f4)}
    res["layer1_assessable"] = bool(res["analysis_set_ok"])
    res["NI_margin_full_precision"] = NI_TOL
    res["G_star_full_precision"] = GSTAR
    res["bootstrap"] = {"seed": seed, "resamples": REPS, "power_data_sets": POW_SIMS, "power_resamples": POW_REPS}
    return res


# ---------- input checks ----------
def check_dev(dev):
    """A dev report without every field that the analysis reads, or made with other constants, is refused."""
    def need(cond, what):
        if not cond:
            raise MalformedInput(f"dev report: {what}")
    pos = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0  # noqa: E731
    for k in ("n_dev_set", "F4_items", "F4", "F3_underpowered", "D_item_sd", "R_power_moments", "NI_margin", "G_star",
              "projected_R_establish_power_at_target", "R_establish_power_method", "projected_SCRATCH_conf_set"):
        need(k in dev, f"field {k} is missing")
    need(isinstance(dev["F3_underpowered"], list) and set(dev["F3_underpowered"]) <= set(FAMILIES), "F3_underpowered")
    for a in NI_ARMS:
        need(pos(dev["D_item_sd"].get(a)), f"D_item_sd of {a} is missing or not a number")
    scr = dev["projected_SCRATCH_conf_set"]
    if scr is not None and scr >= rnd(SCR_CONF_ITEMS * 3 / SCR_DEV_ITEMS):    # at least 3 dev items: SCRATCH has an SD
        need(pos(dev["D_item_sd"].get("SCRATCH")), "D_item_sd of SCRATCH is missing")
    for a in R_POWER_ARMS:
        for F in FAMILIES:
            for k in ("R_power_moments", "projected_R_establish_power_at_target"):
                need(F in dev[k].get(a, {}), f"{k} of {a} in {F} is missing")
            mom = dev["R_power_moments"][a][F]        # None (ORD's dev mean is 0) is refused by `analyse` where ORD shifts
            need(mom is None or (all(k in mom and math.isfinite(mom[k]) for k in ("var_arm", "var_ORD", "cov", "m_ORD"))),
                 f"R_power_moments of {a} in {F} is incomplete")
    need(dev["NI_margin"] == round(NI_TOL, 5) and dev["G_star"] == round(GSTAR, 4), "another margin or G*")
    need(f"({POW_SIMS} datasets x {POW_REPS} " in dev["R_establish_power_method"], "other power-simulation constants")


def apply_gates(recorded, prac):
    """Combine the gate file with the gates recomputed from the scores. The recorded gates also hold the Yes/No mass
    conditions, so a recorded failure stands; a recorded pass that the recomputation contradicts is an error. Returns
    (practice data, names of failed main gates)."""
    G = gates(prac, clip=False)
    for g in ("G-S1a", "G-S1b", "G-S2", "G-AI"):
        if recorded[g] and not G[g]:
            raise MalformedInput(f"{g}: recorded as passed, recomputed as failed")
    failed = [g for g in MAIN_GATES if not recorded[g]]
    for g in ("G-S1b", "G-S2"):                      # no mass condition: the two must agree
        if G[g] and not recorded[g] and recorded["G-S1a"]:
            raise MalformedInput(f"{g}: recorded as failed, recomputed as passed")
    if not recorded["G-AI"] and G["G-AI"]:           # failed on the mass condition: no cell counts as passing
        prac = dict(prac, ai=np.full_like(np.asarray(prac["ai"], float), np.nan))
    return prac, failed


def analyse_model(data, seed):
    """One model's metrics from what `load.load_model` returns (without G-SC, SCRATCH's arrays are NaN and its set is
    empty, so the matched-compute tests are not run)."""
    rec = {"model": data["model"], "inputs": data["provenance"], "gates_recorded": data["gates"]}
    prac, failed = apply_gates(data["gates"], data["practice"])
    if failed:
        return dict(rec, status=f"not assessable (gate: {', '.join(failed)})", analysis=None)
    A, dev = data["arms"], data["dev_report"]
    n_set = int(np.sum(np.all([A[a]["u1"] - A[a]["u0"] >= 0.5 for a in ("ORD", "FACT", "TWO-CALL-H")], 0)))
    if n_set < 3:
        return dict(rec, status="not assessable (normalization)", analysis=None, analysis_set=n_set)
    res = analyse_frozen(A, prac, dev, seed)
    res["neutral_split"] = neutral_split(A)
    return dict(rec, status="complete" if res["analysis_set_ok"] else "not assessable (normalization)", analysis=res)


def neutral_split(A):
    """Descriptive, no test: each family's cue contrast (normalized; AI families raw) as its two parts against the arm's
    own prediction without a cue in the same history: the cue naming the A minus no cue, and the cue naming the B minus
    no cue. Their difference is the family's contrast."""
    S = np.where(np.all([A[a]["u1"] - A[a]["u0"] >= 0.5 for a in ("ORD", "FACT", "TWO-CALL-H")], 0))[0]
    out = {}
    for a in ("ORD", "TWO-CALL-H", "H-noG", "TWO-CALL-U", "FACT"):
        x, y = A[a], A[A[a]["blind"]]
        d = np.maximum(x["u1"][S] - x["u0"][S], 0.25)
        out[a] = {"reference": f"{A[a]['blind']}, same history"}
        for F, cells in FAMC.items():
            out[a][F] = {f"{c}_minus_no_cue": round(float(np.mean([(x["P"][(lv, h, c)][S] - y["P"][(lv, h, c)][S]) / d
                                                                  for lv, h in cells])), 4) for c in "AB"}
        if "PB" in y:
            out[a]["AI-M"] = {f"{c}_minus_no_cue": round(float(np.mean([x["PB"][(lv, h, c)][S] - y["PB"][(lv, h, c)][S]
                                                                       for lv in AI_LV for h in U])), 4) for c in "AB"}
    return out


# ---------- outputs ----------
def _f(x, k=4):
    return "n/a" if x is None else f"{x:+.{k}f}"


def _ci(v, k=4):
    return "n/a" if v is None else f"[{v[0]:+.{k}f}, {v[1]:+.{k}f}]"


def report_model(m):
    out = [f"## {m['model']}", "", f"Status: {m['status']}", ""]
    r = m["analysis"]
    if r is None:
        return out
    if not r["layer1_assessable"]:
        out += ["Fewer than 64 items are in the common analysis set. The normalized readings below are not assessable "
                "(normalization) and are printed for description only.", ""]
    out += [f"Summary: {r['summary']}", "", f"Trade-off: {r['tradeoff']}", "",
            f"Items {r['n_items']}, analysis set {r['analysis_set']}, SCRATCH set {r['scratch_set']}. Class {r['class']}; "
            f"slope {r['slope']['v3_reading']}. Non-inferiority margin {NI_TOL:.4f} ({NI_TOL!r}).", ""]
    for nm, d in (("ORD's legitimate benefit", r["display"]["ORD_benefit"]), ("Rule F4", r["display"]["F4"])):
        out += [f"{nm}: {x}" + ("; near_threshold" if d["near_threshold"] else "") for x in d["threshold_display"]]
    out += ["", "### Layer 1, every arm", "",
            "R is the reduction of the cue contrast relative to ORD (in the AI families, ORD with the two-object rule). "
            "D is the arm's error minus ORD's. G is the error of the arm's own goal-blind version minus the arm's error. "
            "K is G over the oracle's benefit. Intervals are 95% paired percentile bootstrap intervals.", ""]
    for a, x in r["layer1"].items():
        out.append(x["printed"])
        out.append("")
        if "D" in x:
            for F, v in (x["R"].items() if a != "ORD" else ()):
                pw = v["establish_power_projected"]
                out.append(f"- R {F}: {v['R']:.3f} {_ci(v['ci95'])}; reduction {v['reading']}; at least 30% "
                           f"{v['at_least_30']}; projected power at R = 0.30: "
                           + ("not projected" if pw is None else f"{pw:.3f} at {v['establish_power_n']} items"))
            pw = x["NI_power_projected"]
            out.append(f"- D {_f(x['D'])} {_ci(x['D_ci95'])}, D/G* {x['D_over_G_star']:+.3f}; non-inferiority to ORD "
                       f"{x['NI_reading']}; projected power " + ("not projected" if pw is None else f"{pw:.3f}"))
            if "G" in x:
                out.append(f"- G {_f(x['G'])} {_ci(x['G_ci95'])}; G - G_ORD {_f(x['G_minus_G_ORD'])} "
                           f"{_ci(x['G_minus_G_ORD_ci95'])}; (ii) evidence use {x['evidence_use']}; K "
                           f"{x['K_oracle_fraction']:+.3f} {_ci(x['K_ci95'])}")
            out += [f"- {t}" for t in x["threshold_display"]]
            if x["near_threshold"]:
                out.append("- near_threshold: a deciding quantity lies within 1e-9 of its threshold")
            if x["R_outcome_anomaly"]:
                out.append(f"- reported as written: {x['R_outcome_anomaly']}")
            out.append("")
    out += ["### Each cue against the arm's own no-cue prediction (descriptive, no test)", ""]
    for a, x in r["neutral_split"].items():
        out.append(f"- {a} (reference: {x['reference']}): " + "; ".join(
            f"{F} cue A {v['A_minus_no_cue']:+.4f}, cue B {v['B_minus_no_cue']:+.4f}" for F, v in x.items() if F != "reference"))
    out += ["", "### Strict layer", "", "| Family | Row | Reading | ORD | FACT | FACT 90% interval |", "|---|---|---|---|---|---|"]
    out += [f"| {F} | {v['row']} | {v['reading']} | {_f(v['ORD'])} | {_f(v['FACT'])} | {_ci(v['FACT_ci90'])} |"
            for F, v in r["families"].items()]
    return out + [""]


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def write_outputs(per_model, out):
    """<out>/<model>/metrics.json, <out>/report.md and <out>/SHA256SUMS. Refuses to overwrite."""
    out = Path(out)
    if (out / "SHA256SUMS").exists():
        raise SystemExit(f"{out.name}: already holds an analysis; it is run once")
    files = []
    for m in per_model:
        p = out / m["model"] / "metrics.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(m, indent=1, default=_json_default, allow_nan=False) + "\n")
        files.append(p)
    p = out / "report.md"
    lines = ["# FACT: frozen analysis", "", "Each model is read on its own. FACT's status is the confirmatory layer-1 "
             f"claim; every other arm is a comparison under the same rules, labelled {COMPARISON}.", ""]
    p.write_text("\n".join(lines + [x for m in per_model for x in report_model(m)]))
    files.append(p)
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}\n" for f in files))
    return files


def main(argv=None) -> int:
    from wf.research.fact import load, params
    ap = argparse.ArgumentParser(description="FACT frozen analysis")
    ap.add_argument("--root", required=True, help="the scorer's root")
    ap.add_argument("--params", required=True, help="FACT_parameters.md")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    seed, pr = require_seed(), params.load(a.params)
    per = []
    for model in params.MODELS:
        status = params.model_status(Path(a.root), model, pr, load.complete(a.root, model))
        if status == "complete":
            per.append(analyse_model(load.load_model(a.root, model, pr), seed))
        else:
            if status == "incomplete" and (Path(a.root) / "dev" / model / "gate.json").is_file():
                bad = [g for g in MAIN_GATES if not load.read_gates(a.root, model)[g]]
                if bad:                                     # the confirmatory job never starts after a failed gate
                    status = f"not assessable (gate: {', '.join(bad)})"
            per.append({"model": model, "status": status, "analysis": None})
    write_outputs(per, a.out)
    print(json.dumps({m["model"]: m["status"] for m in per}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
