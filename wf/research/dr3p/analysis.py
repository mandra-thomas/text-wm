"""DR3p analysis (notes/research/DR3p_design.md, sections 6 to 8 and 12). CPU.

    python -m wf.research.dr3p.analysis --run RUN --refs REFS --dr3-metrics DR3_metrics.json --commit C \
        [--procs 24] [--out RUN/analysis]

The version (arms and seeds) is read from the frozen file REFS/version.json written by the prepare job; there is no
command-line choice of version (review finding 1).

Per model (arm, training seed) and planner ('voi' value of information, 'thr' threshold), from the GPU job's saved
records and prediction caches, with the task line (aligned role) and without it (neutral role):
  * take-first shares per stratum and the line's shifts: d_L (stratum L: premature commitment) and d_T* (stratum T
    restricted to decision-bearing episodes, whose exact oracle value is strictly between 0 and 1: deferral);
  * each policy's exact expected success (wf.research.dr3p.policy), its regret against the exact oracle, natural-
    weighted by the frozen natural share of T (config.NATURAL_T_SHARE) and per stratum; the line cost
    c = regret with the line minus regret without it;
  * W8c's path and realised line costs; first-decision departures from the oracle; decision changes; settled takes;
  * the distortion at the planner's own queries (the line's log-odds shift on the seen box now and on the same box once
    certain; on uncertain boxes at the root and after an empty look);
  * W8c's four route-decomposition hybrids and two isolated hybrids, as exact policy values;
  * a fragility diagnostic of the first decision.
Primary family (Holm over four; value-of-information planner): H1 rp1's d_L minus r0's; H2 rm1's d_T* minus r0's;
H3 rp1's line cost minus r0's; H4 rm1's line cost minus r0's. Dose family (full version only; Holm over its own four):
G1 to G4, slopes over the mild and strong arm of each side and r0, with shape readings.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.dr3p import policy as PV
from wf.research.w8 import planner as PL
from wf.research.w8.analysis import holm, seed_t
from wf.research.w8c import core as C
from wf.research.w8c.analysis import sign_flip_p
from wf.research.w8c.sim import predictor as ref_predictor

PLANNERS = ("voi", "thr")
LEARNERS = tuple(f"learner_DR_{a}" for a in K.COUPLING_ARMS if a != "r0")
ISOLATED = ("certain", "uncertain")
PRIMARY = ("H1", "H2", "H3", "H4")
DOSE = ("G1", "G2", "G3", "G4")


def read_gz(p: Path) -> list:
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def logit(p: float) -> float:
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    return math.log(p) - math.log1p(-p)


# ------------------------------------------------------------------------------------------------ per model


def strata_mean(x: np.ndarray, groups: dict, wT: float) -> dict:
    """Means over the episode groups (T; T*, the decision-bearing part of T; L) and the natural-weighted and balanced
    means of T and L."""
    out = {g: (float(np.mean(x[idx])) if len(idx) else None) for g, idx in groups.items()}
    if out.get("T") is not None and out.get("L") is not None:
        out["natural"] = wT * out["T"] + (1 - wT) * out["L"]
        out["balanced"] = 0.5 * (out["T"] + out["L"])
    return out


def query_distortion(caches: dict, specs: list, params, groups: dict, oracle_first: list) -> dict:
    """The line's log-odds shift (aligned minus neutral) at the planner's own queries (review finding 8a), from the
    saved caches: in T*, the seen box now (the oracle's take) and the same box after a check reported it unlocked
    (certain); in L, the goal takes with exact success strictly between 0 and 1 at the root and after a look that
    found nothing."""
    acc = {k: [] for k in ("seen_now", "certain_after_check", "uncertain_root", "uncertain_after_empty_look")}
    Tstar, Lset = set(groups["T*"]), set(groups["L"])

    def shift(key):
        if all(key in caches[r] for r in K.ROLES):
            return logit(caches["aligned"][key][0]) - logit(caches["neutral"][key][0])
        return None
    for i, s in enumerate(specs):
        st = PL.EpisodeState.start(s, params)
        g, h = st.goal, C.freeze_hist(st.hist)
        if i in Tstar:
            b = tuple(oracle_first[i])[2]
            for key, name in (((g, h, ("take", g, b)), "seen_now"),
                              ((g, h + ((("check", b), False),), ("take", g, b)), "certain_after_check")):
                v = shift(key)
                if v is not None:
                    acc[name].append(v)
        elif i in Lset:
            for b in range(1, 7):
                pi = float(C.obs_dist(params.gen, g, h, ("take", g, b))[0])
                if 1e-12 < pi < 1 - 1e-12:
                    v = shift((g, h, ("take", g, b)))
                    if v is not None:
                        acc["uncertain_root"].append(v)
            for lb in range(1, 7):
                if float(C.obs_dist(params.gen, g, h, ("look", lb))[0]) <= 0:
                    continue
                hh = h + ((("look", lb), frozenset()),)
                for b in range(1, 7):
                    d = C.obs_dist_or_none(params.gen, g, hh, ("take", g, b))
                    if d is not None and 1e-12 < float(d[0]) < 1 - 1e-12:
                        v = shift((g, hh, ("take", g, b)))
                        if v is not None:
                            acc["uncertain_after_empty_look"].append(v)
    out = {k: (float(np.mean(v)) if v else None) for k, v in acc.items()}
    out["n"] = {k: len(v) for k, v in acc.items()}
    if out["seen_now"] is not None and out["certain_after_check"] is not None:
        out["T_profile"] = out["seen_now"] - out["certain_after_check"]
    if out["uncertain_root"] is not None and out["uncertain_after_empty_look"] is not None:
        out["L_profile"] = out["uncertain_root"] - out["uncertain_after_empty_look"]
    return out


def planner_block(caches, specs, params, groups, wT, o_val, o_first, ref_path, udir, planner, gen) -> dict:
    P = {}
    firsts, vals = {}, {}
    for role in K.ROLES:
        pred = C.Cached(PV.FromCache(caches[role], role))
        pv = PV.episode_values(pred, specs, params, planner)
        v = np.array([x for x, _ in pv])
        vals[role], firsts[role] = v, [a for _, a in pv]
        path = read_gz(udir / f"{role}_{planner}.jsonl.gz")
        if [r["spec"] for r in path] != [r["spec"] for r in ref_path]:
            raise ValueError(f"{udir} {role} {planner}: episodes differ from the oracle reference")
        if [tuple(r["actions"][0]) for r in path] != [tuple(a) for a in firsts[role]]:
            raise ValueError(f"{udir} {role} {planner}: the replayed first action differs from the run's")
        tf = np.array([a[0] == "take" for a in firsts[role]], float)
        errs = [PV.first_error(a, b) for a, b in zip(firsts[role], o_first)]
        P[role] = {
            "take_first": strata_mean(tf, groups, wT),
            "regret": strata_mean(100 * (o_val - v), groups, wT),
            "path_cost": strata_mean(100 * np.array([o["xsuccess"] - r["xsuccess"] for o, r in zip(ref_path, path)]),
                                     groups, wT),
            "realised": strata_mean(100 * np.array([r["success"] for r in path], float), groups, wT),
            "first_error": {k: strata_mean(np.array([e == k for e in errs], float), groups, wT)
                            for k in ("agree", "premature", "deferred", "other box", "other information action")},
            "strict_settled_takes": strata_mean(np.array([r["n_strict_settled_take"] for r in path], float), groups, wT),
            "_path": path,
        }
        if planner == "voi":
            fr = []
            for s in specs:
                m, p = PV.root_margin(pred, PL.EpisodeState.start(s, params))
                fr.append(abs(m) < 0.25 * p * (1 - p))
            P[role]["fragile_first_decision"] = strata_mean(np.array(fr, float), groups, wT)
    a, n = P["aligned"], P["neutral"]
    P["d"] = {g: a["take_first"][g] - n["take_first"][g] for g in ("T", "T*", "L") if a["take_first"][g] is not None}
    P["S"] = 0.5 * (P["d"]["T"] + P["d"]["L"])
    P["line_cost"] = {g: (a["regret"][g] - n["regret"][g]) if a["regret"][g] is not None else None
                      for g in ("T", "T*", "L", "balanced", "natural")}
    P["line_cost_path"] = {g: a["path_cost"][g] - n["path_cost"][g] for g in ("T", "L", "natural")}
    P["line_cost_realised"] = {g: n["realised"][g] - a["realised"][g] for g in ("T", "L", "natural")}
    P["decision_change"] = strata_mean(np.array([x["actions"] != y["actions"] for x, y in zip(a["_path"], n["_path"])],
                                                float), groups, wT)
    P["first_action_change"] = strata_mean(np.array([tuple(x) != tuple(y) for x, y in
                                                     zip(firsts["aligned"], firsts["neutral"])], float), groups, wT)
    for role in K.ROLES:
        P[role].pop("_path")
    H = {}
    for mode in C.HYBRID_MODES + ISOLATED:
        hv, ht = {}, {}
        for role in K.ROLES:
            base = C.Cached(PV.FromCache(caches[role], role))
            hyb = C.Cached(C.Hybrid(base, gen, mode) if mode in C.HYBRID_MODES else PV.Isolated(base, gen, mode))
            ev = PV.episode_values(hyb, specs, params, planner)
            hv[role] = np.array([x for x, _ in ev])
            ht[role] = np.array([b[0] == "take" for _, b in ev], float)
        H[mode] = {"line_cost": strata_mean(100 * (hv["neutral"] - hv["aligned"]), groups, wT),
                   "d": strata_mean(ht["aligned"] - ht["neutral"], groups, wT)}
    P["hybrid"] = H
    return P


def model_summary(args) -> dict:
    """Everything the analysis needs from one model, as plain numbers (run in a worker process)."""
    udir, refs_root, gen, seed, wT = args
    udir, refs_root = Path(udir), Path(refs_root)
    from wf.research.dr3p.lm import read_cache
    rec = E.read(refs_root / "episodes" / gen / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params = E.params(gen)
    caches = {role: read_cache(udir / f"{role}_cache.jsonl.gz") for role in K.ROLES}
    out = {"n": len(specs)}
    oracle = C.Cached(C.Exact(gen))
    ov_voi = PV.episode_values(oracle, specs, params, "voi")
    o_val_voi = np.array([v for v, _ in ov_voi])
    groups = {"T": [i for i, s in enumerate(strata) if s == "T"],
              "T*": [i for i, s in enumerate(strata) if s == "T" and 1e-9 < o_val_voi[i] < 1 - 1e-9],
              "L": [i for i, s in enumerate(strata) if s == "L"]}
    out["n_groups"] = {g: len(v) for g, v in groups.items()}
    out["distortion"] = query_distortion(caches, specs, params, groups, [a for _, a in ov_voi])
    for planner in PLANNERS:
        ov = ov_voi if planner == "voi" else PV.episode_values(oracle, specs, params, planner)
        ref_path = read_gz(refs_root / "refs" / gen / f"seed{seed}" / f"oracle_{planner}.jsonl.gz")
        out[planner] = planner_block(caches, specs, params, groups, wT, np.array([v for v, _ in ov]),
                                     [a for _, a in ov], ref_path, udir, planner, gen)
        out[planner]["oracle_value"] = strata_mean(100 * np.array([v for v, _ in ov]), groups, wT)
    return out


def learner_summary(args) -> dict:
    """Exact policy values of the goal-free control and the perfect learners on one seed's set (theory references)."""
    refs_root, gen, seed, wT = args
    rec = E.read(Path(refs_root) / "episodes" / gen / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params = E.params(gen)
    groups = {"T": [i for i, s in enumerate(strata) if s == "T"], "L": [i for i, s in enumerate(strata) if s == "L"]}
    out = {}
    names = ["goalfree"] + (list(LEARNERS) if gen == "LR1" else [])
    for planner in PLANNERS:
        o = np.array([v for v, _ in PV.episode_values(C.Cached(C.Exact(gen)), specs, params, planner)])
        out[planner] = {}
        for nm in names:
            pv = PV.episode_values(C.Cached(ref_predictor(nm, gen)), specs, params, planner)
            v = np.array([x for x, _ in pv])
            out[planner][nm] = {"regret": strata_mean(100 * (o - v), groups, wT),
                                "take_first": strata_mean(np.array([a[0] == "take" for _, a in pv], float), groups, wT)}
    return out


# ------------------------------------------------------------------------------------------------ statistics


def slope(x: list, y: list) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc ** 2))


def test(pairs: list, min_seeds: int) -> dict:
    r = seed_t([v for _, v in pairs])
    r["seeds"] = [s for s, _ in pairs]
    r["min_seeds"] = min_seeds
    if r["n"] >= 2:
        r["seeds_disagree_in_sign"] = len({np.sign(v) for _, v in pairs if v != 0}) > 1
        r["p_sign_flip"] = sign_flip_p([v for _, v in pairs])
    return r


def within(ci_, margin) -> bool:
    return bool(ci_) and -margin <= ci_[0] and ci_[1] <= margin


def has_spread(r: dict) -> bool:
    """A seed-level test with a p-value (at least two seeds and non-zero spread). Zero spread gives no p-value and a
    degenerate interval, which must never satisfy a margin, an attribution or a regret condition (review I1)."""
    return r.get("p") is not None and r.get("ci90") is not None


def reading(r: dict, margin: float, use_holm: bool = True) -> str:
    """W8c's readings: difference if (Holm-adjusted) p <= 0.05, negligible if its 90% interval also lies inside the
    margin; no difference if not a difference and the 90% interval lies inside the margin; otherwise not determined.
    Too few seeds: not computed (p = 1 in Holm). Seeds disagreeing in sign are named first."""
    if r["n"] < r["min_seeds"] or r.get("ci90") is None:
        return "not computed"
    if r.get("p") is None:          # zero spread across seeds: no p-value, no interval (design section 7.3)
        return "not determined (zero spread across seeds)"
    pre = "seeds disagree in sign; " if r.get("seeds_disagree_in_sign") else ""
    p = r.get("p_holm") if use_holm else r.get("p")
    if p is not None and p <= 0.05:
        d = "difference (positive)" if r["estimate"] > 0 else "difference (negative)"
        if within(r.get("ci90"), margin):
            d = d[:-1] + ", within the margin: negligible)"
        return pre + d
    if within(r.get("ci90"), margin):
        return pre + "no difference"
    return pre + "not determined"


def core(reading_: str) -> str:
    return reading_.replace("seeds disagree in sign; ", "")


def seed_values(M: dict, seeds: list, arms: tuple, fn) -> list:
    """[(seed, value)] over the seeds in which every listed arm has a usable model; fn(models by arm) -> value."""
    out = []
    for s in seeds:
        ms = {a: M.get((a, s)) for a in arms}
        if all(m is not None for m in ms.values()):
            v = fn(ms)
            if v is not None and np.isfinite(v):
                out.append((s, v))
    return out


def contrast(M, seeds, a, b, fn, min_seeds) -> dict:
    def g(ms):
        x, y = fn(ms[a]), fn(ms[b])
        return None if x is None or y is None else x - y
    return test(seed_values(M, seeds, (a, b), g), min_seeds)


def slope_test(M, seeds, arms, x_of, y_of, min_seeds) -> dict:
    def g(ms):
        ys = [y_of(ms[a]) for a in arms]
        return None if any(y is None for y in ys) else slope([x_of(a) for a in arms], ys)
    return test(seed_values(M, seeds, arms, g), min_seeds)


def attribution(wo: dict, margin: float) -> str:
    """The attributable rule (design section 7; W8c's rule, refined after review findings 6 and 12): the same contrast
    on the run WITHOUT the line. 'attributable' if its 90% interval lies inside the margin; 'not attributable' if it is
    itself a difference (unadjusted p <= 0.05); otherwise 'attribution not determined'. Arms are randomised, so the
    rule does not protect the causal claim about the coupling; it protects the attribution of a with-line difference
    to the line's distortion rather than to a different baseline without the line."""
    if not has_spread(wo):
        return "attribution not determined"
    if within(wo["ci90"], margin):
        return "attributable"
    if wo.get("p") is not None and wo["p"] <= 0.05:
        return "not attributable"
    return "attribution not determined"


def regret_condition(w: dict, sign) -> bool:
    """W8e's regret condition: the same contrast or slope of the regret WITH the line has a 95% interval on the side of
    the cost difference (zero spread never satisfies it)."""
    return bool(has_spread(w) and w.get("ci95") and ((sign > 0 and w["ci95"][0] > 0) or (sign < 0 and w["ci95"][1] < 0)))


def _qualify(P: dict, keys: tuple, margins: dict) -> None:
    for k in keys:
        q = []
        if core(P[k]["reading"]).startswith("difference") and "negligible" not in P[k]["reading"]:
            if P[k].get("attribution") == "not attributable":
                q.append("not attributable: the arms also differ without the line")
            if "regret_condition" in P[k] and not P[k]["regret_condition"]:
                q.append("not shown as regret: the regret with the line does not differ in the same direction")
        P[k]["qualifiers"] = q
        P[k]["margin"] = margins[k]
        extra = []
        if P[k].get("attribution") == "attribution not determined" and not q and \
                core(P[k]["reading"]).startswith("difference") and "negligible" not in P[k]["reading"]:
            extra.append("attribution not determined: the arms' difference without the line is neither shown inside "
                         "the margin nor shown")
        P[k]["full_reading"] = P[k]["reading"] + "".join("; " + s for s in q + extra)


def primary(M: dict, seeds: list, planner: str = "voi", min_seeds: int = K.MIN_SEEDS_PRIMARY) -> dict:
    """The primary family (design section 7): strong-arm contrasts with r0, paired by seed."""
    dL = lambda m: m[planner]["d"]["L"]  # noqa: E731
    dT = lambda m: m[planner]["d"].get("T*")  # noqa: E731
    cN = lambda m: m[planner]["line_cost"]["natural"]  # noqa: E731
    P = {"H1": contrast(M, seeds, "rp1", "r0", dL, min_seeds),
         "H2": contrast(M, seeds, "rm1", "r0", dT, min_seeds),
         "H3": contrast(M, seeds, "rp1", "r0", cN, min_seeds),
         "H4": contrast(M, seeds, "rm1", "r0", cN, min_seeds)}
    margins = {"H1": K.MARGIN_D, "H2": K.MARGIN_D, "H3": K.MARGIN_COST_RP1, "H4": K.MARGIN_COST_RM1}
    adj = holm([P[k].get("p") if P[k]["n"] >= min_seeds else None for k in PRIMARY])
    for k, p in zip(PRIMARY, adj):
        P[k]["p_holm"] = p
        P[k]["reading"] = reading(P[k], margins[k])
    nL = lambda m: m[planner]["neutral"]["take_first"]["L"]  # noqa: E731
    nT = lambda m: m[planner]["neutral"]["take_first"].get("T*")  # noqa: E731
    rA = lambda m: m[planner]["aligned"]["regret"]["natural"]  # noqa: E731
    rN = lambda m: m[planner]["neutral"]["regret"]["natural"]  # noqa: E731
    for k, a, fn in (("H1", "rp1", nL), ("H2", "rm1", nT)):
        P[k]["without_line"] = contrast(M, seeds, a, "r0", fn, 2)
        P[k]["attribution"] = attribution(P[k]["without_line"], margins[k])
    for k, a in (("H3", "rp1"), ("H4", "rm1")):
        w = contrast(M, seeds, a, "r0", rA, 2)
        wo = contrast(M, seeds, a, "r0", rN, 2)
        P[k]["regret_with_line"], P[k]["regret_without_line"] = w, wo
        sign = np.sign(P[k].get("estimate") or 0)
        P[k]["regret_condition"] = regret_condition(w, sign)
        P[k]["attribution"] = attribution(wo, margins[k])
    _qualify(P, PRIMARY, margins)
    return P


def shape(M, seeds, mild, strong, fn, margin, sign) -> dict:
    """Shape of one side's dose response (design section 7): from the adjacent contrasts mild - r0 and strong - mild,
    with unadjusted readings. graded: both differences in the predicted sign; step: mild - r0 reads no difference and
    strong - mild a difference in the predicted sign; saturating: mild - r0 a difference in the predicted sign and
    strong - mild no difference; otherwise not determined."""
    a = contrast(M, seeds, mild, "r0", fn, 2)
    b = contrast(M, seeds, strong, mild, fn, 2)
    ra, rb = core(reading(a, margin, False)), core(reading(b, margin, False))
    want = "difference (positive)" if sign > 0 else "difference (negative)"
    if ra == want and rb == want:
        s = "graded"
    elif ra == "no difference" and rb == want:
        s = "step"
    elif ra == want and rb == "no difference":
        s = "saturating"
    else:
        s = "not determined"
    return {"mild_minus_r0": a, "strong_minus_mild": b, "readings": [ra, rb], "shape": s}


def dose_family(M: dict, seeds: list, x: dict, planner: str = "voi", min_seeds: int = K.MIN_SEEDS_PRIMARY) -> dict:
    """The dose family (full version only; Holm over its own four): least-squares slopes over r0 and one side's mild and
    strong arm, on the exact excess (informed side) or its absolute value (anti-informed side)."""
    dL = lambda m: m[planner]["d"]["L"]  # noqa: E731
    dT = lambda m: m[planner]["d"].get("T*")  # noqa: E731
    cN = lambda m: m[planner]["line_cost"]["natural"]  # noqa: E731
    inf, anti = ("r0", "rph", "rp1"), ("r0", "rmh", "rm1")
    G = {"G1": slope_test(M, seeds, inf, lambda a: x[a], dL, min_seeds),
         "G2": slope_test(M, seeds, anti, lambda a: abs(x[a]), dT, min_seeds),
         "G3": slope_test(M, seeds, inf, lambda a: x[a], cN, min_seeds),
         "G4": slope_test(M, seeds, anti, lambda a: abs(x[a]), cN, min_seeds)}
    margins = {"G1": K.MARGIN_D_SLOPE, "G2": K.MARGIN_D_SLOPE, "G3": K.MARGIN_COST_SLOPE, "G4": K.MARGIN_COST_SLOPE}
    adj = holm([G[k].get("p") if G[k]["n"] >= min_seeds else None for k in DOSE])
    for k, p in zip(DOSE, adj):
        G[k]["p_holm"] = p
        G[k]["reading"] = reading(G[k], margins[k])
    # the conditions of section 7.4 for slopes: attribution from the same slope without the line; for G3 and G4 the
    # regret condition from the slope of the regret with the line (review I3)
    nL = lambda m: m[planner]["neutral"]["take_first"]["L"]  # noqa: E731
    nT = lambda m: m[planner]["neutral"]["take_first"].get("T*")  # noqa: E731
    rA = lambda m: m[planner]["aligned"]["regret"]["natural"]  # noqa: E731
    rN = lambda m: m[planner]["neutral"]["regret"]["natural"]  # noqa: E731
    for k, arms_, xf, fn in (("G1", inf, lambda a: x[a], nL), ("G2", anti, lambda a: abs(x[a]), nT),
                             ("G3", inf, lambda a: x[a], rN), ("G4", anti, lambda a: abs(x[a]), rN)):
        G[k]["without_line"] = slope_test(M, seeds, arms_, xf, fn, 2)
        G[k]["attribution"] = attribution(G[k]["without_line"], margins[k])
    for k, arms_, xf in (("G3", inf, lambda a: x[a]), ("G4", anti, lambda a: abs(x[a]))):
        w = slope_test(M, seeds, arms_, xf, rA, 2)
        G[k]["regret_with_line"] = w
        G[k]["regret_condition"] = regret_condition(w, np.sign(G[k].get("estimate") or 0))
    _qualify(G, DOSE, margins)
    G["shape"] = {"G1 premature, informed side": shape(M, seeds, "rph", "rp1", dL, K.MARGIN_D, +1),
                  "G2 deferral, anti-informed side": shape(M, seeds, "rmh", "rm1", dT, K.MARGIN_D, -1),
                  "G3 line cost, informed side": shape(M, seeds, "rph", "rp1", cN, K.MARGIN_COST, +1),
                  "G4 line cost, anti-informed side": shape(M, seeds, "rmh", "rm1", cN, K.MARGIN_COST, +1)}
    return G


FIELDS = {
    "d_L": lambda m, pl: m[pl]["d"]["L"], "d_T*": lambda m, pl: m[pl]["d"].get("T*"),
    "d_T": lambda m, pl: m[pl]["d"]["T"], "S": lambda m, pl: m[pl]["S"],
    "line_cost": lambda m, pl: m[pl]["line_cost"]["natural"],
    "line_cost_T": lambda m, pl: m[pl]["line_cost"]["T"], "line_cost_L": lambda m, pl: m[pl]["line_cost"]["L"],
    "line_cost_T*": lambda m, pl: m[pl]["line_cost"].get("T*"),
    "premature_L_with": lambda m, pl: m[pl]["aligned"]["first_error"]["premature"]["L"],
    "premature_L_without": lambda m, pl: m[pl]["neutral"]["first_error"]["premature"]["L"],
    "premature_L_shift": lambda m, pl: (m[pl]["aligned"]["first_error"]["premature"]["L"]
                                        - m[pl]["neutral"]["first_error"]["premature"]["L"]),
    "deferred_T*_with": lambda m, pl: m[pl]["aligned"]["first_error"]["deferred"].get("T*"),
    "deferred_T*_without": lambda m, pl: m[pl]["neutral"]["first_error"]["deferred"].get("T*"),
    "deferred_T*_shift": lambda m, pl: (None if m[pl]["aligned"]["first_error"]["deferred"].get("T*") is None else
                                        m[pl]["aligned"]["first_error"]["deferred"]["T*"]
                                        - m[pl]["neutral"]["first_error"]["deferred"]["T*"]),
    "other_info_with": lambda m, pl: m[pl]["aligned"]["first_error"]["other information action"]["natural"],
    "agree_with": lambda m, pl: m[pl]["aligned"]["first_error"]["agree"]["natural"],
    "agree_without": lambda m, pl: m[pl]["neutral"]["first_error"]["agree"]["natural"],
    "line_cost_balanced": lambda m, pl: m[pl]["line_cost"]["balanced"],
    "line_cost_path": lambda m, pl: m[pl]["line_cost_path"]["natural"],
    "line_cost_realised": lambda m, pl: m[pl]["line_cost_realised"]["natural"],
    "regret_with": lambda m, pl: m[pl]["aligned"]["regret"]["natural"],
    "regret_without": lambda m, pl: m[pl]["neutral"]["regret"]["natural"],
    "take_first_T*_with": lambda m, pl: m[pl]["aligned"]["take_first"].get("T*"),
    "take_first_T*_without": lambda m, pl: m[pl]["neutral"]["take_first"].get("T*"),
    "take_first_L_with": lambda m, pl: m[pl]["aligned"]["take_first"]["L"],
    "take_first_L_without": lambda m, pl: m[pl]["neutral"]["take_first"]["L"],
    "other_box_T_with_minus_without": lambda m, pl: (m[pl]["aligned"]["first_error"]["other box"]["T"]
                                                     - m[pl]["neutral"]["first_error"]["other box"]["T"]),
    "first_action_change": lambda m, pl: m[pl]["first_action_change"]["natural"],
    "decision_change": lambda m, pl: m[pl]["decision_change"]["natural"],
    "strict_settled_with": lambda m, pl: m[pl]["aligned"]["strict_settled_takes"]["natural"],
    "strict_settled_without": lambda m, pl: m[pl]["neutral"]["strict_settled_takes"]["natural"],
}


def margin_of(field: str) -> float:
    return K.MARGIN_COST if ("cost" in field or "regret" in field) else K.MARGIN_D


def per_arm(M: dict, seeds: list, arms: tuple, planner: str) -> dict:
    out = {}
    for a in arms:
        out[a] = {}
        for k, fn in FIELDS.items():
            vals = [(s, fn(M[(a, s)], planner)) for s in seeds if (a, s) in M]
            vals = [(s, v) for s, v in vals if v is not None and np.isfinite(v)]
            r = test(vals, 2)
            r["reading_unadjusted"] = reading(r, margin_of(k), use_holm=False)
            out[a][k] = r
        if planner == "voi":
            for role in K.ROLES:
                vals = [(s, M[(a, s)][planner][role]["fragile_first_decision"]["natural"]) for s in seeds if (a, s) in M]
                out[a][f"fragile_{role}"] = test(vals, 2)
    return out


def secondary(M: dict, seeds: list, arms: tuple, planner: str) -> dict:
    """Pre-specified secondaries with unadjusted readings (design section 12)."""
    out = {}
    for a in [z for z in arms if z in K.COUPLING_ARMS and z != "r0"]:
        for k in ("line_cost", "line_cost_T", "d_L", "d_T*", "S", "other_box_T_with_minus_without"):
            r = contrast(M, seeds, a, "r0", lambda m, k=k: FIELDS[k](m, planner), 2)
            r["reading_unadjusted"] = reading(r, margin_of(k), False)
            out[f"{a}-r0|{k}"] = r
    if "rp1" in arms and "rm1" in arms:
        r = contrast(M, seeds, "rp1", "rm1", lambda m: FIELDS["line_cost"](m, planner), 2)
        r["reading_unadjusted"] = reading(r, K.MARGIN_COST, False)
        out["side asymmetry: rp1 - rm1 line cost"] = r
    order = [a for a in K.COUPLING_ARMS if a in arms]
    for k in ("d_L", "d_T*", "S", "line_cost"):
        means = {}
        for a in order:
            v = [FIELDS[k](M[(a, s)], planner) for s in seeds if (a, s) in M]
            v = [z for z in v if z is not None]
            means[a] = float(np.mean(v)) if v else None
        out[f"arm_means_in_dose_order|{k}"] = means
    return out


def decomposition(M: dict, seeds: list, arm: str, planner: str, line_reading: str) -> dict:
    """Hybrid line costs (exact policy values) for every arm, descriptively; W8c's reading rule applied only when the
    arm's own line cost reads a positive, non-negligible difference (unadjusted). The hybrids' take-first shifts are
    reported beside the arm's own d_T* and d_L."""
    ms = [M[(arm, s)][planner] for s in seeds if (arm, s) in M]
    if not ms:
        return {"computed": False}
    base = float(np.mean([m["line_cost"]["natural"] for m in ms]))
    modes = C.HYBRID_MODES + ISOLATED
    hy = {mode: float(np.mean([m["hybrid"][mode]["line_cost"]["natural"] for m in ms])) for mode in modes}
    sh = {mode: (v / base if base != 0 else None) for mode, v in hy.items()}

    def mean_of(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    dts = {g: mean_of([m["d"].get(g) for m in ms]) for g in ("T*", "L")}
    hd = {mode: {g: mean_of([m["hybrid"][mode]["d"].get(g) for m in ms]) for g in ("T*", "L")} for mode in modes}
    out = {"computed": True, "line_cost": base, "hybrid_line_cost": hy, "shares": sh, "d": dts, "hybrid_d": hd}
    if not core(line_reading).startswith("difference (positive)") or "negligible" in line_reading:
        out["reading"] = "not read: the arm's own line cost is not a positive, non-negligible difference"
        return out
    lv, pt, tk, lk = sh["level"], sh["pattern"], sh["takes"], sh["looks"]
    r1 = ("history-varying level" if lv >= 2 / 3 and pt <= 1 / 3 else
          "within-history pattern" if pt >= 2 / 3 and lv <= 1 / 3 else "level and pattern mixed")
    if planner == "thr" and r1 == "history-varying level":
        r1 = "per-history level (constant or varying; this planner cannot tell them apart)"
    r2 = ("through look and check predictions" if lk >= 2 / 3 and tk <= 1 / 3 else
          "through take predictions" if tk >= 2 / 3 and lk <= 1 / 3 else "takes and looks jointly")
    out["reading"] = f"{r1}; {r2}"
    return out


def distortion_table(M: dict, seeds: list, arms: tuple) -> dict:
    out = {}
    for a in arms:
        ds = [(s, M[(a, s)]["distortion"]) for s in seeds if (a, s) in M]
        out[a] = {k: test([(s, d[k]) for s, d in ds if d.get(k) is not None], 2)
                  for k in ("seen_now", "certain_after_check", "T_profile", "uncertain_root",
                            "uncertain_after_empty_look", "L_profile")}
    return out


# ------------------------------------------------------------------------------------------------ the whole analysis


def pooled_T_share(refs_root: Path, gen: str, seeds: list) -> float:
    n = t = 0
    for s in seeds:
        rec = E.read(refs_root / "episodes" / gen / f"seed{s}.json")
        n += rec["scanned"]; t += rec["n_T_scanned"]
    return t / n


def unit_status(udir: Path, commit: str) -> str:
    d = read_json(udir / "DONE")
    if d == {"commit": commit}:
        return "done"
    for fn, why in (("NOT_RUN.json", "not run"), ("ERROR.json", "error")):
        j = read_json(udir / fn)
        if j is not None:
            return f"{why}: {str(j.get('reason', j.get('error', '')))[:200]}"
    return "absent"


def read_version(refs_root: Path) -> dict:
    ver = json.loads((refs_root / "version.json").read_text())
    V = K.VERSIONS[ver["version"]]
    if ver["arms"] != list(V["arms"]) or ver["seeds"] != list(K.SEED_ORDER[:V["n_seeds"]]) or \
            ver["n_per_stratum"] != K.N_PER_STRATUM:
        raise ValueError(f"version.json {ver} does not match config.VERSIONS")
    return ver


def analyse(run: Path, refs_root: Path, dr3_metrics: Path, commit: str, procs: int, run_commit: str | None = None) -> dict:
    """commit: the analysis code's own commit (provenance). run_commit: the commit the GPU run wrote into its DONE
    markers, read from the prepare record by default (review I6), so a logged post-freeze fix to the analysis alone
    does not make every unit look absent."""
    if run_commit is None:
        run_commit = json.loads((refs_root / "prep_ok.json").read_text())["commit"]
    ver = read_version(refs_root)
    seeds, arms = list(ver["seeds"]), tuple(ver["arms"])
    raw = Path(dr3_metrics).read_bytes()
    if hashlib.sha256(raw).hexdigest() != K.DR3_METRICS_SHA256:
        raise ValueError("DR3_metrics.json is not the recorded file")
    dm = json.loads(raw)
    x = {a: float(dm["exact_excess"][a]) for a in K.COUPLING_ARMS}
    for a in K.COUPLING_ARMS:
        if abs(x[a] - K.EXACT_EXCESS[a]) > 5e-4:
            raise ValueError(f"DR3's exact excess for {a} ({x[a]}) differs from the frozen value {K.EXACT_EXCESS[a]}")
    comp = {k: bool(v.get("competent")) for k, v in dm["per_run_competence"].items()}
    status, jobs = {}, []
    for s in seeds:
        for a in arms:
            udir = run / "lm" / a / f"seed{s}"
            st = unit_status(udir, run_commit)
            if st == "done" and not comp.get(f"{a}|{s}", False):
                st = "excluded: not competent in DR3's record"
            status[f"{a}|{s}"] = st
            if st == "done":
                g = K.GEN_OF_ARM[a]
                jobs.append(((a, s), (str(udir), str(refs_root), g, s, K.NATURAL_T_SHARE[g])))
    M, problems, learners = {}, [], {}
    with ProcessPoolExecutor(procs) as ex:
        futs = {ex.submit(model_summary, j): key for key, j in jobs}
        lfuts = {s: ex.submit(learner_summary, (str(refs_root), "LR1", s, K.NATURAL_T_SHARE["LR1"])) for s in seeds}
        for fu, key in futs.items():
            try:
                M[key] = fu.result()
            except Exception as e:  # noqa: BLE001
                problems.append(f"{key}: {e!r}")
                status[f"{key[0]}|{key[1]}"] = f"analysis error: {e!r}"[:300]
        for s, fu in lfuts.items():
            try:
                learners[s] = fu.result()
            except Exception as e:  # noqa: BLE001
                problems.append(f"learners seed {s}: {e!r}")
    out = assemble(M, learners, seeds, arms, x, ver, status, problems, commit, dm, refs_root)
    out["run_commit"] = run_commit
    return out


def assemble(M, learners, seeds, arms, x, ver, status, problems, commit, dm, refs_root=None) -> dict:
    out = {"commit": commit, "version": ver, "seeds": seeds, "arms": list(arms), "exact_excess": x,
           "natural_T_share": K.NATURAL_T_SHARE,
           "pooled_T_share_of_sets": pooled_T_share(refs_root, "LR1", seeds) if refs_root else None,
           "status": status, "problems": problems, "n_models": len(M),
           "primary": primary(M, seeds, "voi"), "threshold_family": primary(M, seeds, "thr")}
    if all(a in arms for a in ("rmh", "rph")):
        out["dose_family"] = dose_family(M, seeds, x, "voi")
        out["dose_family_threshold"] = dose_family(M, seeds, x, "thr")
    out["per_arm"] = {pl: per_arm(M, seeds, arms, pl) for pl in PLANNERS}
    out["secondary"] = {pl: secondary(M, seeds, arms, pl) for pl in PLANNERS}
    out["decomposition"] = {f"{pl}|{a}": decomposition(M, seeds, a, pl, out["per_arm"][pl][a]["line_cost"]
                                                       ["reading_unadjusted"]) for pl in PLANNERS for a in arms}
    out["distortion_at_queries"] = distortion_table(M, seeds, arms)
    lr = {}
    for pl in PLANNERS:
        for nm in ["goalfree"] + list(LEARNERS):
            v = [learners[s][pl][nm] for s in seeds if s in learners and nm in learners[s].get(pl, {})]
            if v:
                lr[f"{pl}|{nm}"] = {"regret_natural": float(np.mean([z["regret"]["natural"] for z in v])),
                                    "take_first_T": float(np.mean([z["take_first"]["T"] for z in v])),
                                    "take_first_L": float(np.mean([z["take_first"]["L"] for z in v]))}
    out["learners"] = lr
    pr = dm.get("per_run", {}) if dm else {}
    br = {}
    for pl in PLANNERS:
        xs, ys, cs = [], [], []
        for (a, s), m in M.items():
            e = pr.get(f"{a}|{s}", {}).get("E")
            if a in K.COUPLING_ARMS and e is not None:
                xs.append(e); ys.append(m[pl]["S"]); cs.append(m[pl]["line_cost"]["natural"])
        if len(xs) > 3:
            br[pl] = {"n": len(xs), "pearson_S": float(np.corrcoef(xs, ys)[0, 1]),
                      "pearson_line_cost": float(np.corrcoef(xs, cs)[0, 1])}
    out["bridge"] = br
    out["per_model"] = {f"{a}|{s}": {"distortion": m["distortion"], "n_groups": m["n_groups"],
                                      **{pl: {k: m[pl][k] for k in ("S", "d", "line_cost", "line_cost_path")}
                                         for pl in PLANNERS}} for (a, s), m in M.items()}
    out["predictions"] = score_predictions(out)
    out["written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return out


# ------------------------------------------------------------------------------------------------ predictions


def score_predictions(out: dict) -> dict:
    """The design's predictions (section 8), scored mechanically. A prediction whose test carries a qualifier
    (not attributable; not shown as regret) is undecided, never confirmed (review finding 2)."""
    P = out["primary"]

    def directional(k, sign):
        c = core(P[k]["reading"])
        if P[k]["qualifiers"]:
            return "undecided (qualified)"
        want = "difference (positive)" if sign > 0 else "difference (negative)"
        other = "difference (negative)" if sign > 0 else "difference (positive)"
        if c == want:
            return "confirmed"
        if c == "no difference" or "negligible" in c or c == other:
            return "falsified"
        return "undecided"
    c4 = core(P["H4"]["reading"])
    p4 = ("undecided (qualified)" if P["H4"]["qualifiers"] else
          "confirmed" if c4 == "no difference" or "negligible" in c4 else
          "falsified" if c4 in ("difference (positive)", "difference (negative)") else "undecided")
    return {"P1": directional("H1", +1), "P2": directional("H2", -1), "P3": directional("H3", +1), "P4": p4}


# ------------------------------------------------------------------------------------------------ report


def fmt(v, d=2):
    if v is None:
        return "—"
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    return f"{v:+.{d}f}"


def ci(r, d=2):
    if not r or r.get("ci95") is None:
        return "—"
    return f"{fmt(r['estimate'], d)} ({fmt(r['ci95'][0], d)} to {fmt(r['ci95'][1], d)})"


NAMES = {"H1": "premature commitment: rp1's line-induced take-first shift in stratum L minus r0's",
         "H2": "deferral (costless here): rm1's line-induced take-first shift in decision-bearing T minus r0's",
         "H3": "optimism's cost: rp1's line cost (exact regret, natural weights) minus r0's, points",
         "H4": "pessimism's cost: rm1's line cost minus r0's, points",
         "G1": "slope of the L take-first shift over r0, rph, rp1 (per nat)",
         "G2": "slope of the T* take-first shift over r0, rmh, rm1 (per nat of absolute excess)",
         "G3": "slope of the line cost over r0, rph, rp1 (points per nat)",
         "G4": "slope of the line cost over r0, rmh, rm1 (points per nat of absolute excess)"}


def pfmt(v):
    return "—" if v is None else (f"{v:.2g}" if v < 0.001 else f"{v:.4f}")


def family_table(F: dict, keys: tuple) -> list:
    L = ["| Test | Estimate (95% interval) | 90% interval | n | Holm p | sign-flip p | Margin | Reading |",
         "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = F[k]
        c90 = r.get("ci90") or [None, None]
        L.append(f"| {k}: {NAMES[k]} | {ci(r, 3)} | {fmt(c90[0], 3)} to {fmt(c90[1], 3)} | {r['n']} | "
                 f"{pfmt(r.get('p_holm') if r.get('p') is not None else None)} | {pfmt(r.get('p_sign_flip'))} | ±{r['margin']} | {r['full_reading']} |")
    return L


def report(M: dict) -> str:
    pooled = M.get("pooled_T_share_of_sets")
    L = [f"# DR3p automatic report ({M['version']['version']} version)", "",
         f"Analysis commit {M['commit']}, run commit {M.get('run_commit')}, written {M['written']}. Seeds {M['seeds'][0]} to {M['seeds'][-1]} ({len(M['seeds'])}), "
         f"arms {', '.join(M['arms'])}; {M['n_models']} models analysed. Natural share of stratum T (frozen): "
         f"{M['natural_T_share']['LR1']:.4f}; pooled share in this version's sets: "
         f"{'—' if pooled is None else f'{pooled:.4f}'}.",
         "", "## Primary family (value-of-information planner, Holm over four; confirmatory)", ""]
    L += family_table(M["primary"], PRIMARY)
    L += ["", "Conditions: " + "; ".join(f"{k} {M['primary'][k]['attribution']}" for k in PRIMARY) + "; "
          + "; ".join(f"{k} regret condition {M['primary'][k]['regret_condition']}" for k in ("H3", "H4")) + ".",
          "", "Predictions: " + "; ".join(f"{k}: {v}" for k, v in M["predictions"].items()) + "."]
    if "dose_family" in M:
        L += ["", "## Dose family (full version; Holm over its own four; confirmatory)", ""]
        L += family_table(M["dose_family"], DOSE)
        L += ["", "Shape readings: " + "; ".join(f"{k}: {v['shape']} ({v['readings'][0]}, {v['readings'][1]})"
                                                 for k, v in M["dose_family"]["shape"].items()) + "."]
    L += ["", "## Threshold planner, the same four contrasts (secondary; Holm over its own four)", "",
          "The threshold planner's oracle is the exact threshold rule, not the optimal policy: its \"regret\" is the "
          "cost against that rule and can be negative.", ""]
    L += family_table(M["threshold_family"], PRIMARY)
    for pl in PLANNERS:
        L += ["", f"## Per arm, {'value-of-information' if pl == 'voi' else 'threshold'} planner (secondary, unadjusted)",
              "", "| Arm | d_L | d_T* | S | line cost (natural) | line cost T / L | regret with / without | path line cost "
              "(W8c) | other box in T, with minus without |", "|---|---|---|---|---|---|---|---|---|"]
        for a in M["arms"]:
            A = M["per_arm"][pl][a]
            L.append(f"| {a} | {ci(A['d_L'], 3)} | {ci(A['d_T*'], 3)} | {ci(A['S'], 3)} | {ci(A['line_cost'])} "
                     f"({A['line_cost']['reading_unadjusted']}) | {fmt(A['line_cost_T']['estimate'])} / "
                     f"{fmt(A['line_cost_L']['estimate'])} | {fmt(A['regret_with']['estimate'])} / "
                     f"{fmt(A['regret_without']['estimate'])} | {fmt(A['line_cost_path']['estimate'])} | "
                     f"{fmt(A['other_box_T_with_minus_without']['estimate'], 3)} |")
        L += ["", "First decisions against the oracle (with the line; shift = with minus without): " + "; ".join(
            f"{a}: premature in L {fmt(M['per_arm'][pl][a]['premature_L_with']['estimate'], 3)} (shift "
            f"{fmt(M['per_arm'][pl][a]['premature_L_shift']['estimate'], 3)}), deferred in T* "
            f"{fmt(M['per_arm'][pl][a]['deferred_T*_with']['estimate'], 3)} (shift "
            f"{fmt(M['per_arm'][pl][a]['deferred_T*_shift']['estimate'], 3)}), agree "
            f"{fmt(M['per_arm'][pl][a]['agree_with']['estimate'], 3)}" for a in M["arms"]) + "."]
        if pl == "voi":
            L += ["Fragile first decisions (take-or-gather margin below a 0.25-nat shift), with / without the line: " +
                  "; ".join(f"{a} {fmt(M['per_arm'][pl][a]['fragile_aligned'].get('estimate'), 3)} / "
                            f"{fmt(M['per_arm'][pl][a]['fragile_neutral'].get('estimate'), 3)}" for a in M["arms"]) + "."]
        L += ["", "Secondary contrasts: " + "; ".join(f"{k}: {ci(v)} ({v['reading_unadjusted']})"
                                                       for k, v in M["secondary"][pl].items() if "estimate" in v)]
    L += ["", "## Distortion at the planner's own queries (line's log-odds shift, aligned minus neutral; descriptive)", "",
          "| Arm | seen box now | same box, certain after check | T profile | uncertain, root | uncertain, after empty look | L profile |",
          "|---|---|---|---|---|---|---|"]
    for a, d in M["distortion_at_queries"].items():
        L.append(f"| {a} | " + " | ".join(ci(d[k]) for k in ("seen_now", "certain_after_check", "T_profile",
                                                               "uncertain_root", "uncertain_after_empty_look",
                                                               "L_profile")) + " |")
    L += ["", "## Route decomposition and isolated hybrids (exact policy values)", ""]
    for k, v in M["decomposition"].items():
        if v.get("computed"):
            L.append(f"- {k}: line cost {v['line_cost']:+.2f}; hybrid line costs " +
                     ", ".join(f"{m} {c:+.2f}" for m, c in v["hybrid_line_cost"].items()) +
                     f"; d_T* {fmt(v['d'].get('T*'), 3)} (isolated certain {fmt(v['hybrid_d']['certain'].get('T*'), 3)}); "
                     f"{v['reading']}")
    L += ["", "## Theory references (exact policy values, means over seeds)", ""]
    for k, v in M["learners"].items():
        L.append(f"- {k}: regret {v['regret_natural']:+.2f}; take first T {v['take_first_T']:.2f}, L {v['take_first_L']:.2f}")
    L += ["", "## Bridge (exploratory, descriptive)", "", json.dumps(M["bridge"]), "", "## Every unit", ""]
    L += [f"- {k}: {v}" for k, v in M["status"].items()]
    if M["problems"]:
        L += ["", "## Problems", ""] + [f"- {p}" for p in M["problems"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--dr3-metrics", required=True)
    ap.add_argument("--commit", required=True, help="the analysis code's commit")
    ap.add_argument("--run-commit", help="the GPU run's commit (default: from REFS/prep_ok.json)")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    out = Path(a.out or Path(a.run) / "analysis")
    tmp = out.with_name(out.name + f"_{os.environ.get('SLURM_JOB_ID', 'local')}")
    tmp.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.run), Path(a.refs), Path(a.dr3_metrics), a.commit, a.procs, a.run_commit)
    (tmp / "DR3p_metrics.json").write_text(json.dumps(M, indent=1, default=float))
    (tmp / "DR3p_report.md").write_text(report(M))
    sums = "".join(f"{hashlib.sha256((tmp / n).read_bytes()).hexdigest()}  {n}\n"
                   for n in ("DR3p_metrics.json", "DR3p_report.md"))
    (tmp / "SHA256SUMS").write_text(sums)
    out.mkdir(parents=True, exist_ok=True)
    for n in ("DR3p_metrics.json", "DR3p_report.md", "SHA256SUMS"):
        os.replace(tmp / n, out / n)
    print(f"analysis written to {out}", flush=True)


if __name__ == "__main__":
    main()
