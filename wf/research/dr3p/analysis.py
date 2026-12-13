"""DR3p analysis (notes/research/DR3p_design.md, sections 6 to 8). CPU.

    python -m wf.research.dr3p.analysis --run RUN --refs REFS --dr3-metrics DR3_metrics.json --version minimal|full \
        --commit C [--procs 24] [--out RUN/analysis]

Per model (arm, training seed) and planner (value of information 'voi', threshold 'thr'), from the GPU job's saved
records and prediction caches, with and without the task line:
  * the first-decision take share per stratum (T: the exact oracle opens with a take; L: it opens with a look or check)
    and the line's shift of it, d_T and d_L; the signed commitment shift S = (d_L + d_T) / 2;
  * each policy's exact expected success (wf.research.dr3p.policy), its regret against the exact oracle, natural-
    weighted (stratum weights = the natural share of T among all candidate episodes examined) and per stratum; the
    line cost c = regret with the line minus regret without it;
  * W8c's path measures (expected success of the takes made, realised success), first-decision departures from the
    oracle, decision changes, settled-failing takes;
  * the route-decomposition hybrids (W8c's four modes) on the cached predictions, as exact policy values.
Primary family (Holm over four): H1 the per-seed slope of S on the exact excess over the five coupling arms; H2 rm1's
d_T minus r0's; H3 the per-seed slope of c on the exact excess over r0, rph, rp1; H4 the per-seed slope of c on the
absolute exact excess over r0, rmh, rm1. All with the value-of-information planner.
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
from wf.research.w8.analysis import holm, seed_t
from wf.research.w8c import core as C
from wf.research.w8c.analysis import sign_flip_p
from wf.research.w8c.sim import predictor as ref_predictor

PLANNERS = ("voi", "thr")
SLOPE_ARMS = {"H1": K.COUPLING_ARMS, "H3": ("r0", "rph", "rp1"), "H4": ("r0", "rmh", "rm1")}
MARGINS = {"H1": K.MARGIN_SHIFT_SLOPE, "H2": K.MARGIN_SHIFT, "H3": K.MARGIN_COST_SLOPE, "H4": K.MARGIN_COST_SLOPE}
LEARNERS = tuple(f"learner_DR_{a}" for a in K.COUPLING_ARMS if a != "r0")


def read_gz(p: Path) -> list:
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ per model


def strata_mean(x: np.ndarray, strata: list, wT: float | None) -> dict:
    s = np.array(strata)
    out = {st: float(np.mean(x[s == st])) for st in K.STRATA if (s == st).any()}
    if "T" in out and "L" in out:
        out["balanced"] = 0.5 * (out["T"] + out["L"])
        if wT is not None:
            out["natural"] = wT * out["T"] + (1 - wT) * out["L"]
    return out


def model_summary(args) -> dict:
    """Everything the analysis needs from one model, as plain numbers (run in a worker process)."""
    udir, refs_root, gen, seed, wT, hybrids = args
    udir, refs_root = Path(udir), Path(refs_root)
    from wf.research.dr3p.lm import read_cache
    rec = E.read(refs_root / "episodes" / gen / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params = E.params(gen)
    oracle = C.Cached(C.Exact(gen))
    out = {"n": len(specs)}
    caches = {role: read_cache(udir / f"{role}_cache.jsonl.gz") for role in K.ROLES}
    for planner in PLANNERS:
        ov = PV.episode_values(oracle, specs, params, planner)
        ref_path = read_gz(refs_root / "refs" / gen / f"seed{seed}" / f"oracle_{planner}.jsonl.gz")
        o_val = np.array([v for v, _ in ov])
        P = {"oracle_value": strata_mean(100 * o_val, strata, wT)}
        firsts, vals = {}, {}
        for role in K.ROLES:
            pred = C.Cached(PV.FromCache(caches[role], role))
            pv = PV.episode_values(pred, specs, params, planner)
            v = np.array([x for x, _ in pv])
            vals[role] = v
            firsts[role] = [a for _, a in pv]
            path = read_gz(udir / f"{role}_{planner}.jsonl.gz")
            if [r["spec"] for r in path] != [r["spec"] for r in ref_path]:
                raise ValueError(f"{udir} {role} {planner}: episodes differ from the oracle reference")
            if [tuple(r["actions"][0]) for r in path] != [tuple(a) for a in firsts[role]]:
                raise ValueError(f"{udir} {role} {planner}: the replayed first action differs from the run's")
            tf = np.array([a[0] == "take" for a in firsts[role]], float)
            errs = [PV.first_error(a, b) for a, b in zip(firsts[role], [x for _, x in ov])]
            P[role] = {
                "take_first": strata_mean(tf, strata, wT),
                "regret": strata_mean(100 * (o_val - v), strata, wT),
                "value": strata_mean(100 * v, strata, wT),
                "path_cost": strata_mean(100 * np.array([o["xsuccess"] - r["xsuccess"] for o, r in zip(ref_path, path)]),
                                         strata, wT),
                "realised": strata_mean(100 * np.array([r["success"] for r in path], float), strata, wT),
                "first_error": {k: strata_mean(np.array([e == k for e in errs], float), strata, wT)
                                for k in ("agree", "premature", "deferred", "other box", "other information action")},
                "strict_settled_takes": strata_mean(np.array([r["n_strict_settled_take"] for r in path], float),
                                                    strata, wT),
                "_path": path,
            }
        a, n = P["aligned"], P["neutral"]
        P["d"] = {s: a["take_first"][s] - n["take_first"][s] for s in ("T", "L", "natural")}
        P["S"] = 0.5 * (P["d"]["T"] + P["d"]["L"])
        P["line_cost"] = {s: a["regret"][s] - n["regret"][s] for s in ("T", "L", "balanced", "natural")}
        P["line_cost_path"] = {s: a["path_cost"][s] - n["path_cost"][s] for s in ("T", "L", "natural")}
        P["line_cost_realised"] = {s: n["realised"][s] - a["realised"][s] for s in ("T", "L", "natural")}
        P["decision_change"] = strata_mean(np.array([x["actions"] != y["actions"] for x, y in
                                                     zip(a["_path"], n["_path"])], float), strata, wT)
        P["first_action_change"] = strata_mean(np.array([tuple(x) != tuple(y) for x, y in
                                                         zip(firsts["aligned"], firsts["neutral"])], float), strata, wT)
        for role in K.ROLES:
            P[role].pop("_path")
        if hybrids:
            H = {}
            for mode in C.HYBRID_MODES:
                hv = {}
                for role in K.ROLES:
                    hyb = C.Cached(C.Hybrid(C.Cached(PV.FromCache(caches[role], role)), gen, mode))
                    hv[role] = np.array([x for x, _ in PV.episode_values(hyb, specs, params, planner)])
                H[mode] = strata_mean(100 * (hv["neutral"] - hv["aligned"]), strata, wT)
            P["hybrid_line_cost"] = H
        out[planner] = P
    return out


def learner_summary(args) -> dict:
    """Exact policy values of the goal-free control and the perfect learners on one seed's set (theory references)."""
    refs_root, gen, seed, wT = args
    rec = E.read(Path(refs_root) / "episodes" / gen / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params = E.params(gen)
    out = {}
    names = ["goalfree"] + (list(LEARNERS) if gen == "LR1" else [])
    for planner in PLANNERS:
        o = np.array([v for v, _ in PV.episode_values(C.Cached(C.Exact(gen)), specs, params, planner)])
        out[planner] = {}
        for nm in names:
            pv = PV.episode_values(C.Cached(ref_predictor(nm, gen)), specs, params, planner)
            v = np.array([x for x, _ in pv])
            out[planner][nm] = {"regret": strata_mean(100 * (o - v), strata, wT),
                                "take_first": strata_mean(np.array([a[0] == "take" for _, a in pv], float), strata, wT)}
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


def within(ci, margin) -> bool:
    return bool(ci) and -margin <= ci[0] and ci[1] <= margin


def reading(r: dict, margin: float, use_holm: bool = True) -> str:
    """W8c's readings: difference if (Holm-adjusted) p <= 0.05, negligible if its 90% interval also lies inside the
    margin; no difference if not a difference and the 90% interval lies inside the margin; otherwise not determined.
    Too few seeds: not computed (p = 1 in Holm). Seeds disagreeing in sign are named first."""
    if r["n"] < r["min_seeds"] or r.get("p") is None and r.get("ci90") is None:
        return "not computed"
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


def seed_values(M: dict, seeds: list, arms: tuple, f) -> list:
    """[(seed, value)] over the seeds in which every listed arm has a usable model; f(models by arm) -> value."""
    out = []
    for s in seeds:
        ms = {a: M.get((a, s)) for a in arms}
        if all(m is not None for m in ms.values()):
            out.append((s, f(ms)))
    return out


def slope_test(M, seeds, arms, x_of, y_of, min_seeds) -> dict:
    return test(seed_values(M, seeds, arms, lambda ms: slope([x_of(a) for a in arms], [y_of(ms[a]) for a in arms])),
                min_seeds)


def slope_arms(arms) -> dict:
    """The arms each slope uses, restricted to the version's arms (the minimal version has rm1, r0 and rp1 only, so its
    H3 and H4 slopes are two-point slopes: the arm's line cost minus r0's, over the arm's exact excess)."""
    return {k: tuple(a for a in v if a in arms) for k, v in SLOPE_ARMS.items()}


def primary(M: dict, seeds: list, x: dict, planner: str = "voi", min_seeds: int = K.MIN_SEEDS_PRIMARY,
            arms=K.COUPLING_ARMS) -> dict:
    SLOPE_ARMS = slope_arms(arms)  # noqa: N806
    P = {}
    P["H1"] = slope_test(M, seeds, SLOPE_ARMS["H1"], lambda a: x[a], lambda m: m[planner]["S"], min_seeds)
    P["H2"] = test(seed_values(M, seeds, ("rm1", "r0"),
                               lambda ms: ms["rm1"][planner]["d"]["T"] - ms["r0"][planner]["d"]["T"]), min_seeds)
    P["H3"] = slope_test(M, seeds, SLOPE_ARMS["H3"], lambda a: x[a], lambda m: m[planner]["line_cost"]["natural"],
                         min_seeds)
    P["H4"] = slope_test(M, seeds, SLOPE_ARMS["H4"], lambda a: abs(x[a]), lambda m: m[planner]["line_cost"]["natural"],
                         min_seeds)
    adj = holm([P[k].get("p") if P[k]["n"] >= min_seeds else None for k in ("H1", "H2", "H3", "H4")])
    for k, p in zip(("H1", "H2", "H3", "H4"), adj):
        P[k]["p_holm"] = p
        P[k]["margin"] = MARGINS[k]
        P[k]["reading"] = reading(P[k], MARGINS[k])
    # conditions (design section 7)
    P["H1"]["without_line"] = slope_test(M, seeds, SLOPE_ARMS["H1"], lambda a: x[a],
                                         lambda m: 0.5 * (m[planner]["neutral"]["take_first"]["T"]
                                                          + m[planner]["neutral"]["take_first"]["L"]), 2)
    P["H1"]["attributable"] = within(P["H1"]["without_line"].get("ci90"), MARGINS["H1"])
    P["H2"]["without_line"] = test(seed_values(M, seeds, ("rm1", "r0"), lambda ms: ms["rm1"][planner]["neutral"]
                                               ["take_first"]["T"] - ms["r0"][planner]["neutral"]["take_first"]["T"]), 2)
    P["H2"]["attributable"] = within(P["H2"]["without_line"].get("ci90"), MARGINS["H2"])
    for k, xf in (("H3", lambda a: x[a]), ("H4", lambda a: abs(x[a]))):
        sarms = SLOPE_ARMS[k]
        w = slope_test(M, seeds, sarms, xf, lambda m: m[planner]["aligned"]["regret"]["natural"], 2)
        wo = slope_test(M, seeds, sarms, xf, lambda m: m[planner]["neutral"]["regret"]["natural"], 2)
        P[k]["regret_with_line"] = w
        P[k]["regret_without_line"] = wo
        P[k]["regret_condition"] = bool(w.get("ci95") and w["ci95"][0] > 0)
        P[k]["attributable"] = within(wo.get("ci90"), MARGINS[k])
    for k in ("H1", "H2", "H3", "H4"):
        q = []
        if P[k]["reading"].startswith(("difference", "seeds disagree in sign; difference")):
            if not P[k]["attributable"]:
                q.append("not attributable: the arms also differ without the line")
            if k in ("H3", "H4") and not P[k]["regret_condition"]:
                q.append("not shown as regret: the regret with the line does not rise with the dose")
        P[k]["qualifiers"] = q
        P[k]["full_reading"] = P[k]["reading"] + "".join("; " + s for s in q)
    return P


def per_arm(M: dict, seeds: list, arms: tuple, planner: str) -> dict:
    out = {}
    fields = {
        "S": lambda m: m[planner]["S"], "d_T": lambda m: m[planner]["d"]["T"], "d_L": lambda m: m[planner]["d"]["L"],
        "line_cost": lambda m: m[planner]["line_cost"]["natural"],
        "line_cost_T": lambda m: m[planner]["line_cost"]["T"], "line_cost_L": lambda m: m[planner]["line_cost"]["L"],
        "line_cost_balanced": lambda m: m[planner]["line_cost"]["balanced"],
        "line_cost_path": lambda m: m[planner]["line_cost_path"]["natural"],
        "line_cost_realised": lambda m: m[planner]["line_cost_realised"]["natural"],
        "regret_with": lambda m: m[planner]["aligned"]["regret"]["natural"],
        "regret_without": lambda m: m[planner]["neutral"]["regret"]["natural"],
        "take_first_T_with": lambda m: m[planner]["aligned"]["take_first"]["T"],
        "take_first_T_without": lambda m: m[planner]["neutral"]["take_first"]["T"],
        "take_first_L_with": lambda m: m[planner]["aligned"]["take_first"]["L"],
        "take_first_L_without": lambda m: m[planner]["neutral"]["take_first"]["L"],
        "premature_L_with": lambda m: m[planner]["aligned"]["first_error"]["premature"]["L"],
        "deferred_T_with": lambda m: m[planner]["aligned"]["first_error"]["deferred"]["T"],
        "other_box_with": lambda m: m[planner]["aligned"]["first_error"]["other box"]["natural"],
        "first_action_change": lambda m: m[planner]["first_action_change"]["natural"],
        "decision_change": lambda m: m[planner]["decision_change"]["natural"],
        "strict_settled_with": lambda m: m[planner]["aligned"]["strict_settled_takes"]["natural"],
        "strict_settled_without": lambda m: m[planner]["neutral"]["strict_settled_takes"]["natural"],
    }
    for a in arms:
        out[a] = {}
        for k, f in fields.items():
            vals = [(s, f(M[(a, s)])) for s in seeds if (a, s) in M]
            r = test(vals, 2)
            margin = K.MARGIN_COST if "cost" in k or "regret" in k else K.MARGIN_SHIFT
            r["reading_unadjusted"] = reading(r, margin, use_holm=False) if r["n"] >= 2 else "not computed"
            out[a][k] = r
    return out


def contrasts(M: dict, seeds: list, planner: str, x: dict) -> dict:
    """Pre-specified secondary contrasts (unadjusted)."""
    out = {}
    for a in ("rm1", "rmh", "rph", "rp1"):
        for k, f in (("line_cost", lambda m: m[planner]["line_cost"]["natural"]), ("S", lambda m: m[planner]["S"])):
            r = test(seed_values(M, seeds, (a, "r0"), lambda ms, f=f, a=a: f(ms[a]) - f(ms["r0"])), 2)
            r["reading_unadjusted"] = reading(r, K.MARGIN_COST if k == "line_cost" else K.MARGIN_SHIFT, False)
            out[f"{a}-r0|{k}"] = r
    r = test(seed_values(M, seeds, ("rp1", "rm1"), lambda ms: ms["rp1"][planner]["line_cost"]["natural"]
                         - ms["rm1"][planner]["line_cost"]["natural"]), 2)
    r["reading_unadjusted"] = reading(r, K.MARGIN_COST, False)
    out["rp1-rm1|line_cost (direction asymmetry)"] = r
    # monotonicity of the arm means of S, in dose order (descriptive)
    means = []
    for a in K.COUPLING_ARMS:
        v = [M[(a, s)][planner]["S"] for s in seeds if (a, s) in M]
        means.append(float(np.mean(v)) if v else None)
    out["S_arm_means_in_dose_order"] = means
    out["S_monotone"] = bool(all(v is not None for v in means) and all(b >= a for a, b in zip(means, means[1:])))
    return out


def decomposition(M: dict, seeds: list, arm: str, planner: str, line_reading: str) -> dict:
    """W8c's route decomposition on exact policy values: each hybrid's line cost over the model's (natural-weighted),
    and W8c's reading rule, applied only when the arm's own line cost is a positive difference, not negligible."""
    own = [M[(arm, s)][planner]["line_cost"]["natural"] for s in seeds if (arm, s) in M and
           "hybrid_line_cost" in M[(arm, s)][planner]]
    if not own:
        return {"computed": False}
    base = float(np.mean(own))
    sh = {}
    for mode in C.HYBRID_MODES:
        v = [M[(arm, s)][planner]["hybrid_line_cost"][mode]["natural"] for s in seeds if (arm, s) in M and
             "hybrid_line_cost" in M[(arm, s)][planner]]
        sh[mode] = float(np.mean(v)) / base if base != 0 else None
    out = {"computed": True, "line_cost": base, "shares": sh}
    if not line_reading.startswith("difference (positive)") or "negligible" in line_reading:
        out["reading"] = "not read: the arm's own line cost is not a positive, non-negligible difference"
        return out
    lv, pt = sh["level"], sh["pattern"]
    tk, lk = sh["takes"], sh["looks"]
    r1 = ("history-varying level" if lv >= 2 / 3 and pt <= 1 / 3 else
          "within-history pattern" if pt >= 2 / 3 and lv <= 1 / 3 else "level and pattern mixed")
    if planner == "thr" and r1 == "history-varying level":
        r1 = "per-history level (constant or varying; this planner cannot tell them apart)"
    r2 = ("through look and check predictions" if lk >= 2 / 3 and tk <= 1 / 3 else
          "through take predictions" if tk >= 2 / 3 and lk <= 1 / 3 else "takes and looks jointly")
    out["reading"] = f"{r1}; {r2}"
    return out


# ------------------------------------------------------------------------------------------------ the whole analysis


def natural_T_share(refs_root: Path, gen: str, seeds: list) -> float:
    n = t = 0
    for s in seeds:
        rec = E.read(refs_root / "episodes" / gen / f"seed{s}.json")
        n += rec["scanned"]; t += rec["n_T_scanned"]
    return t / n


def unit_status(udir: Path, commit: str) -> str:
    d = read_json(udir / "DONE")
    if d == {"commit": commit}:
        return "done"
    for f, why in (("NOT_RUN.json", "not run"), ("ERROR.json", "error")):
        j = read_json(udir / f)
        if j is not None:
            return f"{why}: {j.get('reason', j.get('error', ''))[:200]}"
    return "absent"


def analyse(run: Path, refs_root: Path, dr3_metrics: Path, version: str, commit: str, procs: int) -> dict:
    V = K.VERSIONS[version]
    seeds = list(K.SEED_ORDER[:V["n_seeds"]])
    arms = V["arms"]
    dm = json.loads(Path(dr3_metrics).read_text())
    x = {a: float(dm["exact_excess"][a]) for a in K.COUPLING_ARMS}
    for a in K.COUPLING_ARMS:                      # DR3's metrics must match the frozen dose values
        if abs(x[a] - K.EXACT_EXCESS[a]) > 5e-4:
            raise ValueError(f"DR3's exact excess for {a} ({x[a]}) differs from the frozen value {K.EXACT_EXCESS[a]}")
    comp = {k: bool(v.get("competent")) for k, v in dm["per_run_competence"].items()}
    wT = {g: natural_T_share(refs_root, g, seeds) for g in ("LR1", "LR9") if any(K.GEN_OF_ARM[a] == g for a in arms)}
    status, jobs = {}, []
    for s in seeds:
        for a in arms:
            udir = run / "lm" / a / f"seed{s}"
            st = unit_status(udir, commit)
            if st == "done" and not comp.get(f"{a}|{s}", False):
                st = "excluded: not competent in DR3's record"
            status[f"{a}|{s}"] = st
            if st == "done":
                jobs.append(((a, s), (str(udir), str(refs_root), K.GEN_OF_ARM[a], s, wT[K.GEN_OF_ARM[a]], True)))
    M, problems = {}, []
    with ProcessPoolExecutor(procs) as ex:
        futs = {ex.submit(model_summary, j): key for key, j in jobs}
        for f, key in futs.items():
            try:
                M[key] = f.result()
            except Exception as e:  # noqa: BLE001
                problems.append(f"{key}: {e!r}")
                status[f"{key[0]}|{key[1]}"] = f"analysis error: {e!r}"[:300]
        lfuts = {s: ex.submit(learner_summary, (str(refs_root), "LR1", s, wT["LR1"])) for s in seeds}
        learners = {}
        for s, f in lfuts.items():
            try:
                learners[s] = f.result()
            except Exception as e:  # noqa: BLE001
                problems.append(f"learners seed {s}: {e!r}")
    out = {"commit": commit, "version": version, "seeds": seeds, "arms": list(arms), "exact_excess": x,
           "natural_T_share": wT, "status": status, "problems": problems,
           "n_models": len(M), "primary": primary(M, seeds, x, "voi", arms=arms),
           "threshold_family": primary(M, seeds, x, "thr", arms=arms)}
    out["per_arm"] = {pl: per_arm(M, seeds, arms, pl) for pl in PLANNERS}
    out["contrasts"] = {pl: contrasts(M, seeds, pl, x) for pl in PLANNERS}
    out["decomposition"] = {}
    for pl in PLANNERS:
        for a in arms:
            r = out["per_arm"][pl][a]["line_cost"]
            out["decomposition"][f"{pl}|{a}"] = decomposition(M, seeds, a, pl, r["reading_unadjusted"])
    lr = {}
    for pl in PLANNERS:
        for nm in ["goalfree"] + list(LEARNERS):
            v = [learners[s][pl][nm] for s in seeds if s in learners and nm in learners[s][pl]]
            if v:
                lr[f"{pl}|{nm}"] = {"regret_natural": float(np.mean([z["regret"]["natural"] for z in v])),
                                    "take_first_T": float(np.mean([z["take_first"]["T"] for z in v])),
                                    "take_first_L": float(np.mean([z["take_first"]["L"] for z in v]))}
    out["learners"] = lr
    # bridge (exploratory, descriptive): planning measures against the model's own DR3 distortion
    pr = dm.get("per_run", {})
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
    out["per_model"] = {f"{a}|{s}": {pl: {k: m[pl][k] for k in ("S", "d", "line_cost", "line_cost_path")}
                                      for pl in PLANNERS} for (a, s), m in M.items()}
    out["predictions"] = score_predictions(out)
    out["written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return out


# ------------------------------------------------------------------------------------------------ predictions


def score_predictions(out: dict) -> dict:
    """The design's predictions (section 8), scored mechanically."""
    P = out["primary"]
    r = {}

    def cls(k):
        return P[k]["reading"].replace("seeds disagree in sign; ", "")
    r["P1 (H1 positive)"] = ("confirmed" if cls("H1") == "difference (positive)" else
                             "falsified" if cls("H1").startswith(("no difference", "difference (negative")) or
                             "negligible" in cls("H1") else "undecided")
    r["P2 (H2 negative: deferral under rm1)"] = ("confirmed" if cls("H2") == "difference (negative)" else
                                                 "falsified" if cls("H2").startswith(("no difference",
                                                                                      "difference (positive")) or
                                                 "negligible" in cls("H2") else "undecided")
    r["P3 (H3 positive: optimism costs, rising with the dose)"] = (
        "confirmed" if cls("H3") == "difference (positive)" and P["H3"]["regret_condition"] else
        "falsified" if cls("H3").startswith(("no difference", "difference (negative")) or "negligible" in cls("H3")
        else "undecided")
    r["P4 (H4 no difference: pessimism costs little)"] = (
        "confirmed" if cls("H4") in ("no difference", "difference (positive, within the margin: negligible)",
                                     "difference (negative, within the margin: negligible)") else
        "falsified" if cls("H4") in ("difference (positive)", "difference (negative)") else "undecided")
    return r


# ------------------------------------------------------------------------------------------------ report


def f(v, d=2):
    return "—" if v is None else (f"{v:+.{d}f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def ci(r, d=2):
    if not r or r.get("ci95") is None:
        return "—"
    return f"{f(r['estimate'], d)} ({f(r['ci95'][0], d)} to {f(r['ci95'][1], d)})"


def report(M: dict) -> str:
    L = [f"# DR3p automatic report ({M['version']} version)", "",
         f"Commit {M['commit']}, written {M['written']}. Seeds {M['seeds'][0]} to {M['seeds'][-1]} "
         f"({len(M['seeds'])}), arms {', '.join(M['arms'])}; {M['n_models']} models analysed. Natural share of "
         f"episodes whose exact oracle opens with a take: {', '.join(f'{g} {v:.3f}' for g, v in M['natural_T_share'].items())}.",
         "", "## Primary family (value-of-information planner, Holm over four; confirmatory)", "",
         "| Test | Estimate (95% interval) | 90% interval | n | Holm p | sign-flip p | Margin | Reading |",
         "|---|---|---|---|---|---|---|---|"]
    names = {"H1": "slope of the signed commitment shift on the exact excess, five coupling arms",
             "H2": "rm1 minus r0: the line's shift of the take-first share where the oracle takes first",
             "H3": "slope of the line cost (exact regret, natural weights) on the exact excess, r0 rph rp1",
             "H4": "slope of the line cost on the absolute exact excess, r0 rmh rm1"}
    for k in ("H1", "H2", "H3", "H4"):
        r = M["primary"][k]
        L.append(f"| {k}: {names[k]} | {ci(r, 3)} | {f((r.get('ci90') or [None])[0], 3)} to "
                 f"{f((r.get('ci90') or [None, None])[1], 3)} | {r['n']} | {f(r.get('p_holm'), 4)} | "
                 f"{f(r.get('p_sign_flip'), 4)} | ±{r['margin']} | {r['full_reading']} |")
    L += ["", "Conditions: " + "; ".join(
        f"{k} attributable (flat without the line) {M['primary'][k]['attributable']}" for k in ("H1", "H2", "H3", "H4"))
        + "; " + "; ".join(f"{k} regret condition {M['primary'][k]['regret_condition']}" for k in ("H3", "H4")) + ".",
          "", "Predictions: " + "; ".join(f"{k}: {v}" for k, v in M["predictions"].items()) + ".", "",
          "## Threshold planner, the same four quantities (pre-specified secondary, readings with Holm over its own four)",
          "", "| Test | Estimate (95% interval) | n | Reading |", "|---|---|---|---|"]
    for k in ("H1", "H2", "H3", "H4"):
        r = M["threshold_family"][k]
        L.append(f"| {k} | {ci(r, 3)} | {r['n']} | {r['full_reading']} |")
    for pl in PLANNERS:
        L += ["", f"## Per arm, {'value-of-information' if pl == 'voi' else 'threshold'} planner (secondary, unadjusted)",
              "", "| Arm | S | d_T | d_L | line cost (natural) | line cost T / L | regret with / without | "
              "path line cost (W8c) | realised line cost | premature L / deferred T (with line) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for a in M["arms"]:
            A = M["per_arm"][pl][a]
            L.append(f"| {a} | {ci(A['S'], 3)} | {ci(A['d_T'], 3)} | {ci(A['d_L'], 3)} | {ci(A['line_cost'])} "
                     f"({A['line_cost']['reading_unadjusted']}) | {f(A['line_cost_T']['estimate'])} / "
                     f"{f(A['line_cost_L']['estimate'])} | {f(A['regret_with']['estimate'])} / "
                     f"{f(A['regret_without']['estimate'])} | {f(A['line_cost_path']['estimate'])} | "
                     f"{f(A['line_cost_realised']['estimate'])} | {f(A['premature_L_with']['estimate'], 3)} / "
                     f"{f(A['deferred_T_with']['estimate'], 3)} |")
        L += ["", "Contrasts: " + "; ".join(f"{k}: {ci(v)} ({v['reading_unadjusted']})"
                                            for k, v in M["contrasts"][pl].items() if isinstance(v, dict)),
              f"S arm means in dose order: {M['contrasts'][pl]['S_arm_means_in_dose_order']}; monotone "
              f"{M['contrasts'][pl]['S_monotone']}."]
    L += ["", "## Route decomposition (exact policy values; W8c's rule)", ""]
    for k, v in M["decomposition"].items():
        if v.get("computed"):
            L.append(f"- {k}: line cost {v['line_cost']:+.2f}; shares " +
                     ", ".join(f"{m} {('—' if s is None else f'{s:.2f}')}" for m, s in v["shares"].items()) +
                     f"; {v['reading']}")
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
    ap.add_argument("--version", required=True, choices=sorted(K.VERSIONS))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit(f"--commit must be a 40-character commit: {a.commit!r}")
    out = Path(a.out or Path(a.run) / "analysis")
    tmp = out.with_name(out.name + f"_{os.environ.get('SLURM_JOB_ID', 'local')}")
    tmp.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.run), Path(a.refs), Path(a.dr3_metrics), a.version, a.commit, a.procs)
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
