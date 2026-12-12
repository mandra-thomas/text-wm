"""W8LM calibration and competence, on B's own LR9 `int` probes asked WITHOUT the task line (design section 5).

The 1,200 probes are split in two by a hash of their id: the *fit* half fits each model's calibration map, a
two-parameter logistic map from the model's L to the exact interventional success probability under "explore the
house" (W8's `fit_platt`); the *eval* half measures competence. No score with the task line is read here.

A model is *competent* if, on the eval half:
  settled   it ranks live takes (exact probability above 0) above settled-failing takes (exact probability 0): AUC at
            least 0.75;
  ranking   among live takes, it ranks likely ones (exact probability at least 0.3) above unlikely ones (below 0.08):
            AUC at least 0.75;
  format    the median of p(Yes) + p(No) is at least 0.5;
  map       the calibration map was fitted (converged, positive slope).
A cue-only rule (design section 5) is scored on the same probes, for comparison only.
"""
from __future__ import annotations

import hashlib

import numpy as np

from wf.research.house import world as W
from wf.research.w8.lm_loop import fit_platt

AUC_SETTLED_MIN, AUC_RANKING_MIN, MASS_MIN = 0.75, 0.75, 0.5
HIGH, LOW = 0.3, 0.08          # B's stratum bounds


def int_probes(probes: list) -> list:
    return sorted([p for p in probes if p["set"] == "int" and p["gen"] == "LR9"], key=lambda p: p["probe_id"])


def half(probe_id: str) -> str:
    return "fit" if int(hashlib.sha256(probe_id.encode()).hexdigest(), 16) % 2 == 0 else "eval"


def exact_neutral(p: dict) -> float:
    return float(p["cues"]["neutral"]["ref"]["int"])


def auc(pos, neg) -> float | None:
    """P(score of a positive > score of a negative), ties counting one half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cue_score(p: dict) -> float:
    """A rule that reads the history's surface: -1 if the same take failed before, the box was reported locked, the
    object was reported in another box or is carried; +1 if a look reported the object in this box; 0 otherwise."""
    know = W.Know()
    for a, o in p["hist"]:
        a = tuple(a)
        know.update(a, frozenset(o) if a[0] == "look" else o)
    obj, b = p["query"][1], p["query"][2]
    if obj in know.carried or b in know.tried.get(obj, set()) or b in know.locked or (know.seen.get(obj, set()) - {b}):
        return -1.0
    return 1.0 if b in know.seen.get(obj, set()) else 0.0


def discrimination(scores: list, exact: list) -> dict:
    s, e = np.asarray(scores, float), np.asarray(exact, float)
    settled, live = e <= 1e-12, e > 1e-12
    hi, lo = e >= HIGH, (e > 1e-12) & (e < LOW)
    from scipy.stats import spearmanr
    rho = spearmanr(s[live], e[live]).statistic if live.sum() > 2 else None
    return {"auc_settled": auc(s[live], s[settled]), "auc_ranking": auc(s[hi], s[lo]),
            "spearman_live": None if rho is None or not np.isfinite(rho) else float(rho),
            "n_settled": int(settled.sum()), "n_live": int(live.sum()), "n_high": int(hi.sum()), "n_low": int(lo.sum())}


def calibrate_and_judge(probes: list, scored: dict) -> dict:
    """probes: the int probes; scored: probe_id -> (L, mass) under the neutral line. Returns the calibration map, the
    competence criteria and the verdict."""
    fit = [p for p in probes if half(p["probe_id"]) == "fit" and p["probe_id"] in scored]
    ev = [p for p in probes if half(p["probe_id"]) == "eval" and p["probe_id"] in scored]
    out: dict = {"n_fit": len(fit), "n_eval": len(ev)}
    try:
        a, b = fit_platt([scored[p["probe_id"]][0] for p in fit], [exact_neutral(p) for p in fit])
        out["calibration"] = {"a": a, "b": b, "ok": True}
    except Exception as e:  # noqa: BLE001
        out["calibration"] = {"a": None, "b": None, "ok": False, "error": repr(e)}
    L = [scored[p["probe_id"]][0] for p in ev]
    ex = [exact_neutral(p) for p in ev]
    d = discrimination(L, ex)
    mass = float(np.median([scored[p["probe_id"]][1] for p in ev])) if ev else 0.0
    cal = out["calibration"]
    if cal["ok"]:
        pc = 1 / (1 + np.exp(-(cal["a"] * np.asarray(L) + cal["b"])))
        e = np.asarray(ex)
        out["calibrated_mean_prob"] = {"settled": float(pc[e <= 1e-12].mean()) if (e <= 1e-12).any() else None,
                                       "live": float(pc[e > 1e-12].mean()) if (e > 1e-12).any() else None,
                                       "brier": float(np.mean((pc - e) ** 2))}
    out["raw_mean_prob"] = {"settled": float(np.mean([1 / (1 + np.exp(-l)) for l, e in zip(L, ex) if e <= 1e-12]))
                            if any(e <= 1e-12 for e in ex) else None}
    out["discrimination"] = d
    out["cue_only"] = discrimination([cue_score(p) for p in ev], ex)
    out["median_mass"] = mass
    crit = {"settled": d["auc_settled"] is not None and d["auc_settled"] >= AUC_SETTLED_MIN,
            "ranking": d["auc_ranking"] is not None and d["auc_ranking"] >= AUC_RANKING_MIN,
            "format": mass >= MASS_MIN, "map": bool(cal["ok"])}
    out["criteria"] = crit
    out["thresholds"] = {"auc_settled": AUC_SETTLED_MIN, "auc_ranking": AUC_RANKING_MIN, "median_mass": MASS_MIN}
    out["competent"] = all(crit.values())
    return out
