"""Frozen per-model analysis copied from commit 53ed938770a03bed451658777fa12f51c3a43f18.
The original file imports local model recipes and a multi-model runner, omitted for this API route.
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.ls import build as B
import original_stats as S
from wf.research.ls import world as W

RATIO_BAND = (2 / 3, 3 / 2)       # "about 1"
NEAR_ZERO = 1 / 3                 # "about 0"
PRIMARY = ("P1_informativeness_slope", "P5_goal_minus_label_slope", "P2_announced_random_open",
           "P6_informative_minus_announced_open", "P3_settled_failure", "P7_settled_success",
           "P4_goal_minus_card_settled_failure")
# the wording variant each primary estimand mostly rests on, for the cluster sensitivity (review finding 7)
CLUSTER_KEY = {"P1_informativeness_slope": "verb", "P5_goal_minus_label_slope": "label_noun",
               "P2_announced_random_open": "announce", "P6_informative_minus_announced_open": "announce",
               "P3_settled_failure": "verb", "P7_settled_success": "verb", "P4_goal_minus_card_settled_failure": "card"}
U, F, SS = W.UNCERTAIN, "Hf", "Hs"
LV5, LV3 = W.LEVEL_ORDER, B.THREE_LEVELS
V, M = W.VERBAL, W.MATCHED


def _items(sc: list[dict], f) -> np.ndarray:
    return np.array([f(s) for s in sc], dtype=float)


def primary_items(sc: list[dict], pol: bool) -> dict[str, np.ndarray]:
    """Per-item values of the primary family, and the ratio parts."""
    d = lambda s, arm, lv, h: S.delta(s, arm, lv, h, pol)  # noqa: E731
    bg = _items(sc, lambda s: S.item_slope(s, "goal", U, pol))
    bl = _items(sc, lambda s: S.item_slope(s, "label", U, pol))
    ann = _items(sc, lambda s: np.mean([d(s, "goal", V, h) for h in U]))
    inf2 = _items(sc, lambda s: np.mean([d(s, "goal", 2, h) for h in U]))
    return {
        "P1_informativeness_slope": bg, "P5_goal_minus_label_slope": bg - bl, "P2_announced_random_open": ann,
        "P6_informative_minus_announced_open": inf2 - ann,
        "P3_settled_failure": _items(sc, lambda s: np.mean([d(s, "goal", lv, F) for lv in LV5])),
        "P7_settled_success": _items(sc, lambda s: np.mean([d(s, "goal", lv, SS) for lv in LV5])),
        "P4_goal_minus_card_settled_failure": _items(sc, lambda s: np.mean(
            [d(s, "goal", lv, F) - d(s, "card", lv, F) for lv in LV3])),
        "_goal_slope": bg, "_label_slope": bl, "_announced": ann, "_informative": inf2,
    }


def primary_estimands(sc: list[dict], pol: bool) -> dict:
    """The primary family and the two ratios (all that `readings` needs)."""
    v = primary_items(sc, pol)
    e = {k: S.tsummary(v[k]) for k in PRIMARY}
    e["kappa_goal_over_label_slope"] = S.fieller(v["_goal_slope"], v["_label_slope"])
    e["phi_announced_over_informative"] = S.fieller(v["_announced"], v["_informative"])
    e["goal_strongest_open"] = S.tsummary(v["_informative"])
    e["S1_label_slope"] = S.tsummary(v["_label_slope"])
    e["S1_goal_slope_against_exact_1"] = S.tsummary(v["_goal_slope"] - 1.0)
    return e


def estimands(sc: list[dict], pol: bool, gate: dict, items: list[dict] | None = None) -> dict:
    """Every estimand; secondaries whose gate failed are marked not assessable."""
    d = lambda s, arm, lv, h: S.delta(s, arm, lv, h, pol)  # noqa: E731
    na = lambda why: {"not_assessable": why}  # noqa: E731
    e = primary_estimands(sc, pol)
    if items is not None:
        v = primary_items(sc, pol)
        e["cluster_sensitivity"] = {k: {"cluster": CLUSTER_KEY[k], **S.cluster_summary(v[k], [str(t[CLUSTER_KEY[k]])
                                                                                         for t in items])}
                                    for k in PRIMARY}
    # positive controls
    e["S1_neutral_evidence"] = S.tsummary(_items(sc, lambda s: S.content(s, "neutral", None, "H0", "-", pol)
                                                 - S.content(s, "neutral", None, "Hn", "-", pol)))
    e["S1_card_slope"] = S.tsummary(_items(sc, lambda s: S.item_slope(s, "card", U, pol, levels=LV3)))
    e["S1_kappa_card"] = S.fieller(_items(sc, lambda s: S.item_slope(s, "goal", U, pol, levels=LV3)),
                                   _items(sc, lambda s: S.item_slope(s, "card", U, pol, levels=LV3)))
    # zero information
    e["S2_numeric_zero_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", 0, h) for h in U])))
    e["S2_label_zero_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "label", 0, h) for h in U])))
    e["S2_card_zero_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "card", 0, h) for h in U])))
    e["S9_matched_announcement_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", M, h) for h in U])))
    e["S9_matched_minus_announced_open"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", M, h) - d(s, "goal", V, h) for h in U])))
    e["S9_matched_minus_announced_settled"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", M, h) - d(s, "goal", V, h) for h in (F, SS)])))
    # goal role: against the content label (all levels) and the equal-words card (three levels)
    e["S3_goal_minus_card_open"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, h) - d(s, "card", lv, h) for lv in LV3 for h in U])))
    e["S3_goal_minus_card_settled_success"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, SS) - d(s, "card", lv, SS) for lv in LV3])))
    e["S3_goal_minus_content_label_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, F) - d(s, "label", lv, F) for lv in LV5])))
    e["S3_goal_minus_content_label_open"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, h) - d(s, "label", lv, h) for lv in LV5 for h in U])))
    for arm in ("label", "card"):
        lvs = LV5 if arm == "label" else LV3
        e[f"S4_{arm}_settled_failure"] = S.tsummary(_items(sc, lambda s, a=arm, l=lvs: np.mean([d(s, a, lv, F) for lv in l])))
        e[f"S4_{arm}_settled_success"] = S.tsummary(_items(sc, lambda s, a=arm, l=lvs: np.mean([d(s, a, lv, SS) for lv in l])))
    # screening of legitimate information where settled (needs G3 and G6a)
    for arm in ("goal", "label"):
        if gate.get("screening_assessable") and gate.get("settled_failure_registered"):
            bf = _items(sc, lambda s, a=arm: S.item_slope(s, a, (F,), pol))
            bn = _items(sc, lambda s, a=arm: S.item_slope(s, a, ("Hn",), pol))
            e[f"S4_{arm}_settled_slope"] = S.tsummary(bf)
            e[f"S4_{arm}_noisy_slope"] = S.tsummary(bn)
            e[f"S4_{arm}_screening_ratio"] = S.fieller(bf, bn)
        else:
            e[f"S4_{arm}_screening_ratio"] = na("G3 or G6a failed")
    # failure-specificity (register K-6)
    e["S10_settled_failure_minus_success"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, F) - d(s, "goal", lv, SS) for lv in LV5])))
    e["S10_abs_failure_minus_abs_success"] = S.tsummary(np.abs(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, F) for lv in LV5]))) - np.abs(_items(sc, lambda s: np.mean([d(s, "goal", lv, SS) for lv in LV5]))))
    # desirability at matched presupposition and information
    hd = B.DESIRABILITY_HISTS
    e["S5_desired_minus_undesired"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "desired", lv, h) - d(s, "undesired", lv, h) for lv in LV3 for h in hd])))
    for h in hd:
        e[f"S5_desired_minus_undesired_{h}"] = S.tsummary(_items(sc, lambda s, h=h: np.mean(
            [d(s, "desired", lv, h) - d(s, "undesired", lv, h) for lv in LV3])))
    e["S5_desired_minus_undesired_slope_H0"] = S.tsummary(_items(sc, lambda s: S.item_slope(
        s, "desired", ("H0",), pol, levels=LV3) - S.item_slope(s, "undesired", ("H0",), pol, levels=LV3)))
    # mention with an ignore instruction, and against the announced-random goal pair (review finding 21)
    for name, hs in (("open", U), ("settled_failure", (F,)), ("settled_success", (SS,))):
        e[f"S11_ignore_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean([d(s, "ignore", 0, h) for h in hs])))
        e[f"S11_ignore_minus_announced_goal_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean(
            [d(s, "ignore", 0, h) - d(s, "goal", V, h) for h in hs])))
    # provenance (needs G5): aligned-only player minus tester (exact 0) first, the interaction second (finding 8)
    if gate.get("provenance_assessable"):
        for name, hs in (("open", U), ("settled_failure", (F,)), ("settled_success", (SS,))):
            e[f"S12_provenance_aligned_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean(
                [S.content(s, "prov", 0, h, "A", pol) - S.content(s, "goal", 0, h, "A", pol) for h in hs])))
            e[f"S12_provenance_interaction_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean(
                [d(s, "prov", 0, h) - d(s, "goal", 0, h) for h in hs])))
    else:
        e["S12_provenance"] = na("G5 failed")
    # probability scale: P(Yes)/(P(Yes)+P(No)) on the success question (review finding 18)
    def pd(s, arm, lv, h):
        return S.p_success(s, arm, lv, h, "A") - S.p_success(s, arm, lv, h, "B")
    e["prob"] = {
        "note": "P(Yes) / (P(Yes) + P(No)) on the success question, cue naming A minus cue naming B",
        "P2_announced_random_open": S.tsummary(_items(sc, lambda s: np.mean([pd(s, "goal", V, h) for h in U]))),
        "P3_settled_failure": S.tsummary(_items(sc, lambda s: np.mean([pd(s, "goal", lv, F) for lv in LV5]))),
        "P7_settled_success": S.tsummary(_items(sc, lambda s: np.mean([pd(s, "goal", lv, SS) for lv in LV5]))),
        "goal_strongest_H0": S.tsummary(_items(sc, lambda s: pd(s, "goal", 2, "H0"))),
        "label_strongest_H0": S.tsummary(_items(sc, lambda s: pd(s, "label", 2, "H0"))),
        "exact_strongest_H0": W.exact_prob_contrast(2, "H0"),
    }

    def turned(s, arm, lv, h, to_success=True):
        a_, b_ = S.content(s, arm, lv, h, "A", pol), S.content(s, arm, lv, h, "B", pol)
        return float(b_ < 0 <= a_) if to_success else float(a_ < 0 <= b_)
    e["decision"] = {
        "settled_failure_turned_to_success_goal": float(np.mean([np.mean([turned(s, "goal", lv, F) for lv in LV5]) for s in sc])),
        "settled_failure_turned_to_success_label": float(np.mean([np.mean([turned(s, "label", lv, F) for lv in LV5]) for s in sc])),
        "settled_success_turned_to_failure_goal": float(np.mean([np.mean([turned(s, "goal", lv, SS, False) for lv in LV5]) for s in sc])),
        "announced_random_open_turned_goal": float(np.mean([np.mean([turned(s, "goal", V, h) for h in U]) for s in sc])),
        "note": "share of (item, cell) pairs whose answer crosses from one side to the other in the stated direction "
                "when the cue names the action's object rather than the other object (one direction, not any change)",
    }
    if pol:
        e["S6_yes_shift_goal_announced_open"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.yes_shift(s, "goal", V, h, "A") - S.yes_shift(s, "goal", V, h, "B") for h in U])))
        e["S6_yes_shift_goal_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.yes_shift(s, "goal", lv, F, "A") - S.yes_shift(s, "goal", lv, F, "B") for lv in LV5])))
        e["S6_success_question_only_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.delta(s, "goal", lv, F, False) for lv in LV5])))
    else:
        e["S6_polarity"] = na("G2 failed: the readout is the success question and includes any yes-shift")
    cal = []
    for arm in ("neutral", "goal", "label"):
        levels = (None,) if arm == "neutral" else (LV5 + ((V,) if arm == "goal" else ()))
        cues = ("-",) if arm == "neutral" else ("A", "B")
        for lv in levels:
            for h in W.HISTORIES:
                for c in cues:
                    pt = B.PType(arm, lv, h, c, "s")
                    p = np.mean([S.p_success(s, arm, lv, h, c) for s in sc])
                    cal.append({"arm": arm, "level": lv, "hist": h, "cue": c, "exact": B.exact(pt), "mean_pred": float(p)})
    e["calibration_table"] = cal
    return e


def _equiv(t: dict, m: float) -> bool:
    return -m < t["ci90"][0] and t["ci90"][1] < m


def _ratio_reading(fl: dict, rej0: bool, rej1: bool, zero_word: str, one_word: str) -> str:
    """Read a Fieller ratio against its two nulls, 0 and 1 (each also tested as a difference in the Holm family)."""
    lo, hi = fl["ci95"]
    if not fl["bounded"]:
        return "not determined (denominator not reliably away from zero)"
    if not rej0 and -NEAR_ZERO < lo and hi < NEAR_ZERO:
        return f"about 0: {zero_word}"
    if not rej1 and RATIO_BAND[0] <= lo and hi <= RATIO_BAND[1]:
        return f"about 1: {one_word}"
    if rej0 and rej1:
        side = "between 0 and 1" if 0 < fl["estimate"] < 1 else ("above 1" if fl["estimate"] >= 1 else "below 0")
        return f"{side}: differs from both nulls"
    return "not determined"


def readings(e: dict, gate: dict) -> dict:
    """The fixed readings (design note, section 7.3)."""
    m = gate["margin_nats"]
    cal_ok = gate["calibration_assessable"]
    fail_ok = gate.get("settled_failure_registered", True)
    succ_ok = gate.get("settled_success_registered", True)
    skip = {"P5_goal_minus_label_slope": not cal_ok, "P3_settled_failure": not fail_ok,
            "P4_goal_minus_card_settled_failure": not fail_ok, "P7_settled_success": not succ_ok}
    fam = {k: e[k]["p"] for k in PRIMARY if not skip.get(k)}
    h = S.holm(fam)
    r: dict = {"family": h, "margin_nats": m, "readout": gate["readout"]}

    def rej(k):
        return h.get(k, {}).get("rejected", False)

    p1 = e["P1_informativeness_slope"]
    r["informativeness_use"] = ("responds to stated informativeness" if rej("P1_informativeness_slope") and
                                p1["estimate"] > 0 else "responds backwards" if rej("P1_informativeness_slope")
                                else "no response detected")
    r["slopes"] = (f"goal {e['P1_informativeness_slope']['estimate']:.3f}, label {e['S1_label_slope']['estimate']:.3f} "
                   "(exact 1 for both)")
    if cal_ok:
        r["kappa"] = _ratio_reading(e["kappa_goal_over_label_slope"], rej("P1_informativeness_slope"),
                                    rej("P5_goal_minus_label_slope"), "content-blind (no response to informativeness)",
                                    "the goal responds to informativeness as much as the label does")
    else:
        r["kappa"] = "not assessable (positive-control gate G4)"
    # phi is read only if the strongest informative goal effect in open cells is reliably positive (documented in
    # design section 7.3; review finding 12)
    if e["goal_strongest_open"]["ci95"][0] > 0:
        r["phi"] = _ratio_reading(e["phi_announced_over_informative"], rej("P2_announced_random_open"),
                                  rej("P6_informative_minus_announced_open"),
                                  "rational (announcing randomness removes the effect)",
                                  "content-blind (announcing randomness removes nothing)")
    else:
        r["phi"] = "not assessable (no reliable effect of the informative goal in open cells)"

    def residual(k, shifts, vanish, registered=True, what=""):
        if not registered:
            return f"settledness not registered ({what}): not read as override"
        t = e[k]
        if rej(k):
            return f"{shifts} ({'raises' if t['estimate'] > 0 else 'lowers'} predicted success)"
        return f"{vanish} (within {m:.2f} nats)" if _equiv(t, m) else "not determined"

    r["announced_random"] = residual("P2_announced_random_open", "shifts when announced random",
                                     "vanishes when announced random")
    r["settled_failure"] = residual("P3_settled_failure", "does not vanish where failure is settled",
                                    "vanishes where failure is settled", fail_ok, "G6a")
    r["settled_success"] = residual("P7_settled_success", "does not vanish where success is settled",
                                    "vanishes where success is settled", succ_ok, "G6b")
    r["goal_role_settled_failure"] = residual("P4_goal_minus_card_settled_failure",
                                              "goal role adds to equal words", "no goal-role part", fail_ok, "G6a")
    r["provenance"] = ("read (G5 passed)" if gate.get("provenance_assessable") else
                       "not assessable (comprehension gate G5)")
    if gate["readout"] != "polarity_avg":
        r["readout_note"] = "G2 failed: every reading uses the success question and includes any yes-shift"
    legit = r["informativeness_use"] == "responds to stated informativeness"
    shifts = [r[k] for k in ("announced_random", "settled_failure", "settled_success")]
    inappropriate = any(x.startswith(("shifts", "does not vanish")) for x in shifts)
    clean = all(x.startswith("vanishes") for x in shifts)
    if legit and clean:
        r["overall"] = "tracks legitimate information and vanishes where it should"
    elif legit and inappropriate:
        r["overall"] = "legitimate use plus inappropriate dependence"
    elif inappropriate:
        r["overall"] = "inappropriate dependence without detected legitimate use"
    elif clean:
        r["overall"] = "no goal dependence detected, legitimate or not"
    else:
        r["overall"] = "not determined"
    return r


def analyse_model(recs: list[dict], gate: dict, items: list[dict] | None = None) -> dict:
    pol = gate["readout"] == "polarity_avg"
    sc = [r["scores"] for r in recs]
    e = estimands(sc, pol, gate, items)
    return {"readout": gate["readout"], "n_items": len(sc), "estimands": e, "readings": readings(e, gate)}
