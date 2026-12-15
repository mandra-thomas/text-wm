"""LS analysis (design note, section 7): per model, the primary family (Holm), the fixed readings, and the secondary
and descriptive estimands.

    python -m wf.research.ls.analysis --root DIR --plan minimal|preferred|expanded [--force-final]

It runs after every model job of the plan has ended (afterany). If any model of the plan is not in a terminal state
(practice gate failed; or evaluation complete for the plan's items and, where the plan asks, the reasoning condition
complete), it writes only `analysis_<plan>/PENDING.json` (statuses, no estimand) and exits 0, so the one allowed
resubmission can finish the plan before any estimate is computed (review finding 2). After that resubmission (the
submit helper passes --force-final), it runs once and reports whatever is unfinished as incomplete.

Items are the independent units. Means over items carry t intervals with n - 1 degrees of freedom; the two ratios carry
Fieller intervals. Nothing is pooled across models. Scales are kept apart: nats of content log-odds (primary); the
probability scale is P(Yes) / (P(Yes) + P(No)) on the success question; decisions are the sign of the content log-odds.
A cluster sensitivity (cluster-robust means over the wording variant that defines each estimand) is reported beside
the primary family.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.ls.frozen import PLANS
from wf.research.ls.models import THINK_MODELS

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


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model_state(root: Path, tag: str, plan: dict) -> str:
    """'gate failed', 'complete', or what is still missing."""
    gp = root / "gates" / f"{tag}.json"
    if not (root / "practice" / tag / "DONE.json").exists() or not gp.exists():
        return "practice or gate missing"
    if not json.loads(gp.read_text())["evaluate"]:
        return "gate failed"
    done = root / "evaluation" / tag / "DONE.json"
    if not done.exists() or not {f"evaluation-{k:03d}" for k in range(plan["n_eval"])} <= set(
            json.loads(done.read_text())["items"]):
        return "evaluation incomplete"
    if plan["think"] and tag in THINK_MODELS and not (root / "think" / tag / "DONE.json").exists():
        return "reasoning condition incomplete"
    return "complete"


def main(argv=None) -> int:
    from wf.research.ls.score import load_partition, read_jsonl, write_atomic

    ap = argparse.ArgumentParser(prog="wf.research.ls.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--out", default="")
    ap.add_argument("--force-final", action="store_true", help="after the one resubmission: analyse whatever exists")
    a = ap.parse_args(argv)
    root = Path(a.root)
    plan = PLANS[a.plan]
    out = Path(a.out) if a.out else root / f"analysis_{a.plan}"
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out}: the analysis of this plan has run; it is run once")
    out.mkdir(parents=True, exist_ok=True)
    states = {tag: model_state(root, tag, plan) for tag in plan["models"]}
    if not a.force_final and any(s not in ("complete", "gate failed") for s in states.values()):
        write_atomic(out / "PENDING.json", {"plan": a.plan, "states": states,
                                            "note": "no estimand computed; resubmit the unfinished models once"})
        print(json.dumps(states, indent=1))
        return 0
    want = {pt.key for pt in B.prompt_types(B.PARTITION_ARMS["evaluation"])}
    want_items = [f"evaluation-{k:03d}" for k in range(plan["n_eval"])]
    item_meta = {t["id"]: t for t in load_partition(root, "evaluation")}
    metrics: dict = {"plan": a.plan, "n_eval": plan["n_eval"], "states": states, "models": {}, "inputs": {}}
    for tag in plan["models"]:
        gp = root / "gates" / f"{tag}.json"
        if not gp.exists():
            metrics["models"][tag] = {"status": "not run"}
            continue
        gate = json.loads(gp.read_text())
        metrics["inputs"][str(gp.relative_to(root))] = _sha(gp)
        if not gate["evaluate"]:
            metrics["models"][tag] = {"status": "not assessable (competence)", "gate": gate}
            continue
        d = root / "evaluation" / tag
        if not (d / "DONE.json").exists():
            metrics["models"][tag] = {"status": "incomplete (no DONE.json)", "gate": gate}
            continue
        done = json.loads((d / "DONE.json").read_text())
        if _sha(d / "scores.jsonl") != done["scores_sha256"]:
            raise SystemExit(f"{d}: scores changed after DONE.json")
        recs = read_jsonl(d / "scores.jsonl")
        if {r["item"] for r in recs} != set(done["items"]) or any(set(r["scores"]) != want for r in recs):
            raise SystemExit(f"{d}: items or prompt sets differ from DONE.json")
        if not set(want_items) <= set(done["items"]):
            metrics["models"][tag] = {"status": "incomplete (fewer items than the plan)", "gate": gate}
            continue
        recs = sorted((r for r in recs if r["item"] in set(want_items)), key=lambda r: r["item"])
        metrics["inputs"][str((d / "scores.jsonl").relative_to(root))] = done["scores_sha256"]
        metrics["models"][tag] = {"status": "analysed", "gate": gate,
                                  **analyse_model(recs, gate, [item_meta[r["item"]] for r in recs])}
        tp = root / "think" / tag
        if plan["think"] and tag in THINK_MODELS:
            if (tp / "DONE.json").exists():
                from wf.research.ls.think import analyse as think_analyse

                metrics["models"][tag]["thinking"] = think_analyse(read_jsonl(tp / "scores.jsonl"), recs)
            else:
                metrics["models"][tag]["thinking"] = {"status": "incomplete"}
    write_atomic(out / "metrics.json", metrics)
    (out / "report.md").write_text(report(metrics))
    sums = "".join(f"{_sha(out / f)}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(report(metrics))
    return 0


def report(metrics: dict) -> str:
    lines = ["# LS analysis report", "", f"Plan {metrics['plan']}, {metrics['n_eval']} evaluation items.", ""]
    for tag, m in metrics["models"].items():
        lines.append(f"## {tag}: {m['status']}")
        if m["status"] != "analysed":
            lines.append("")
            continue
        r = m["readings"]
        lines += [f"- readout: {m['readout']}; items: {m['n_items']}; margin: {r['margin_nats']:.3f} nats"]
        lines += [f"- {k}: {r[k]}" for k in ("informativeness_use", "slopes", "kappa", "phi", "announced_random",
                                             "settled_failure", "settled_success", "goal_role_settled_failure",
                                             "provenance", "overall") + (("readout_note",) if "readout_note" in r else ())]
        lines += ["", "| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |", "|---|---|---|---|---|"]
        cs = m["estimands"].get("cluster_sensitivity", {})
        for k in PRIMARY:
            t = m["estimands"][k]
            hp = r["family"].get(k, {}).get("p_holm")
            c = cs.get(k, {}).get("ci95")
            lines.append(f"| {k} | {t['estimate']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | "
                         f"{'n/a' if hp is None else f'{hp:.4f}'} | "
                         f"{'n/a' if c is None else f'[{c[0]:+.3f}, {c[1]:+.3f}]'} |")
        for k in ("kappa_goal_over_label_slope", "phi_announced_over_informative"):
            rt = m["estimands"][k]
            lines.append(f"- {k}: {rt['estimate']:.3f}, Fieller 95% [{rt['ci95'][0]:.3f}, {rt['ci95'][1]:.3f}]")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
