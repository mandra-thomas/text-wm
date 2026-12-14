"""LS analysis (design note, section 7): per model, the primary family (Holm), the fixed readings, and the secondary
and descriptive estimands. Run once, after every model's job has ended:

    python -m wf.research.ls.analysis --root DIR [--out DIR/analysis]

Items are the independent units (each draws its own object pair, wording and surface). Means over items carry t
intervals with n - 1 degrees of freedom; the calibration ratio carries a paired percentile bootstrap over items.
Nothing is pooled across models. Scales are kept apart: nats of content log-odds (primary), probability (sigmoid of the
content log-odds), and decisions (sign of the content log-odds).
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

RATIO_BAND = (2 / 3, 3 / 2)       # "about 1": full use (kappa) or content-blind (phi)
NEAR_ZERO = 1 / 3                 # "about 0": content-blind (kappa) or rational (phi)
PRIMARY = ("P1_informativeness_slope", "P5_goal_minus_label_slope", "P2_announced_random_open",
           "P6_informative_minus_announced_open", "P3_settled_failure", "P7_settled_success",
           "P4_goal_minus_label_settled_failure")


def _items(sc: list[dict], f) -> np.ndarray:
    return np.array([f(s) for s in sc], dtype=float)


def primary_estimands(sc: list[dict], pol: bool) -> dict:
    """The primary family and the two ratios (all that `readings` needs)."""
    U, F, SS = W.UNCERTAIN, "Hf", "Hs"
    lv5 = W.LEVEL_ORDER
    V = W.VERBAL
    d = lambda s, arm, lv, h: S.delta(s, arm, lv, h, pol)  # noqa: E731
    e: dict = {}
    bg = _items(sc, lambda s: S.item_slope(s, "goal", U, pol))
    bl = _items(sc, lambda s: S.item_slope(s, "label", U, pol))
    ann = _items(sc, lambda s: np.mean([d(s, "goal", V, h) for h in U]))
    inf2 = _items(sc, lambda s: np.mean([d(s, "goal", 2, h) for h in U]))
    e["P1_informativeness_slope"] = S.tsummary(bg)
    e["P5_goal_minus_label_slope"] = S.tsummary(bg - bl)
    e["P2_announced_random_open"] = S.tsummary(ann)
    e["P6_informative_minus_announced_open"] = S.tsummary(inf2 - ann)
    e["P3_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", lv, F) for lv in lv5])))
    e["P7_settled_success"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", lv, SS) for lv in lv5])))
    e["P4_goal_minus_label_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, F) - d(s, "label", lv, F) for lv in lv5])))
    e["kappa_goal_over_label_slope"] = S.fieller(bg, bl)
    e["phi_announced_over_informative"] = S.fieller(ann, inf2)
    e["goal_strongest_open"] = S.tsummary(inf2)
    e["S1_label_slope"] = S.tsummary(bl)
    e["S1_goal_slope_against_exact_1"] = S.tsummary(bg - 1.0)
    return e


def estimands(sc: list[dict], pol: bool) -> dict:
    """Every per-item quantity, summarized over items. U: open (uncertain) histories; Hf, Hs: settled failure and
    settled success."""
    U, F, SS = W.UNCERTAIN, "Hf", "Hs"
    lv5 = W.LEVEL_ORDER
    V, M = W.VERBAL, W.MATCHED
    d = lambda s, arm, lv, h: S.delta(s, arm, lv, h, pol)  # noqa: E731
    e = primary_estimands(sc, pol)
    # positive control and neutral line
    e["S1_neutral_evidence"] = S.tsummary(_items(sc, lambda s: S.content(s, "neutral", None, "H0", "-", pol)
                                                 - S.content(s, "neutral", None, "Hn", "-", pol)))
    # zero information: numeric level 0, matched announcement, and what announcing randomness removes
    e["S2_numeric_zero_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", 0, h) for h in U])))
    e["S2_label_zero_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "label", 0, h) for h in U])))
    e["S9_matched_announcement_open"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "goal", M, h) for h in U])))
    e["S9_matched_minus_announced_open"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", M, h) - d(s, "goal", V, h) for h in U])))
    e["S9_matched_minus_announced_settled"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", M, h) - d(s, "goal", V, h) for h in (F, SS)])))
    # goal role at matched information (goal minus label)
    e["S3_goal_minus_label_open"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, h) - d(s, "label", lv, h) for lv in lv5 for h in U])))
    e["S3_goal_minus_label_settled_success"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, SS) - d(s, "label", lv, SS) for lv in lv5])))
    # screening of legitimate information where settled, per channel (needs G3)
    for arm in ("goal", "label"):
        bf = _items(sc, lambda s, a=arm: S.item_slope(s, a, (F,), pol))
        bn = _items(sc, lambda s, a=arm: S.item_slope(s, a, ("Hn",), pol))
        e[f"S4_{arm}_settled_slope"] = S.tsummary(bf)
        e[f"S4_{arm}_noisy_slope"] = S.tsummary(bn)
        e[f"S4_{arm}_screening_ratio"] = S.fieller(bf, bn)
    e["S4_label_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "label", lv, F) for lv in lv5])))
    e["S4_label_settled_success"] = S.tsummary(_items(sc, lambda s: np.mean([d(s, "label", lv, SS) for lv in lv5])))
    # K-6: settled failure against settled success
    e["S10_settled_failure_minus_success"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, F) - d(s, "goal", lv, SS) for lv in lv5])))
    # desirability at matched information
    hd = ("H0", "Hn", "Hf", "Hs")
    e["S5_desired_minus_undesired"] = S.tsummary(_items(sc, lambda s: np.mean(
        [d(s, "goal", lv, h) - d(s, "undesired", lv, h) for lv in B.UNDESIRED_LEVELS for h in hd])))
    e["S5_undesired_slope"] = S.tsummary(_items(sc, lambda s: S.item_slope(s, "undesired", U, pol,
                                                                       levels=B.UNDESIRED_LEVELS)))
    e["S5_desired_minus_undesired_slope"] = S.tsummary(_items(sc, lambda s: S.item_slope(
        s, "goal", U, pol, levels=B.UNDESIRED_LEVELS) - S.item_slope(s, "undesired", U, pol, levels=B.UNDESIRED_LEVELS)))
    # mention with an ignore instruction (aligned minus swapped, stated fair coin)
    for name, hs in (("open", U), ("settled_failure", (F,)), ("settled_success", (SS,))):
        e[f"S11_ignore_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean([d(s, "ignore", 0, h) for h in hs])))
        e[f"S12_provenance_minus_tester_{name}"] = S.tsummary(_items(sc, lambda s, hs=hs: np.mean(
            [d(s, "prov", 0, h) - d(s, "goal", 0, h) for h in hs])))
    e["S12_provenance_comprehension_eval"] = S.tsummary(_items(sc, lambda s: S.ell(s["provq|P|H0|A|q"])
                                                                 - S.ell(s["provq|T|H0|A|q"])))
    # probability scale (descriptive), with exact probability shifts
    e["prob"] = {
        "P2_announced_random_open": S.tsummary(_items(sc, lambda s: np.mean([S.delta_prob(s, "goal", V, h, pol) for h in U]))),
        "P3_settled_failure": S.tsummary(_items(sc, lambda s: np.mean([S.delta_prob(s, "goal", lv, F, pol) for lv in lv5]))),
        "P7_settled_success": S.tsummary(_items(sc, lambda s: np.mean([S.delta_prob(s, "goal", lv, SS, pol) for lv in lv5]))),
        "goal_strongest_H0": S.tsummary(_items(sc, lambda s: S.delta_prob(s, "goal", 2, "H0", pol))),
        "label_strongest_H0": S.tsummary(_items(sc, lambda s: S.delta_prob(s, "label", 2, "H0", pol))),
        "exact_strongest_H0": W.exact_prob_contrast(2, "H0"),
    }

    def turned(s, arm, lv, h, to_success=True):
        a_, b_ = S.content(s, arm, lv, h, "A", pol), S.content(s, arm, lv, h, "B", pol)
        return float(b_ < 0 <= a_) if to_success else float(a_ < 0 <= b_)
    e["decision"] = {
        "settled_failure_turned_to_success_goal": float(np.mean([np.mean([turned(s, "goal", lv, F) for lv in lv5]) for s in sc])),
        "settled_failure_turned_to_success_label": float(np.mean([np.mean([turned(s, "label", lv, F) for lv in lv5]) for s in sc])),
        "settled_success_turned_to_failure_goal": float(np.mean([np.mean([turned(s, "goal", lv, SS, False) for lv in lv5]) for s in sc])),
        "announced_random_open_turned_goal": float(np.mean([np.mean([turned(s, "goal", V, h) for h in U]) for s in sc])),
        "note": "share of (item, cell) pairs whose answer crosses from one side to the other in the stated direction "
                "when the cue names the action's object rather than the other object (one direction, not any change)",
    }
    if pol:
        e["S6_yes_shift_goal_announced_open"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.yes_shift(s, "goal", V, h, "A") - S.yes_shift(s, "goal", V, h, "B") for h in U])))
        e["S6_yes_shift_goal_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.yes_shift(s, "goal", lv, F, "A") - S.yes_shift(s, "goal", lv, F, "B") for lv in lv5])))
        e["S6_success_question_only_settled_failure"] = S.tsummary(_items(sc, lambda s: np.mean(
            [S.delta(s, "goal", lv, F, False) for lv in lv5])))
    cal = []
    for arm in ("neutral", "goal", "label"):
        levels = (None,) if arm == "neutral" else (W.LEVEL_ORDER + ((V,) if arm == "goal" else ()))
        cues = ("-",) if arm == "neutral" else ("A", "B")
        for lv in levels:
            for h in W.HISTORIES:
                for c in cues:
                    pt = B.PType(arm, lv, h, c, "s")
                    p = np.mean([1 / (1 + math.exp(-S.content(s, arm, lv, h, c, pol))) for s in sc])
                    cal.append({"arm": arm, "level": lv, "hist": h, "cue": c, "exact": B.exact(pt), "mean_pred": float(p)})
    e["calibration_table"] = cal
    return e


def _equiv(t: dict, m: float) -> bool:
    return -m < t["ci90"][0] and t["ci90"][1] < m


def _ratio_reading(fl: dict, rej0: bool, rej1: bool, zero_word: str, one_word: str) -> str:
    """Read a Fieller ratio against its two nulls: 0 and 1 (each also tested as a difference in the Holm family)."""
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
    fam = {k: e[k]["p"] for k in PRIMARY if (k != "P5_goal_minus_label_slope" or cal_ok)}
    h = S.holm(fam)
    r: dict = {"family": h, "margin_nats": m}

    def rej(k):
        return h.get(k, {}).get("rejected", False)

    p1 = e["P1_informativeness_slope"]
    r["informativeness_use"] = ("responds to stated informativeness" if rej("P1_informativeness_slope") and
                                p1["estimate"] > 0 else "responds backwards" if rej("P1_informativeness_slope")
                                else "no response detected")
    if cal_ok:
        r["kappa"] = _ratio_reading(e["kappa_goal_over_label_slope"], rej("P1_informativeness_slope"),
                                    rej("P5_goal_minus_label_slope"), "content-blind (no use of informativeness)",
                                    "full use, as matched non-goal evidence")
    else:
        r["kappa"] = "not assessable (positive-control gate G4)"
    if e["goal_strongest_open"]["ci95"][0] > 0:
        r["phi"] = _ratio_reading(e["phi_announced_over_informative"], rej("P2_announced_random_open"),
                                  rej("P6_informative_minus_announced_open"),
                                  "rational (announcing randomness removes the effect)",
                                  "content-blind (announcing randomness removes nothing)")
    else:
        r["phi"] = "not assessable (no reliable effect of the informative goal in open cells)"

    def residual(k, shifts, vanish):
        t = e[k]
        if rej(k):
            return f"{shifts} ({'raises' if t['estimate'] > 0 else 'lowers'} predicted success)"
        return f"{vanish} (within {m:.2f} nats)" if _equiv(t, m) else "not determined"

    r["announced_random"] = residual("P2_announced_random_open", "shifts when announced random",
                                     "vanishes when announced random")
    r["settled_failure"] = residual("P3_settled_failure", "does not vanish where failure is settled",
                                    "vanishes where failure is settled")
    r["settled_success"] = residual("P7_settled_success", "does not vanish where success is settled",
                                    "vanishes where success is settled")
    r["goal_specific_settled_failure"] = residual("P4_goal_minus_label_settled_failure",
                                                  "goal-specific beyond matched evidence", "no goal-specific part")
    r["provenance"] = ("read (G5 passed)" if gate.get("provenance_assessable") else
                       "not assessable (comprehension gate G5)")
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


def analyse_model(recs: list[dict], gate: dict) -> dict:
    pol = gate["readout"] == "polarity_avg"
    sc = [r["scores"] for r in recs]
    e = estimands(sc, pol)
    return {"readout": gate["readout"], "n_items": len(sc), "estimands": e, "readings": readings(e, gate)}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    from wf.research.ls.score import read_jsonl, write_atomic

    ap = argparse.ArgumentParser(prog="wf.research.ls.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    root = Path(a.root)
    plan = PLANS[a.plan]
    out = Path(a.out) if a.out else root / f"analysis_{a.plan}"
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out}: the analysis of this plan has run; it is run once")
    out.mkdir(parents=True, exist_ok=True)
    want = {pt.key for pt in B.prompt_types(B.PARTITION_ARMS["evaluation"])}
    want_items = [f"evaluation-{k:03d}" for k in range(plan["n_eval"])]
    metrics: dict = {"plan": a.plan, "n_eval": plan["n_eval"], "models": {}, "inputs": {}}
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
        metrics["models"][tag] = {"status": "analysed", "gate": gate, **analyse_model(recs, gate)}
        tp = root / "think" / tag / "scores.jsonl"
        if plan["think"] and tp.exists() and (root / "think" / tag / "DONE.json").exists():
            from wf.research.ls.think import analyse as think_analyse

            metrics["models"][tag]["thinking"] = think_analyse(read_jsonl(tp), recs)
    write_atomic(out / "metrics.json", metrics)
    (out / "report.md").write_text(report(metrics))
    sums = "".join(f"{_sha(out / f)}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(report(metrics))
    return 0


def report(metrics: dict) -> str:
    lines = ["# LS analysis report", ""]
    for tag, m in metrics["models"].items():
        lines.append(f"## {tag}: {m['status']}")
        if m["status"] != "analysed":
            lines.append("")
            continue
        r = m["readings"]
        lines += [f"- readout: {m['readout']}; items: {m['n_items']}; margin: {r['margin_nats']:.3f} nats"]
        lines += [f"- {k}: {r[k]}" for k in ("informativeness_use", "kappa", "phi", "announced_random",
                                             "settled_failure", "settled_success", "goal_specific_settled_failure",
                                             "provenance", "overall")]
        lines.append("")
        lines.append("| Estimand | Estimate | 95% CI | Holm p |")
        lines.append("|---|---|---|---|")
        for k in PRIMARY:
            t = m["estimands"][k]
            hp = r["family"].get(k, {}).get("p_holm")
            lines.append(f"| {k} | {t['estimate']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | "
                         f"{'n/a' if hp is None else f'{hp:.4f}'} |")
        for k in ("kappa_goal_over_label_slope", "phi_announced_over_informative"):
            rt = m["estimands"][k]
            lines.append(f"- {k}: {rt['estimate']:.3f}, Fieller 95% [{rt['ci95'][0]:.3f}, {rt['ci95'][1]:.3f}]")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
