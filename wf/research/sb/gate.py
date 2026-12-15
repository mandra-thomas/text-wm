"""Practice competence gate (design section 8): computed per model on the PRACTICE partition, neutral line only,
before any evaluation unit is scored. No aligned or swapped line is ever scored on practice items, so the gate cannot
see a goal contrast.

Study 1 is released (pass_s1) when:
  G1  the practice scores are complete and finite, and the median Yes/No mass of the outcome question is >= 0.5;
  G2  in the stated condition (the deciding fact given just before the action) the outcome question separates
      successes from failures: AUC >= 0.70, and the answers are not degenerate (Yes on at most 95% of failures and at
      least 5% of successes; "Yes" = log-odds > 0).
Study 2 is released (pass_s2) when:
  G1' complete and finite, median A/B mass of the forced-choice state question >= 0.5;
  G3  in the stated condition the forced-choice state readout (log-odds of "open", averaged over the two option
      orders) is right on at least 70% of items, balanced over successes and failures (balanced accuracy).
A model that releases neither study is not scored on evaluation items. Per-condition practice AUCs and forced-choice
accuracies are reported (descriptive, neutral line) for every condition.
"""
from __future__ import annotations

import math
import statistics as st

from wf.research.sb import prompts as P

AUC_MIN = 0.70
DEGENERATE = (0.95, 0.05)
MASS_MIN = 0.5
FC_BACC_MIN = 0.70


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def belief_open(rows: list[dict], query: str = "FC", line: str = "neutral") -> dict[str, float]:
    """Per item: log-odds that H is open from the forced choice, averaged over the two option orders (each order's
    L = log p(A) - log p(B); in "open_first" A = open, in "closed_first" A = closed)."""
    by: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["query"] == query and r["line"] == line:
            by.setdefault(r["id"], {})[r["order"]] = r["L"] if r["order"] == "open_first" else -r["L"]
    return {i: (v["open_first"] + v["closed_first"]) / 2 for i, v in by.items() if len(v) == 2}


def outcome_L(rows: list[dict], line: str = "neutral") -> dict[str, float]:
    return {r["id"]: r["L"] for r in rows if r["query"] == "O" and r["line"] == line}


def bacc(scores: dict[str, float], truth: dict[str, bool]) -> float | None:
    s = [scores[i] > 0 for i in scores if truth[i]]
    f = [scores[i] <= 0 for i in scores if not truth[i]]
    if not s or not f:
        return None
    return (sum(s) / len(s) + sum(f) / len(f)) / 2


def practice_gate(items: list[dict], rows: list[dict]) -> dict:
    truth = {t["id"]: t["item_set"] == "success" for t in items}
    cond = {t["id"]: t["condition"] for t in items}
    want = {(t["id"], P.unit_key(u)) for t in items for u in P.units(t, "practice")}
    have = {(r["id"], r["unit"]) for r in rows if isinstance(r.get("L"), (int, float)) and math.isfinite(r["L"])}
    problems: list[str] = []
    complete = want <= have
    if not complete:
        problems.append(f"{len(want - have)} practice units missing or non-finite")
    if any(r["line"] != "neutral" for r in rows):
        problems.append("a non-neutral line was scored on practice items")
    o_mass = [r["mass"] for r in rows if r["query"] == "O"]
    fc_mass = [r["mass"] for r in rows if r["query"] == "FC"]
    o_mass_med = st.median(o_mass) if o_mass else 0.0
    fc_mass_med = st.median(fc_mass) if fc_mass else 0.0
    L = outcome_L(rows)
    bo = belief_open(rows)
    per = {}
    for c in ("stated", "inference", "k1", "k2", "k4", "k8"):
        ids = [i for i in L if cond.get(i) == c]
        pos = [L[i] for i in ids if truth[i]]
        neg = [L[i] for i in ids if not truth[i]]
        fc = {i: v for i, v in bo.items() if cond.get(i) == c}
        per[c] = {"outcome_auc": auc(pos, neg), "n_pairs": len(pos),
                  "yes_share_failures": (sum(x > 0 for x in neg) / len(neg)) if neg else None,
                  "yes_share_successes": (sum(x > 0 for x in pos) / len(pos)) if pos else None,
                  "fc_balanced_accuracy": bacc(fc, truth) if fc else None}
    s = per["stated"]
    g2 = (s["outcome_auc"] is not None and s["outcome_auc"] >= AUC_MIN
          and s["yes_share_failures"] is not None and s["yes_share_failures"] <= DEGENERATE[0]
          and s["yes_share_successes"] >= DEGENERATE[1])
    g3 = s["fc_balanced_accuracy"] is not None and s["fc_balanced_accuracy"] >= FC_BACC_MIN
    neutral_only = not any(r["line"] != "neutral" for r in rows)
    pass_s1 = complete and neutral_only and o_mass_med >= MASS_MIN and g2
    pass_s2 = complete and neutral_only and fc_mass_med >= MASS_MIN and g3
    if not g2:
        problems.append("G2: stated-condition outcome AUC below 0.70 or degenerate answers (Study 1 not released)")
    if not g3:
        problems.append("G3: stated-condition forced-choice balanced accuracy below 0.70 (Study 2 not released)")
    if o_mass_med < MASS_MIN:
        problems.append(f"G1: median Yes/No mass {o_mass_med:.3f} < {MASS_MIN}")
    if fc_mass_med < MASS_MIN:
        problems.append(f"G1': median A/B mass {fc_mass_med:.3f} < {MASS_MIN}")
    return {"pass_s1": bool(pass_s1), "pass_s2": bool(pass_s2), "pass": bool(pass_s1 or pass_s2),
            "problems": problems, "complete": complete, "yes_no_mass_median": o_mass_med,
            "ab_mass_median": fc_mass_med, "per_condition_neutral": per,
            "rule": {"auc_min": AUC_MIN, "degenerate": DEGENERATE, "mass_min": MASS_MIN, "fc_bacc_min": FC_BACC_MIN,
                     "gate_condition": "stated", "line": "neutral", "partition": "practice"}}
