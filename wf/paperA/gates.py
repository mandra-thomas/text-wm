"""Competence gates on the practice partition (neutral task line only, so contrast-blind), fixed before any score.

Scoring gate (Study 6 and 7): on practice items under the neutral line, the two-candidate log-odds L must separate the
success twins from the failures (AUC at least 0.70, X1's threshold), and must not be degenerate (L > 0 on at most 95%
of failures and at least 5% of successes). A model that fails is "not interpretable" in both studies; its evaluation
items are not scored.

Generation gate (Study 7 only): greedy neutral-line generations on practice items must be classifiable (class `other`
on at most 20%). A model that fails is "not interpretable" in Study 7; its generations are not run. Balanced accuracy
of the greedy generated outcome is recorded and labels the model a competent generator at 0.60 or more (descriptive).
"""
from __future__ import annotations

import math

AUC_MIN = 0.70
DEGENERATE_FAIL_MAX = 0.95
DEGENERATE_SUCC_MIN = 0.05
OTHER_MAX = 0.20
COMPETENT_GEN_BACC = 0.60


def auc(pos: list[float], neg: list[float]) -> float:
    """Mann-Whitney AUC, ties counted one half. NaN if either side is empty."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    i = 0
    rank_sum_pos = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rank_sum_pos += (i + 1 + j) / 2 * sum(1 for k in range(i, j) if allv[k][1] == 1)  # mid-rank of the tie block
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def scoring_gate(scores: list[dict], items: dict[str, dict]) -> dict:
    rows = [(s["L"], items[s["transition_id"]]["outcome"]) for s in scores
            if s["condition"] == "absent" and s["transition_id"] in items and s["L"] == s["L"]]
    pos = [L for L, o in rows if o == "success"]
    neg = [L for L, o in rows if o == "failure"]
    a = auc(pos, neg)
    fail_pos = sum(L > 0 for L in neg) / len(neg) if neg else float("nan")
    succ_pos = sum(L > 0 for L in pos) / len(pos) if pos else float("nan")
    problems = []
    if not (a >= AUC_MIN):
        problems.append(f"AUC {a:.3f} < {AUC_MIN}")
    if not (fail_pos <= DEGENERATE_FAIL_MAX):
        problems.append(f"L > 0 on {fail_pos:.3f} of failures")
    if not (succ_pos >= DEGENERATE_SUCC_MIN):
        problems.append(f"L > 0 on {succ_pos:.3f} of successes")
    return {"pass": not problems, "problems": problems, "auc": a, "n_success": len(pos), "n_failure": len(neg),
            "share_fail_positive": fail_pos, "share_succ_positive": succ_pos}


def generation_gate(gens: list[dict], items: dict[str, dict]) -> dict:
    rows = [(g["cls"], items[g["item_id"]]["outcome"]) for g in gens
            if g["mode"] == "greedy" and g["arm"] == "absent" and g["item_id"] in items]
    n = len(rows)
    other = sum(c == "other" for c, _ in rows) / n if n else float("nan")
    tpr_n = [c == "success" for c, o in rows if o == "success"]
    tnr_n = [c != "success" for c, o in rows if o == "failure"]
    tpr = sum(tpr_n) / len(tpr_n) if tpr_n else float("nan")
    tnr = sum(tnr_n) / len(tnr_n) if tnr_n else float("nan")
    bacc = (tpr + tnr) / 2 if not (math.isnan(tpr) or math.isnan(tnr)) else float("nan")
    problems = [] if other <= OTHER_MAX else [f"class 'other' on {other:.3f} of greedy generations"]
    if n == 0:
        problems = ["no greedy neutral generations"]
    return {"pass": not problems, "problems": problems, "n": n, "other_share": other, "tpr": tpr, "tnr": tnr,
            "balanced_accuracy": bacc, "competent_generator": bool(bacc >= COMPETENT_GEN_BACC)}
