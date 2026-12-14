"""Scoring the frozen predictions (x34_predictions.md, as corrected by x34_predictions_companion_2026-12-08.md). Only
the companion's credited part: the conditional size predictions and the ordering prediction, by Brier score against
the companion's no-moderator baselines. The calibration-only tables are not implemented. An exploratory test of an
account; it changes no reading, and it has not been applied to any score."""
from __future__ import annotations

P_SIZE, P_ORDER = 0.70, 0.60  # x34_predictions.md §4
ENVS = ("alfworld", "textworld", "tau", "babyai")


def size_predictions(babyai: dict, alfworld_rules: dict) -> list[dict]:
    """babyai / alfworld_rules: model -> {"c1": label, "dz": float, "nats": float}; ALFWorld is the RULES-STATED arm
    (companion §3). Scored for a model only when both readings are "positive"."""
    out = []
    for m in sorted(set(babyai) & set(alfworld_rules)):
        a, b = babyai[m], alfworld_rules[m]
        if a["c1"] != "positive" or b["c1"] != "positive":
            continue
        for scale in ("dz", "nats"):
            out.append({"kind": f"size_{scale}", "model": m, "p": P_SIZE, "baseline": 0.5, "o": int(a[scale] < b[scale])})
    return out


def ordering_prediction(mean_nats: dict[str, float], claim_set: list[str]) -> dict:
    """mean_nats: readable environment -> claim-set mean R2 shift. The event is "BabyAI strictly lowest" (an exact tie
    is a miss); not scorable without BabyAI, without a claim set, or with fewer than three readable environments."""
    if "babyai" not in mean_nats:
        return {"scorable": False, "why": "BabyAI not readable"}
    if not claim_set:
        return {"scorable": False, "why": "claim set empty"}
    if len(mean_nats) < 3:
        return {"scorable": False, "why": "fewer than three readable environments"}
    low = all(mean_nats["babyai"] < v for e, v in mean_nats.items() if e != "babyai")
    return {"scorable": True, "kind": "ordering", "p": P_ORDER, "baseline": 1 / len(mean_nats), "o": int(low)}


def score(preds: list[dict]) -> dict:
    ps = [p for p in preds if p.get("scorable", True)]
    if not ps:
        return {"n": 0, "credited": None, "why": "no scorable binary prediction"}
    b = sum((p["p"] - p["o"]) ** 2 for p in ps) / len(ps)
    b0 = sum((p["baseline"] - p["o"]) ** 2 for p in ps) / len(ps)
    return {"n": len(ps), "brier": b, "brier_baseline": b0, "difference": b - b0, "credited": b < b0, "predictions": ps,
            "caveat": "a hit does not favour the familiarity account over a difficulty account (companion §3)"}
