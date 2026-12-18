"""Fixed-trajectory screen of fallback and candidate-list policies.

Uses archived DepDAG yes/no scores. Development games are split by a frozen
hash into a threshold-fit half and a policy-selection half. The confirmatory
partition was already inspected, so any number on it is exploratory.

An empty acceptance set that abstains is counted as an abstention, not as a
saved action. Oracle candidate filters are diagnostic, not a deployable proposer.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict

import numpy as np

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.local_sem.outcome_gap import iter_jsonl


def dev_half(game_id: str) -> str:
    digest = hashlib.sha256(f"local-sem-dev|{game_id}".encode()).digest()
    return "fit" if digest[0] % 2 == 0 else "select"


def load_scores(directory, model: str) -> dict[tuple[str, str, str], float]:
    from pathlib import Path
    out = {}
    for path in sorted(Path(directory).glob(f"scores_{model}_shard*.jsonl")):
        for r in iter_jsonl(path):
            out[(str(r["state_id"]), str(r["cand_id"]), str(r["cond"]))] = float(r["L"])
    return out


def tau_at_fpr(failure_scores: list[float], fpr: float = 0.20) -> float:
    """Nearest-rank quantile so about `fpr` of the failure scores are >= tau."""
    if not failure_scores:
        raise ValueError("no failure scores to set a threshold")
    ordered = sorted(failure_scores)
    # index of the smallest score that still leaves about `fpr` of the mass at or above it
    rank = int((1.0 - fpr) * len(ordered))
    rank = min(max(rank, 0), len(ordered) - 1)
    return ordered[rank]


def _filter(cands: list[dict], mode: str) -> list[dict]:
    if mode == "full":
        return list(cands)
    if mode == "drop_infeasible":
        return [c for c in cands if c.get("works")]
    if mode == "drop_useful":
        return [c for c in cands if not (c.get("useful") and c.get("in_goal_chain"))]
    if mode == "drop_unnecessary":
        return [c for c in cands if not (c.get("works") and not c.get("useful"))]
    raise ValueError(mode)


def _value(scores: dict, state_id: str, cand: dict, cond: str):
    key = (state_id, str(cand["cand_id"]), cond)
    if key not in scores:
        return None
    value = scores[key]
    if value is None or not math.isfinite(float(value)):
        return float("nan")
    return float(value)


def _tau_for(tau, cond: str) -> float:
    if isinstance(tau, dict):
        return float(tau[cond])
    return float(tau)


def choose(cands: list[dict], scores: dict, state_id: str, cond: str, tau, policy: str):
    """Return (candidate or None, fallback, abstain).

    `first_acceptable` is the closed-loop rule: the earliest rank whose score is
    strictly greater than tau, and rank one when that set is empty. A nonfinite
    score is not an acceptance. `blind_gate` uses only the blind score and the
    blind threshold, so the objective does not change the choice.
    """
    if policy == "rank1":
        policy = "first_acceptable"
    order = sorted(cands, key=lambda c: (int(c["rank"]), str(c["cand_id"])))
    if not order:
        return None, False, True
    gate = "blind" if policy == "blind_gate" else cond
    need = {"blind", gate} if policy == "blind_gate" else {cond, "blind"}
    for c in order:
        for which in need:
            if _value(scores, state_id, c, which) is None:
                return "missing"
    limit = _tau_for(tau, gate)

    def accepted(c) -> bool:
        value = _value(scores, state_id, c, gate)
        return value is not None and math.isfinite(value) and value > limit

    if policy in ("first_acceptable", "blind_gate"):
        for c in order:
            if accepted(c):
                return c, False, False
        return order[0], True, False
    if policy == "abstain":
        for c in order:
            if accepted(c):
                return c, False, False
        return None, False, True
    raise ValueError(policy)


def _mean(xs: list[float]) -> float | None:
    return None if not xs else sum(xs) / len(xs)


def summarize(records: list[dict]) -> dict:
    def col(name):
        return _mean([r[name] for r in records])

    return {
        "n_states": len(records),
        "works": col("works"),
        "useful": col("useful"),
        "infeasible": col("infeasible"),
        "fallback": col("fallback"),
        "abstain": col("abstain"),
    }


def _paired(records_a: list[dict], records_b: list[dict], field: str, seed: int = 20261218) -> dict:
    by_a = {r["state_id"]: r for r in records_a}
    games = defaultdict(list)
    diffs = []
    for r in records_b:
        if r["state_id"] not in by_a:
            continue
        d = r[field] - by_a[r["state_id"]][field]
        diffs.append(d)
        games[r["game_id"]].append(d)
    if not diffs:
        return {"estimate": None, "lo": None, "hi": None}
    point = sum(diffs) / len(diffs)
    names = list(games)
    rng = random.Random(seed)
    draws = []
    for _ in range(1000):
        sample = [names[rng.randrange(len(names))] for _ in names]
        flat = [x for g in sample for x in games[g]]
        if flat:
            draws.append(sum(flat) / len(flat))
    draws.sort()
    return {
        "estimate": point,
        "lo": draws[int(0.025 * (len(draws) - 1))] if draws else None,
        "hi": draws[int(0.975 * (len(draws) - 1))] if draws else None,
        "n_states": len(diffs),
        "n_games": len(names),
    }


POLICIES = ("first_acceptable", "blind_gate", "abstain")
COMPOSITIONS = ("full", "drop_infeasible", "drop_useful", "drop_unnecessary")


def screen(states: list[dict], scores: dict, tau: float, policy: str, composition: str, cond: str) -> list[dict]:
    out = []
    for st in states:
        cands = _filter(st["cands"], composition)
        picked = choose(cands, scores, str(st["state_id"]), cond, tau, policy)
        if picked == "missing":
            continue
        cand, fallback, abstain = picked
        if cand is None:
            out.append({
                "state_id": st["state_id"], "game_id": st["game_id"],
                "works": 0.0, "useful": 0.0, "infeasible": 0.0,
                "fallback": float(fallback), "abstain": 1.0,
            })
            continue
        works = bool(cand.get("works"))
        out.append({
            "state_id": st["state_id"], "game_id": st["game_id"],
            "works": float(works), "useful": float(bool(cand.get("useful"))),
            "infeasible": float(not works),
            "fallback": float(fallback), "abstain": float(abstain),
        })
    return out


def fit_taus(states: list[dict], scores: dict, conds: tuple[str, ...] = ("blind", "aware", "neutral", "swapped")) -> dict[str, float]:
    """Condition-specific FPR 0.10 thresholds, the project's conservative rule."""
    out = {}
    for cond in conds:
        fails = []
        for st in states:
            for cand in st["cands"]:
                if cand.get("works"):
                    continue
                value = _value(scores, str(st["state_id"]), cand, cond)
                if value is not None and math.isfinite(value):
                    fails.append(value)
        out[cond] = float(threshold_for_rate(np.asarray(fails, float), 0.10, conservative=True))
    return out


def select_policy(states: list[dict], scores: dict, tau) -> dict:
    """Pick a deployable rule on the selection half.

    The score is not the aware-minus-blind gap. A rule that makes both the
    aware and the blind verifier worse is rejected. Abstention is reported
    and is not treated as a completed action. No archived field is a utility
    estimator separate from the feasibility score, so none is invented.
    """
    rows = {}
    for policy in POLICIES:
        aware = screen(states, scores, tau, policy, "full", "aware")
        blind = screen(states, scores, tau, policy, "full", "blind")
        neutral = screen(states, scores, tau, policy, "full", "neutral")
        rows[policy] = {
            "aware": summarize(aware),
            "blind": summarize(blind),
            "neutral": summarize(neutral),
        }
    base = rows["first_acceptable"]
    if base["aware"]["works"] is None or base["blind"]["works"] is None:
        return {
            "chosen": None,
            "reason": "score file has no complete rows for these states",
            "table": rows,
            "eligible": [],
        }
    eligible = []
    for policy, rec in rows.items():
        worse_both = (
            rec["aware"]["works"] < base["aware"]["works"] - 1e-12
            and rec["blind"]["works"] < base["blind"]["works"] - 1e-12
        )
        blind_useful_ok = rec["blind"]["useful"] + 1e-12 >= base["blind"]["useful"] - 0.02
        if blind_useful_ok and not worse_both:
            eligible.append(policy)
    if not eligible:
        chosen = "first_acceptable"
        reason = "no alternative kept the blind verifier; the original rule stays"
    else:
        def key(policy: str):
            rec = rows[policy]
            return (
                -rec["blind"]["useful"],
                rec["aware"]["infeasible"],
                rec["blind"]["infeasible"],
                policy != "first_acceptable",
            )
        chosen = min(eligible, key=key)
        reason = "selected on absolute development performance, not on the contrast"
    return {"chosen": chosen, "reason": reason, "table": rows, "eligible": eligible}
