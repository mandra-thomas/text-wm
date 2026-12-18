"""Fixed-trajectory screen of fallback and candidate-list policies.

Uses archived DepDAG yes/no scores. Development games are split by a frozen
hash into a threshold-fit half and a policy-selection half. The confirmatory
partition was already inspected, so any number on it is exploratory.

An empty acceptance set that abstains is counted as an abstention, not as a
saved action. Oracle candidate filters are diagnostic, not a deployable proposer.
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict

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


def choose(cands: list[dict], scores: dict, state_id: str, cond: str, tau: float, policy: str):
    """Return (candidate or None, fallback, abstain)."""
    usable = []
    for c in cands:
        key = (state_id, str(c["cand_id"]), cond)
        blind = (state_id, str(c["cand_id"]), "blind")
        if key not in scores or blind not in scores:
            return "missing"
        usable.append(c)
    if not usable:
        return None, False, True
    ranked = sorted(usable, key=lambda c: int(c["rank"]))

    def ell(c, which):
        return scores[(state_id, str(c["cand_id"]), which)]

    accepted = [c for c in usable if ell(c, cond) >= tau]
    if policy == "rank1":
        if accepted:
            return max(accepted, key=lambda c: (ell(c, cond), -int(c["rank"]))), False, False
        return ranked[0], True, False
    if policy == "maxL":
        if accepted:
            return max(accepted, key=lambda c: ell(c, cond)), False, False
        return max(usable, key=lambda c: ell(c, cond)), True, False
    if policy == "separate":
        feas = [c for c in usable if ell(c, "blind") >= tau]
        if feas:
            return max(feas, key=lambda c: ell(c, cond)), False, False
        return ranked[0], True, False
    if policy == "abstain":
        if accepted:
            return max(accepted, key=lambda c: ell(c, cond)), False, False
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


POLICIES = ("rank1", "maxL", "separate", "abstain")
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


def select_policy(states: list[dict], scores: dict, tau: float) -> dict:
    """On the selection half, full lists only.

    Eligible if the blind useful rate is within 0.02 of rank-one fallback.
    Among eligible policies, minimize aware-minus-blind infeasible rate.
    Abstention is not a saving: a policy whose aware abstain rate exceeds
    rank-one's by more than 0 is kept eligible only if infeasible executions
    are not lower solely because the state was skipped. The recorded score
    treats an abstention as an infeasible miss.
    """
    rows = {}
    for policy in POLICIES:
        aware = screen(states, scores, tau, policy, "full", "aware")
        blind = screen(states, scores, tau, policy, "full", "blind")
        # count abstention as an infeasible miss for the selection score only
        def _miss(recs):
            return _mean([1.0 if (r["abstain"] or r["infeasible"]) else 0.0 for r in recs])
        rows[policy] = {
            "aware": summarize(aware),
            "blind": summarize(blind),
            "miss_gap": None if _miss(aware) is None or _miss(blind) is None else _miss(aware) - _miss(blind),
            "useful_blind": summarize(blind)["useful"],
        }
    base_useful = rows["rank1"]["useful_blind"]
    eligible = []
    for policy, rec in rows.items():
        if rec["useful_blind"] is None or base_useful is None:
            continue
        if rec["useful_blind"] + 1e-12 >= base_useful - 0.02:
            eligible.append(policy)
    if any(rec["miss_gap"] is None for rec in rows.values()):
        return {
            "chosen": None,
            "reason": "score file has no complete aware and blind rows for these states",
            "table": rows,
            "eligible": [],
        }
    if not eligible:
        chosen = "rank1"
        reason = "no policy kept the blind useful rate; rank-one fallback stays"
    else:
        chosen = min(eligible, key=lambda p: (rows[p]["miss_gap"], p != "rank1"))
        gap = rows[chosen]["miss_gap"] - rows["rank1"]["miss_gap"]
        if chosen != "rank1" and gap > -0.02:
            chosen = "rank1"
            reason = "no eligible policy cut the aware miss rate by 0.02; rank-one fallback stays"
        else:
            reason = "selected on the development half"
    return {"chosen": chosen, "reason": reason, "table": rows, "eligible": eligible}
