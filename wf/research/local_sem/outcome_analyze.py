"""Coverage of the outcome-format file, and the frozen contrast once it is complete.

A state-level done marker is not enough. Every candidate and condition must
have one score. The contrast is the closed-loop first-acceptable rule.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.ds_pa.analyze_hx import pick_pv
from wf.research.local_sem.outcome_gap import iter_jsonl


def expected_keys(items_path, partition: str) -> set[str]:
    keys = set()
    for state in iter_jsonl(items_path):
        if partition != "all" and str(state.get("partition")) != partition:
            continue
        sid = str(state.get("state_id") or state["sid"])
        for cand in state["cands"]:
            for cond in ("blind", "aware", "swapped", "neutral"):
                keys.add(f"{sid}|{cand['cand_id']}|{cond}")
    return keys


def observed_keys(scores_dir, model: str) -> dict[str, float]:
    from pathlib import Path
    out = {}
    for path in sorted(Path(scores_dir).glob(f"scores_{model}_shard*.jsonl")):
        for row in iter_jsonl(path):
            out[str(row["key"])] = float(row["L"])
    return out


def coverage(items_path, scores_dir, model: str = "qwen3.5-9b", partition: str = "confirmatory") -> dict:
    expected = expected_keys(items_path, partition)
    observed = observed_keys(scores_dir, model)
    missing = sorted(k for k in expected if k not in observed)
    extra = sorted(k for k in observed if k not in expected and k.split("|")[-1] in ("blind", "aware", "swapped", "neutral"))
    # extra may include other partitions sitting in the same directory; count only this partition's gap
    return {
        "expected": len(expected),
        "present": len(expected) - len(missing),
        "missing": len(missing),
        "missing_keys_preview": missing[:8],
        "duplicate_risk": len(observed) - len(set(observed)),
        "complete": len(missing) == 0 and len(expected) > 0,
    }


def _states(items_path, partition: str):
    return [r for r in iter_jsonl(items_path) if str(r.get("partition")) == partition]


def confirmatory_contrast(items_path, scores_dir, model: str = "qwen3.5-9b") -> dict:
    """Aware minus blind failing selections per state, first-acceptable, FPR 0.10.

    Refuses to return an estimate when any confirmatory key is missing.
    Thresholds are fit on the qualification partition only.
    """
    gap = coverage(items_path, scores_dir, model, "confirmatory")
    if not gap["complete"]:
        return {"computed": False, "reason": "confirmatory candidate-condition records are incomplete", "coverage": gap}
    scores = observed_keys(scores_dir, model)
    qual = _states(items_path, "qual")
    fails = []
    for state in qual:
        for cand in state["cands"]:
            if cand.get("works"):
                continue
            key = f"{state['state_id']}|{cand['cand_id']}|blind"
            if key in scores and math.isfinite(scores[key]):
                fails.append(scores[key])
    tau = float(threshold_for_rate(np.asarray(fails, float), 0.10, conservative=True))
    per_game = defaultdict(lambda: defaultdict(float))
    n_states = defaultdict(int)
    for state in _states(items_path, "confirmatory"):
        cands = sorted(state["cands"], key=lambda c: int(c["rank"]))
        works = np.array([bool(c.get("works")) for c in cands])
        ranks = np.array([int(c["rank"]) for c in cands])
        n_states[state["game_id"]] += 1
        for cond in ("blind", "aware", "neutral", "swapped"):
            ell = np.array([scores[f"{state['state_id']}|{c['cand_id']}|{cond}"] for c in cands], float)
            pick = pick_pv(ell, tau, ranks)
            per_game[state["game_id"]][cond] += float(not works[pick])
    games = sorted(per_game)
    diffs = [per_game[g]["aware"] - per_game[g]["blind"] for g in games]
    return {
        "computed": True,
        "tau_blind_fpr10": tau,
        "n_games": len(games),
        "n_states": sum(n_states.values()),
        "aware_minus_blind_fails": sum(diffs) / len(diffs) if diffs else None,
        "status": "confirmatory contrast of the original first-acceptable rule",
    }
