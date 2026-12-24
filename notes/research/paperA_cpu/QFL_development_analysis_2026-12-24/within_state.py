"""Descriptive QFL development supplement, independent of admission.

At 2b75c123233082d4febe9223a889e92234dc440c see the QFL design §6,
wf/research/ds_pa/analyze_dspa.py:321-345 (mixed steps and grouping),
and wf/research/ds/existing_data.py:117-126 (tie-aware AUROC).
Run from the repository root with PYTHONPATH=. and redirect stdout to JSON.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from wf.research.ds.existing_data import auroc_exact


def summarize(traces):
    games, states = {}, []
    for game, trace in sorted(traces.items()):
        mixed = []
        for step in trace:
            y = np.asarray(step["feas"], dtype=bool)
            if not (y.any() and (~y).any()):
                continue
            score = np.asarray(step["L"]["blind"], dtype=float)
            if len(step["cands"]) != len(y) or score.shape != y.shape or not np.isfinite(score).all():
                raise ValueError(f"Incomplete mixed step in {game}")
            mixed.append(auroc_exact(score, y))
        if not mixed:
            raise ValueError(f"No mixed steps for {game}")
        games[game] = {"n_mixed": len(mixed), "auroc": float(np.mean(mixed))}
        states.extend(mixed)
    return {"n_games": len(games), "n_mixed": len(states),
            "equal_game_mean": float(np.mean([g["auroc"] for g in games.values()])),
            "equal_step_mean": float(np.mean(states)), "by_game": games}


def fixture():
    # Game A has a win and a tie, game B has a loss. Ignore an unmixed step.
    def step(scores):
        return {"feas": [True, False], "cands": ["a", "b"], "L": {"blind": scores}}
    test = summarize({"A": [step([1, 0]), step([2, 2]), {"feas": [True]}],
                      "B": [step([0, 1])]})
    if (test["n_mixed"], test["equal_game_mean"], test["equal_step_mean"]) != (3, 0.375, 0.5):
        raise AssertionError(test)
    try:
        summarize({"A": [step([1])]})
    except ValueError:
        return
    raise AssertionError("Incomplete scores accepted")


def main():
    fixture()
    base = Path(__file__).resolve().parent / "runs" / "qfl_dev" / "qwen3.5-9b"
    path = base / "episodes_shard0.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != json.loads((base / "DONE.json").read_text())["files_sha256"][path.name]:
        raise ValueError("Episode hash mismatch")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {f"qfl_dev_{mode}_d{d}_{i:03d}" for mode in ("expl", "hist")
                for d in (2, 3, 4) for i in range(10)}
    result = {"model": "qwen3.5-9b", "phase": "dev", "episode_sha256": digest}
    for arm, readout in (("out_blind", "outcome"), ("yn_blind", "yesno")):
        rows = [r for r in records if r["arm"] == arm]
        if len(rows) != len(expected) or {r["game_id"] for r in rows} != expected:
            raise ValueError("Unexpected game coverage")
        for r in rows:
            if (r["model"], r["phase"], r["line"], r["readout"], r["seed"]) != (
                    result["model"], "dev", "blind", readout, 31221001):
                raise ValueError("Unexpected episode identity")
            if len(r["trace"]) != r["n_decision_steps"] or sum(
                    len(set(s["feas"])) == 2 for s in r["trace"]) != r["n_mixed_steps"]:
                raise ValueError("Decision counts disagree with traces")
        result[arm] = summarize({r["game_id"]: r["trace"] for r in rows})
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
