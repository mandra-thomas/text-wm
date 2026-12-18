"""Paired intervals for the closed-loop diagnostic corrections.

Retrospective. The episodes were already inspected. Oracle feasibility is used
inside corr_suppression and corr_inflation, so those arms are not deployable.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


def load_episodes(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("episodes_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _by_game(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out = defaultdict(dict)
    for row in rows:
        out[str(row["game_id"])][str(row["cond"])] = row
    return out


def paired(rows: list[dict], left: str, right: str, field: str, seed: int = 20261218) -> dict:
    games = _by_game(rows)
    names = []
    diffs = []
    for game, conds in games.items():
        if left in conds and right in conds:
            names.append(game)
            diffs.append(float(conds[left][field]) - float(conds[right][field]))
    if not diffs:
        return {
            "field": field, "contrast": f"{left} minus {right}",
            "estimate": None, "lo": None, "hi": None,
            "n_pairs": 0, "n_games_total": len(games), "coverage": 0.0,
        }
    point = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    draws = []
    for _ in range(2000):
        sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        draws.append(sum(sample) / len(sample))
    draws.sort()
    return {
        "field": field,
        "contrast": f"{left} minus {right}",
        "estimate": point,
        "lo": draws[int(0.025 * (len(draws) - 1))],
        "hi": draws[int(0.975 * (len(draws) - 1))],
        "n_pairs": len(diffs),
        "n_games_total": len(games),
        "coverage": len(diffs) / len(games) if games else None,
        "mean_left": sum(float(games[g][left][field]) for g in names) / len(names),
        "mean_right": sum(float(games[g][right][field]) for g in names) / len(names),
    }


def summarize_model(main_dir: Path, sham_dir: Path | None) -> dict:
    rows = load_episodes(main_dir)
    if sham_dir and sham_dir.exists():
        rows = rows + load_episodes(sham_dir)
    contrasts = []
    pairs = (
        ("corr_suppression", "aware"),
        ("corr_inflation", "aware"),
        ("corr_both", "aware"),
        ("corr_suppression", "blind"),
        ("corr_suppression", "corr_sham_rand"),
        ("corr_suppression", "corr_sham_signflip"),
        ("corr_suppression", "corr_sham_anti"),
        ("aware", "blind"),
    )
    fields = ("steps_used", "n_fails", "n_all_rejected_fallback", "n_useful_rejected", "won")
    for left, right in pairs:
        for field in fields:
            contrasts.append(paired(rows, left, right, field))
    conds = sorted({r["cond"] for r in rows})
    return {
        "status": "retrospective paired intervals on already inspected episodes",
        "n_rows": len(rows),
        "conditions": conds,
        "contrasts": contrasts,
    }
