"""RQ2's item composition, the target Study 6 is stratified and reweighted to (gap audit flag 3).

Counts of RQ2's 4,666 primary failures (wf.rq2.primary_set over rq12_transitions_s0..s2, read from the public
repro/rq2-headline-inputs.tar.gz on 2026-12-14; no score was read) by history-length bin, verb class and determination
reason (wf.data.transitions.determination_reason). `python -m wf.paperA.composition --rq2-dir DIR` recomputes them.
"""
from __future__ import annotations

import argparse
import json
import sys

RQ2_CELLS = {
    ("0", "move", "away_from_receptacle_never_moved"): 118,
    ("0", "take", "away_from_receptacle_never_moved"): 242,
    ("0", "transform", "away_from_receptacle_never_moved"): 154,
    ("1-3", "move", "away_from_receptacle"): 100,
    ("1-3", "move", "away_from_receptacle_never_moved"): 2,
    ("1-3", "move", "not_holding_object"): 291,
    ("1-3", "take", "away_from_receptacle"): 214,
    ("1-3", "take", "away_from_receptacle_never_moved"): 5,
    ("1-3", "take", "contents_or_open_state"): 476,
    ("1-3", "take", "hands_full"): 27,
    ("1-3", "transform", "away_from_receptacle"): 102,
    ("1-3", "transform", "away_from_receptacle_never_moved"): 6,
    ("1-3", "transform", "not_holding_object"): 109,
    ("4-7", "move", "away_from_receptacle"): 178,
    ("4-7", "move", "not_holding_object"): 276,
    ("4-7", "take", "away_from_receptacle"): 377,
    ("4-7", "take", "contents_or_open_state"): 371,
    ("4-7", "take", "hands_full"): 81,
    ("4-7", "transform", "away_from_receptacle"): 226,
    ("4-7", "transform", "not_holding_object"): 44,
    ("8+", "move", "away_from_receptacle"): 157,
    ("8+", "move", "not_holding_object"): 202,
    ("8+", "take", "away_from_receptacle"): 327,
    ("8+", "take", "contents_or_open_state"): 260,
    ("8+", "take", "hands_full"): 69,
    ("8+", "transform", "away_from_receptacle"): 214,
    ("8+", "transform", "not_holding_object"): 38,
}
RQ2_TOTAL = sum(RQ2_CELLS.values())  # 4,666


def step_bin(k: int) -> str:
    return "0" if k == 0 else "1-3" if k <= 3 else "4-7" if k <= 7 else "8+"


def verb_class(action: str) -> str:
    v = action.split(" ", 1)[0]
    return v if v in ("take", "move") else "transform" if v in ("heat", "cool", "clean") else v


def cell(history_len: int, action: str, reason: str) -> tuple[str, str, str]:
    return (step_bin(history_len), verb_class(action), reason)


def share(c: tuple[str, str, str]) -> float:
    return RQ2_CELLS.get(c, 0) / RQ2_TOTAL


MIN_CELL = 5  # review finding 15: a cell with fewer items here gets weight 0 (reported), so no item carries a huge weight


def weights(cells: list[tuple[str, str, str]], min_cell: int = MIN_CELL) -> tuple[list[float], dict]:
    """Per-item weights that give the sample RQ2's composition over the cells both share: w = RQ2 share / sample share,
    normalised to mean 1. Items in cells RQ2 lacks, or in cells with fewer than `min_cell` items here, get weight 0;
    RQ2 cells the sample lacks (or holds too thinly) are reported uncovered."""
    n = len(cells)
    counts: dict = {}
    for c in cells:
        counts[c] = counts.get(c, 0) + 1
    covered = {c for c in counts if c in RQ2_CELLS and counts[c] >= min_cell}
    mass = sum(RQ2_CELLS[c] for c in covered) / RQ2_TOTAL
    w = [(share(c) / mass) / (counts[c] / n) if c in covered else 0.0 for c in cells] if mass > 0 else [0.0] * n
    m = sum(w) / n if n else 0.0
    w = [x / m for x in w] if m else w
    return w, {"rq2_share_covered": mass, "uncovered_cells": sorted("|".join(c) for c in RQ2_CELLS if c not in covered),
               "thin_cells_dropped": sorted("|".join(c) for c in counts if c in RQ2_CELLS and c not in covered),
               "max_weight": max(w) if w else 0.0,
               "sample_cells_not_in_rq2": sorted("|".join(c) for c in counts if c not in RQ2_CELLS),
               "effective_n": (sum(w) ** 2 / sum(x * x for x in w)) if any(w) else 0.0}


def main(argv=None) -> int:
    from collections import Counter
    from pathlib import Path

    from wf.data.transitions import determination_reason
    from wf.rq2 import primary_set

    p = argparse.ArgumentParser()
    p.add_argument("--rq2-dir", required=True)
    a = p.parse_args(argv)
    d = Path(a.rq2_dir)
    items = [json.loads(x) for s in ("s0", "s1", "s2") for x in (d / f"rq12_transitions_{s}" / "transitions.jsonl").open()]
    c = Counter(cell(t["history_len"], t["action"], t.get("determination_reason") or determination_reason(t))
                for t in primary_set(items))
    same = dict(c) == RQ2_CELLS
    print(json.dumps({"n": sum(c.values()), "matches_committed_table": same}))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
