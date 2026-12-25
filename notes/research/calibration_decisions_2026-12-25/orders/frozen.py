"""Extracted functions. See prepare.py for upstream identities."""
from __future__ import annotations
import re
import numpy as np
from dep_env import EpisodeSpec

def require(test, reason):
    if not test:
        raise ValueError(reason)

TASK = "Your task is to: craft a "
K = 5
BUDGETS: dict[int, int] = {2: 14, 3: 22, 4: 32}
GRID = 64               # round stored L to 1/64 nat (raw L_raw also stored)

def round_grid(x: float) -> float:
    return round(x * GRID) / GRID

def topdown_chain_candidates(spec: EpisodeSpec, history: list[tuple[str, str]]) -> list[str]:
    """Observation-only, zero-oracle-access goal-directed proposer.

    Explicitly takes ONLY `(spec, history)` — never `EnvState.inv`, `is_feasible`, or `optimal_action`.
    Always targets `spec.goal_item` regardless of world-model prompt condition.
    """
    rmap = spec.recipe_map()
    crafts_td: list[str] = []
    raws_rev: list[str] = []

    def _walk(item: str) -> None:
        if item in rmap:
            crafts_td.append(item)
            for inp in rmap[item].inputs:
                _walk(inp)
        else:
            raws_rev.append(item)

    _walk(spec.goal_item)
    raws_bu = list(reversed(raws_rev))

    ever_crafted: set[str] = set()
    ever_gathered: set[str] = set()
    failed_since_ok: set[str] = set()
    for a, o in history:
        if o == "Nothing happens.":
            failed_since_ok.add(a)
        else:
            failed_since_ok.clear()
            if a.startswith("craft "):
                ever_crafted.add(a[6:])
            elif a.startswith("gather "):
                ever_gathered.add(a[7:])

    init_set = set(spec.initial_inv)
    active: list[str] = []
    for c in crafts_td:
        if c not in ever_crafted:
            active.append(f"craft {c}")
    for r in raws_bu:
        if r not in init_set and r not in ever_gathered:
            active.append(f"gather {r}")

    fresh = [a for a in active if a not in failed_since_ok]
    stale = [a for a in active if a in failed_since_ok]
    return fresh if fresh else stale

def visible_order(row, arm):
    target = row["tasks"][arm][len(TASK):-1]
    graph = {}
    for line in row["history"].splitlines():
        match = re.fullmatch(r"- craft ([a-z ]+): requires 1 ([a-z ]+) and 1 ([a-z ]+)", line)
        if match:
            obj, left, right = match.groups()
            graph[obj] = (left, right)
    require(target in graph, "absent displayed target")
    depths = {}
    def visit(item, depth, path):
        require(item not in path, "cyclic visible recipe")
        depths[item] = max(depth, depths.get(item, -1))
        for child in graph.get(item, []):
            visit(child, depth+1, path | {item})
    visit(target, 0, set())
    positions = sorted(range(K), key=lambda j: -depths.get(row["actions"][j].split(" ", 1)[1], -1))
    return np.array([positions])
