from dep_env import EpisodeSpec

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
