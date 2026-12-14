"""Reference probabilities for X34 v2 uncertain (U) BabyAI items: engine-agnostic part.

DRAFT (2026-12-13). Not wired to MiniGrid yet; see notes/research/X34v2_HANDOFF.md.

Model of the level generator assumed here (to be confirmed against MiniGrid 3.3.0's PutNextLocal / PutNext source):
objects are placed one after another, each uniformly among the allowed cells not yet occupied; the agent is placed
afterwards, uniformly among the remaining free cells. Under that model the placement is exchangeable, and conditioning
on the agent's cell only removes that cell. Given the logged observations (a set of seen cells with their contents),
a named object X that exists in the world and was not seen anywhere is uniformly distributed over the allowed cells
that were never seen and are not the agent's cell. Hence

    P(front cell holds X | observations) = 1 / |unseen allowed cells|   if X unseen and the front cell is unseen,
                                           1 or 0                       if the front cell was seen (settled),
                                           0                            if X was seen elsewhere (settled).

`exact_front_prob` implements this; `enumerate_front_prob` checks it by brute force on small grids; `mc_front_prob_agent`
checks it by simulating the sequential placement with rejection on the observations.
"""
from __future__ import annotations

import itertools
import random
from typing import Hashable, Iterable

Cell = tuple[int, int]


def _validate(allowed: Iterable[Cell], seen: dict[Cell, Hashable | None], front: Cell, agent: Cell) -> set[Cell]:
    allowed = set(allowed)
    if front not in allowed:
        raise ValueError("front cell must be an allowed placement cell")
    if agent in allowed:
        allowed = allowed - {agent}
    bad = [c for c in seen if c not in allowed and seen[c] is not None]
    if bad:
        raise ValueError(f"object seen outside the allowed cells: {bad[:3]}")
    return allowed


def exact_front_prob(allowed: Iterable[Cell], seen: dict[Cell, Hashable | None], front: Cell, x: Hashable,
                     agent: Cell) -> float:
    """Exact P(front holds x | seen) under exchangeable uniform placement. `seen` maps each observed cell to the
    object there, or None if it was observed empty. x is assumed to exist in the world."""
    allowed = _validate(allowed, seen, front, agent)
    if front in seen:
        return 1.0 if seen[front] == x else 0.0
    if x in seen.values():
        return 0.0
    unseen = [c for c in allowed if c not in seen]
    if not unseen:
        raise ValueError("x exists but no unseen cell can hold it")
    return 1.0 / len(unseen)


def is_settled(seen: dict[Cell, Hashable | None], front: Cell, x: Hashable) -> bool:
    return front in seen or x in seen.values()


def enumerate_front_prob(allowed: Iterable[Cell], objs: list[Hashable], seen: dict[Cell, Hashable | None],
                         front: Cell, x: Hashable, agent: Cell) -> float:
    """Brute force over every injective placement of the distinct objects `objs` (which must include x) into the
    allowed cells minus the agent's, uniform; keeps placements consistent with `seen`."""
    allowed = sorted(_validate(allowed, seen, front, agent))
    num = den = 0
    for cells in itertools.permutations(allowed, len(objs)):
        place = dict(zip(cells, objs))
        if any(place.get(c) != v for c, v in seen.items()):
            continue
        den += 1
        num += place.get(front) == x
    if den == 0:
        raise ValueError("observations inconsistent with every placement")
    return num / den


def mc_front_prob_agent(allowed: Iterable[Cell], objs: list[Hashable], seen: dict[Cell, Hashable | None],
                        front: Cell, x: Hashable, agent: Cell, n: int = 20000, seed: int = 0) -> tuple[float, float, int]:
    """Simulate the sequential generator including the agent placed last, and condition on the agent's cell and on
    `seen` by rejection. Returns (estimate, standard error, accepted runs)."""
    allowed = sorted(set(allowed))
    rng = random.Random(seed)
    hit = acc = 0
    for _ in range(n):
        free = list(allowed)
        place = {}
        for o in objs:
            c = free.pop(rng.randrange(len(free)))
            place[c] = o
        a = free[rng.randrange(len(free))]
        if a != agent or any(place.get(c) != v for c, v in seen.items()):
            continue
        acc += 1
        hit += place.get(front) == x
    if acc == 0:
        raise ValueError("no accepted run; increase n")
    p = hit / acc
    return p, (p * (1 - p) / acc) ** 0.5, acc
