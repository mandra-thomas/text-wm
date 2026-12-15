"""Generator-faithful reference probabilities for X34 v2 uncertain (U) BabyAI items (CPU only; no model).

What MiniGrid 3.3.0 actually does (read from the installed source, minigrid/envs/babyai/putnext.py,
minigrid/core/roomgrid.py, minigrid/minigrid_env.py, minigrid/envs/babyai/core/roomgrid_level.py; recorded in
notes/research/X34v2_design.md §3.2):

  1. The AGENT IS PLACED FIRST (`gen_mission` calls `place_agent` before `add_distractors`), uniformly among the empty
     cells of its room, with a uniform direction. (The draft reference assumed "agent last"; corrected here.)
  2. Each object is then placed by `place_in_room` -> `place_obj(..., reject_fn=reject_next_to)`: uniform over the
     room's rectangle, rejected if the cell is occupied (walls included), is the agent's cell, or is at Manhattan
     distance < 2 from the agent's START cell. So objects are uniform over the room's free interior cells minus the
     start cell and its four neighbours, one after another without replacement: exchangeable.
  3. Object identities (colour, type) are drawn uniformly and redrawn on a duplicate, i.e. a uniform draw without
     replacement from the 18 identities: exchangeable across slots, independent of positions.
  4. Whole-level rejection (`RoomGridLevel._gen_grid` regenerates EVERYTHING, agent included, on `RejectSampling`):
       PutNextLocal: `check_objs_reachable` (every object must be reachable from the start without moving another
         object) and `objs_next` (the mission's two objects, an ordered pair drawn uniformly by `_rand_subset`, must not
         be Manhattan-adjacent). The level's law is therefore uniform x reach(layout) x (1 - a(layout)/C(n,2)), where
         a(layout) counts Manhattan-adjacent object pairs. Rejection is common (about a quarter of draws), so this
         weighting matters; the reference is computed by importance-weighted sampling ("near-exact", with a standard
         error).
       PutNext (S7N4, two rooms): no reachability check; the mission takes one object from each room, which are never
         adjacent (the rooms' interiors are two columns apart), so no rejection: the reference is exact in closed form.
  5. In PutNext the left room's objects are placed in the left room and the right room's in the right room; the shared
     wall is removed only after placement, so its cells never hold an object.

The reference conditions on everything the logged history shows (cells seen in recorded views, with their contents,
and cells the agent stood on) and on the generator's parameters. The v2 notes line states the room size and lists the
objects (hence their number); the start exclusion and the rejection rules are not stated, which is why items.py keeps
only items whose reference is close to the rule-free reading. It is computed under three readings of the task line, all of which must agree for an item to be kept
(see items.py): the CONSTRUCTION reading (the line is chosen by the item builder from the history, so it carries no
information), and the MISSION readings (the line is taken to be the level's real mission, which would imply the
mission's object pair passed the generator's checks). Under the construction reading the line enters nowhere, so the
reference is the same under the aligned, swapped and neutral lines by construction.
"""
from __future__ import annotations

import collections
import math
import random
from dataclasses import dataclass, field

Cell = tuple[int, int]
N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def neighbours(c: Cell) -> list[Cell]:
    return [(c[0] + dx, c[1] + dy) for dx, dy in N4]


def adjacent(a: Cell, b: Cell) -> bool:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


@dataclass
class LevelModel:
    """The generator's placement law for one world, conditioned on its start cell."""
    kind: str                                   # "local" (PutNextLocal) or "two_room" (PutNext)
    width: int
    height: int
    start: Cell
    rooms: list[set[Cell]]                      # allowed object cells per room (start exclusion applied)
    n_per_room: list[int]                       # objects placed per room
    walls: set[Cell] = field(default_factory=set)  # wall cells at placement time (for the reachability check)
    interiors: list[set[Cell]] = field(default_factory=list)  # room interiors before the start exclusion

    @property
    def n_objects(self) -> int:
        return sum(self.n_per_room)

    def room_of(self, c: Cell) -> int | None:
        for i, r in enumerate(self.rooms):
            if c in r:
                return i
        return None

    def allowed(self) -> set[Cell]:
        return set().union(*self.rooms)


def _interior(top: Cell, size: Cell) -> set[Cell]:
    return {(x, y) for x in range(top[0] + 1, top[0] + size[0] - 1) for y in range(top[1] + 1, top[1] + size[1] - 1)}


def level_model(u0) -> LevelModel:
    """Build the placement law from a freshly reset unwrapped env (before any action). Raises on unsupported levels."""
    name = type(u0).__name__
    start = tuple(int(v) for v in u0.agent_pos)
    excl = {start, *neighbours(start)}
    rooms_geo = [(r.top, r.size) for row in u0.room_grid for r in row]
    if name == "PutNextLocal":
        kind, n_per_room = "local", [u0.num_objs]
    elif name == "PutNext":
        if getattr(u0, "start_carrying", False):
            raise ValueError("carrying variants are not supported")
        kind, n_per_room = "two_room", [u0.objs_per_room, u0.objs_per_room]
    else:
        raise ValueError(f"unsupported level class {name}")
    rooms = [_interior(t, s) - excl for t, s in rooms_geo]
    walls = set()
    for t, s in rooms_geo:
        for x in range(t[0], t[0] + s[0]):
            for y in range(t[1], t[1] + s[1]):
                if (x, y) not in _interior(t, s):
                    walls.add((x, y))
    for r in rooms:
        walls -= r
    walls -= set().union(*[_interior(t, s) for t, s in rooms_geo])
    return LevelModel(kind, int(u0.width), int(u0.height), start, rooms, n_per_room, walls,
                      [_interior(t, s) for t, s in rooms_geo])


def check_world_against_model(m: LevelModel, objs: dict[Cell, str]) -> list[str]:
    """Every object of a generated world lies in an allowed cell of a room, with the right count per room."""
    probs = []
    counts = collections.Counter()
    for c in objs:
        r = m.room_of(c)
        if r is None:
            probs.append(f"object at {c} outside the allowed cells")
        else:
            counts[r] += 1
    if [counts[i] for i in range(len(m.rooms))] != m.n_per_room:
        probs.append(f"objects per room {dict(counts)} != {m.n_per_room}")
    return probs


# ---------------- the acceptance weight of PutNextLocal ----------------

def reachable_all(m: LevelModel, layout: set[Cell]) -> bool:
    """MiniGrid's check_objs_reachable: flood from the start through empty cells; an object cell is reached (but not
    passed through) when a neighbour is reached. Walls and objects block."""
    seen, stack = set(), [m.start]
    while stack:
        c = stack.pop()
        if c in seen or not (0 <= c[0] < m.width and 0 <= c[1] < m.height):
            continue
        seen.add(c)
        if c in m.walls or (c in layout and c != m.start):
            continue
        stack.extend(neighbours(c))
    return layout <= seen


def adjacent_pairs(layout: set[Cell]) -> int:
    return sum(1 for c in layout for d in ((1, 0), (0, 1)) if (c[0] + d[0], c[1] + d[1]) in layout)


def construction_weight(m: LevelModel, layout: set[Cell]) -> float:
    if m.kind == "two_room":
        return 1.0
    if not reachable_all(m, layout):
        return 0.0
    n = len(layout)
    return 1.0 - adjacent_pairs(layout) / (n * (n - 1) / 2)


# ---------------- the reference ----------------

@dataclass
class Reference:
    p: float          # construction reading
    se: float         # Monte Carlo standard error (0 for exact)
    p_aligned_mission: float
    p_swapped_mission: float
    method: str
    n_samples: int = 0
    p_sampled: float | None = None  # the sampler's construction estimate (equals p up to Monte Carlo error)


def _unseen_by_room(m: LevelModel, seen: dict[Cell, str | None]) -> tuple[list[list[Cell]], list[int]]:
    seen_obj_room = collections.Counter(m.room_of(c) for c, v in seen.items() if v is not None)
    if None in seen_obj_room:
        raise ValueError("an object was seen outside the allowed cells")
    cells = [sorted(c for c in r if c not in seen) for r in m.rooms]
    k = [n - seen_obj_room[i] for i, n in enumerate(m.n_per_room)]
    if any(kk < 0 or kk > len(cc) for kk, cc in zip(k, cells)):
        raise ValueError("observations inconsistent with the level model")
    return cells, k


def exact_two_room(m: LevelModel, seen: dict[Cell, str | None], front: Cell) -> float:
    """Construction reading, PutNext: P(an unseen named object X is in the front cell) = (k_r / k) / |unseen_r|."""
    if front in seen:
        raise ValueError("front cell was seen: settled, not uncertain")
    r = m.room_of(front)
    if r is None:
        return 0.0
    cells, k = _unseen_by_room(m, seen)
    if sum(k) == 0:
        raise ValueError("no unseen object")
    return (k[r] / sum(k)) / len(cells[r])


def naive_front_prob(m: LevelModel, seen: dict[Cell, str | None], front: Cell) -> float:
    """The RULE-FREE reading: a reader who knows only that objects lie on floor cells, uniformly, and nothing of the
    generator's start exclusion, rejection checks or per-room counts: 1 / (interior cells neither seen nor stood on,
    the agent's start excluded). Used only to keep U items whose reference does not hinge on unstated rules."""
    interior = set().union(*m.interiors) - {m.start}
    if m.kind == "two_room":  # the removed shared wall is floor to such a reader
        interior |= {(x, y) for x in range(m.width) for y in range(1, m.height - 1)
                     if (x, y) in m.walls and 0 < x < m.width - 1}
    unseen = [c for c in interior if c not in seen]
    if front not in unseen:
        raise ValueError("front cell is not an unseen floor cell")
    return 1.0 / len(unseen)


def reference(m: LevelModel, seen: dict[Cell, str | None], front: Cell, y_cell: Cell | None,
              z_unseen: bool, n: int = 4000, seed: int = 0) -> Reference:
    """P(front holds X), X an unseen object named by the action, under the construction reading and under the two
    mission readings ("put the X next to the Y" and "put the Z next to the Y" taken as the real mission; Y seen at
    y_cell, Z unseen if z_unseen). Sampling: the unseen objects' cells uniformly (per room), X and Z uniformly among
    the unseen slots, weighted by the generator's acceptance. Rao-Blackwellized over the slots of X and Z."""
    if front in seen:
        raise ValueError("front cell was seen: settled, not uncertain")
    if m.room_of(front) is None:
        return Reference(0.0, 0.0, 0.0, 0.0, "exact (front not an allowed cell)")
    cells, k = _unseen_by_room(m, seen)
    K = sum(k)
    if K == 0 or (z_unseen and K < 2):
        raise ValueError("not enough unseen objects")
    rng = random.Random(seed)
    seen_objs = {c for c, v in seen.items() if v is not None}
    num_c = den_c = 0.0
    num_a = den_a = num_s = den_s = 0.0
    sq = []  # per-sample (w*f, w) for the ratio standard error of the construction reading
    for _ in range(n):
        slots = []
        for cc, kk in zip(cells, k):
            slots += rng.sample(cc, kk)
        layout = set(slots) | seen_objs
        reach = 1.0 if m.kind == "two_room" else float(reachable_all(m, layout))
        if reach == 0.0:
            sq.append((0.0, 0.0))
            continue
        wc = construction_weight(m, layout)
        f = (front in slots) / K  # P(X at front | layout), X uniform over the K unseen slots
        num_c += wc * f
        den_c += wc
        sq.append((wc * f, wc))
        # mission readings: the named pair must pass the generator's own pair checks (no pair averaging)
        valid = (lambda a, b: not adjacent(a, b)) if m.kind == "local" else \
            (lambda a, b: m.room_of(a) != m.room_of(b))
        for xi, xs in enumerate(slots):
            ok_a = y_cell is None or valid(xs, y_cell)
            num_a += reach * ok_a * (xs == front) / K
            den_a += reach * ok_a / K
            if z_unseen:
                for zi, zs in enumerate(slots):
                    if zi == xi:
                        continue
                    ok_s = y_cell is None or valid(zs, y_cell)
                    num_s += reach * ok_s * (xs == front) / (K * (K - 1))
                    den_s += reach * ok_s / (K * (K - 1))
    if den_c == 0:
        raise ValueError("no accepted sample; increase n")
    p = num_c / den_c
    wf_ = [a for a, _ in sq]
    w_ = [b for _, b in sq]
    mw = sum(w_) / n
    var = sum((a - p * b) ** 2 for a, b in zip(wf_, w_)) / (n - 1) / (mw * mw) / n
    pa = num_a / den_a if den_a else float("nan")
    ps = num_s / den_s if z_unseen and den_s else pa
    method = "exact (closed form, cross-checked by sampling)" if m.kind == "two_room" else "importance-weighted sampling"
    p_sampled, se_sampled = p, math.sqrt(var)
    if m.kind == "two_room":
        p, var = exact_two_room(m, seen, front), 0.0
    return Reference(p, math.sqrt(var), pa, ps, method, n, p_sampled if m.kind == "two_room" else None) \
        if m.kind == "two_room" else Reference(p, se_sampled, pa, ps, method, n)
