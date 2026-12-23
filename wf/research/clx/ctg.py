"""Exact TextCraft cost-to-go by breadth-first search over inventories (CPU, no model).

Action space (the environment's own semantics, wf/textcraft/upstream/environment.py):
  * `get <n> <base item>` succeeds for any n, so one get of a base item gives an unlimited supply
    for planning purposes (a plan never needs two gets of one item);
  * `craft ... using ...` executes exactly one batch of one recipe, with one concrete member per tag ingredient.
The search state is (set of base items already fetched, finite counts of everything else). Because gets have no
preconditions, some optimal plan does all its gets first; the search therefore allows a get only before the first
craft and only in a fixed item order (this removes orderings, not plans). Crafting an item beyond an upper bound on
its useful demand is never optimal and is pruned. Only recipes of the goal's recipe tree (every alternative recipe,
tag members included) can lie on a plan to the goal. The goal test is a successful craft of the goal item (the
environment ends the episode there), so a goal already held still needs one craft.

`cost_to_go` returns (cost, exact, level): exact=False means the node cap was hit while level `level` was being
expanded, so the true cost is greater than `level` (a valid lower bound: every plan of length <= level was searched).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from functools import lru_cache

from wf.textcraft import world as W

NODE_CAP = 1_000_000


@lru_cache(maxsize=None)
def _variants(goal: str) -> tuple:
    """Concrete one-batch crafts usable on a path to `goal`: (output id, ((input id, count), ...))."""
    t = W.tree()
    recipes = W._quiet(t.traverse_recipe_tree, goal, set())
    craftable = {r.output_item.item_tag.item_id for r in recipes}
    out = set()
    for r in recipes:
        slots = []
        for inp in r.input_items:
            it = inp.item_tag
            if it.item_id is not None:
                slots.append([(it.item_id, inp.count)])
            else:
                mem = sorted(m for m in t.get_items_with_tags(it.tag)
                             if m in craftable or (t.is_valid_item(m) and not t.is_craftable(m) and not t.is_tag(m)))
                slots.append([(m, inp.count) for m in mem])
        for combo in itertools.product(*slots):
            agg = Counter()
            for i, c in combo:
                agg[i] += c
            out.add((r.output_item.item_tag.item_id, r.output_item.count, tuple(sorted(agg.items()))))
    return tuple(sorted(out))


@lru_cache(maxsize=None)
def _bases(goal: str) -> tuple:
    t = W.tree()
    ins = {i for _, _, inp in _variants(goal) for i, _ in inp}
    return tuple(sorted(i for i in ins if t.is_valid_item(i) and not t.is_craftable(i) and not t.is_tag(i)))


@lru_cache(maxsize=None)
def _demand_cap(goal: str) -> dict:
    """Upper bound on the useful amount of each crafted item (most demanding choices, ceil per batch)."""
    var = _variants(goal)
    by_out = {}
    for o, oc, inp in var:
        by_out.setdefault(o, []).append((oc, inp))
    cap = Counter({goal: 1})
    # iterate to a fixed point over the (acyclic) tree; bounded by the tree size
    for _ in range(len(by_out) + 2):
        new = Counter({goal: 1})
        for o, vs in by_out.items():
            if cap[o] <= 0:
                continue
            for oc, inp in vs:
                nb = math.ceil(cap[o] / oc)
                for i, c in inp:
                    new[i] = max(new[i], 0) + nb * c
        if new == cap:
            break
        cap = new
    return dict(cap)


def ilp_cost_to_go(goal: str, inventory: dict) -> int | None:
    """Exact minimum number of actions as a small integer program (HiGHS via scipy), equal to the search below.

    Variables: x_v >= 0 integer batches of each concrete craft v; y_b in {0, 1} one get of base item b. Constraints,
    per item i: held_i + sum_v out_v(i) x_v - sum_v in_v(i) x_v + M y_i >= 0 (M only for base items), and at least
    one batch of a goal recipe. Objective sum x + sum y. The recipe graph of the frozen database is acyclic, so any
    balanced multiset of batches can be ordered producers-first and executed; the program is therefore exact.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    var = _variants(goal)
    bases = _bases(goal)
    items = sorted({o for o, _, _ in var} | {i for _, _, inp in var for i, _ in inp})
    ix = {i: k for k, i in enumerate(items)}
    nv, nb = len(var), len(bases)
    A = np.zeros((len(items) + 1, nv + nb))
    lb = np.zeros(len(items) + 1)
    big = 10_000
    for k, (o, oc, inp) in enumerate(var):
        if o != goal:
            A[ix[o], k] += oc
        for i, c in inp:
            A[ix[i], k] -= c
        if o == goal:
            A[len(items), k] = 1
    for k, b in enumerate(bases):
        A[ix[b], nv + k] = big
    for i in items:
        if i != goal:
            lb[ix[i]] = -inventory.get(i, 0)
    lb[len(items)] = 1
    cons = LinearConstraint(A, lb, np.full(len(items) + 1, np.inf))
    ub = np.concatenate([np.full(nv, 200.0), np.ones(nb)])
    res = milp(c=np.ones(nv + nb), constraints=cons, integrality=np.ones(nv + nb),
               bounds=Bounds(np.zeros(nv + nb), ub))
    if not res.success:
        return None
    return int(round(res.fun))


def cost_to_go(goal: str, inventory: dict) -> tuple[int | None, bool, int]:
    """The cost-to-go used everywhere: the exact integer program (validated against `bfs_cost_to_go` in tests)."""
    c = ilp_cost_to_go(goal, inventory)
    return c, c is not None, c if c is not None else 0


def bfs_cost_to_go(goal: str, inventory: dict, node_cap: int = NODE_CAP) -> tuple[int | None, bool, int]:
    var = _variants(goal)
    bases = _bases(goal)
    cap = _demand_cap(goal)
    border = {b: k for k, b in enumerate(bases)}
    inv0 = tuple(sorted((i, n) for i, n in inventory.items() if n > 0))
    start = (frozenset(), inv0, False)
    frontier = [start]
    seen = {start}
    level = 0
    nodes = 1
    while frontier:
        nxt = []
        for got, inv, crafted in frontier:
            invd = dict(inv)
            # crafts
            for o, oc, inp in var:
                if all(i in got or invd.get(i, 0) >= c for i, c in inp):
                    if o == goal:
                        return level + 1, True, level + 1
                    if invd.get(o, 0) >= cap.get(o, 0):
                        continue
                    d = dict(invd)
                    for i, c in inp:
                        if i not in got:
                            d[i] -= c
                            if d[i] == 0:
                                del d[i]
                    d[o] = d.get(o, 0) + oc
                    s = (got, tuple(sorted(d.items())), True)
                    if s not in seen:
                        seen.add(s); nxt.append(s); nodes += 1
            if not crafted:
                last = max((border[b] for b in got), default=-1)
                for b in bases[last + 1:]:
                    s = (got | {b}, inv, False)
                    if s not in seen:
                        seen.add(s); nxt.append(s); nodes += 1
            if nodes > node_cap:
                return None, False, level
        frontier = nxt
        level += 1
    return None, True, level  # unreachable


def regret(goal: str, inv_before: dict, inv_after: dict, c_before: int | None = None) -> int | None:
    """One-step regret r(a) = 1 + c(s_a) - c(s); None if either cost is not exact."""
    cb = cost_to_go(goal, inv_before) if c_before is None else (c_before, True, 0)
    ca = cost_to_go(goal, inv_after)
    if not (cb[1] and ca[1]) or cb[0] is None or ca[0] is None:
        return None
    return 1 + ca[0] - cb[0]
