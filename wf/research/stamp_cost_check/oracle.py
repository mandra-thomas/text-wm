"""Independent, unrestricted forward shortest paths over binary inventory and available bins."""
import heapq
import math


def shortest(world, held, bins):
    # No backward planner or World.step call. The forward search includes unrelated
    # products, mixed partial routes, all failed crafts and every allowed gather.
    names = sorted(set(world.raws) | {r.makes for r in world.recipes.values()} |
                   {x for r in world.recipes.values() for x in r.uses})
    bits = {k: 1 << i for i,k in enumerate(names)}
    def mask(items):
        return sum(bits[k] for k in items)
    start = mask(held), mask(bins)
    recipes = [(bits[r.makes],mask(r.uses),r.cost) for r in world.recipes.values()]
    best = {start: 0}
    queue = [(0,*start)]
    while queue:
        cost, inv, supply = heapq.heappop(queue)
        if best[(inv,supply)] != cost:
            continue
        if inv & bits["goal"]:
            return cost
        successors = []
        gather = supply & ~inv
        while gather:
            bit = gather & -gather
            gather ^= bit
            successors.append((inv|bit, supply ^ bit if world.regime=="finite_loss" else supply, 1))
        for out, req, price in recipes:
            if inv & out:
                continue
            if inv & req == req:
                successors.append(((inv ^ req) | out, supply, price))
            elif world.regime != "renewable":
                successors.append((inv & ~req, supply, 1))
            else:
                successors.append((inv, supply, 1))
        for left, available, price in successors:
            candidate = cost + price
            if candidate < best.get((left,available), math.inf):
                best[left,available] = candidate
                heapq.heappush(queue, (candidate,left,available))
    return math.inf


def verify(world):
    s = world.initial
    optimum = shortest(world, s.held, s.bins)
    if optimum != world.value(s):
        raise ValueError(f"initial shortest path mismatch {world.key}")
    for action in world.menu.values():
        nxt, price, _ = world.step(s,action)
        distance = shortest(world, nxt.held, nxt.bins)
        for delay in (0,2):
            actual = world.price(s,action,delay)
            if actual["cost"] != min(48, delay+price+distance) or actual["dead_end"] != math.isinf(distance):
                raise ValueError(f"post-choice shortest path mismatch {world.key} {action}")
    return 1 + 2*len(world.menu)
