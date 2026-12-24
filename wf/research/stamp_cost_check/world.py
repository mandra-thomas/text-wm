"""Small deterministic recipe graphs. No learned verifier or trajectory model."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

HORIZON = 48
REGIMES = ("renewable", "renewable_loss", "finite_loss")
BLOCKS = ("final", "bottleneck")
CANDIDATES = ("prerequisite", "unrelated", "premature", "decoy")


@dataclass(frozen=True)
class State:
    held: frozenset[str]
    bins: frozenset[str]


@dataclass(frozen=True)
class Recipe:
    makes: str
    uses: tuple[str, ...]
    cost: int = 1


class World:
    def __init__(self, depth, block, regime, alternate, unrelated_cost):
        if (depth not in (2, 4) or block not in BLOCKS or regime not in REGIMES or
                type(alternate) is not bool or unrelated_cost not in (1, 3)):
            raise ValueError("unknown world condition")
        self.depth, self.block, self.regime = depth, block, regime
        self.alternate, self.unrelated_cost = alternate, unrelated_cost
        self.key = f"{depth}/{block}/{regime}/{'alternative' if alternate else 'main'}/{unrelated_cost}"
        self.recipes = {}
        self.raws = {"final_raw", "spare_a", "spare_b", "decoy_raw"}
        for name in (("main", "alternate") if alternate else ("main",)):
            raws = [name + "_raw" + str(i) for i in range(depth)]
            self.raws.update(raws)
            for j in range(1, depth):
                previous = raws[0] if j == 1 else name+str(j-1)
                inputs = [previous, raws[j]]
                if name == "alternate" and j == 1:
                    self.raws.add("extra")
                    inputs.append("extra")
                item = name+str(j)
                self.recipes[item] = Recipe(item, tuple(inputs))
            self.recipes[name+"_finish"] = Recipe("goal", (name+str(depth-1), "final_raw"))
        self.recipes["unrelated"] = Recipe("ornament", ("spare_a", "spare_b"), unrelated_cost)
        self.recipes["decoy"] = Recipe("decoy", ("decoy_raw", "never_available"))
        self.raws = frozenset(self.raws)
        # Construct the initial inventory by legal actions so all earlier bin consumption is explicit.
        state = State(frozenset(), self.raws)
        for raw in ("spare_a", "spare_b", "decoy_raw", "final_raw", "main_raw0"):
            state = self.step(state, "get_"+raw)[0]
        for j in range(1, depth-1):
            state = self.step(state, f"get_main_raw{j}")[0]
            state = self.step(state, f"main{j}")[0]
        gather = f"get_main_raw{depth-1}"
        bottleneck = f"main{depth-1}"
        if block == "final":
            state = self.step(state, gather)[0]
            actions = (bottleneck, "unrelated", "main_finish", "decoy")
        else:
            actions = (gather, "unrelated", bottleneck, "decoy")
        self.initial = state
        self.menu = dict(zip(CANDIDATES, actions, strict=True))

    def legal(self, s):
        """Feasibility is distinct from whether an attempt is allowed."""
        if "goal" in s.held:
            return ()
        return tuple(["get_"+x for x in sorted(s.bins - s.held)] +
                     [a for a, r in self.recipes.items() if r.makes not in s.held])

    def step(self, s, action):
        if action not in self.legal(s):
            raise ValueError("action outside the physical action set")
        if action.startswith("get_"):
            item = action[4:]
            bins = s.bins - {item} if self.regime == "finite_loss" else s.bins
            return State(s.held | {item}, bins), 1, True
        recipe = self.recipes[action]
        feasible = s.held.issuperset(recipe.uses)
        if feasible:
            return State((s.held - set(recipe.uses)) | {recipe.makes}, s.bins), recipe.cost, True
        after = s if self.regime == "renewable" else State(s.held - set(recipe.uses), s.bins)
        return after, 1, False

    def value(self, s, remaining=HORIZON):
        """Backward recursion on independent ingredient subtrees, with a budget cap."""
        if remaining < 0:
            raise ValueError("negative budget")
        def obtain(item, budget):
            if item in s.held or budget == 0:
                return 0
            if item in s.bins:
                return 1
            least = budget
            for r in self.recipes.values():
                if r.makes != item:
                    continue
                count = min(r.cost, budget)
                for source in r.uses:
                    if count >= budget:
                        break
                    count += obtain(source, budget-count)
                least = min(least, count)
            return least
        return obtain("goal", remaining)

    def price(self, s, action, delay=0):
        if type(delay) is not int or delay < 0:
            raise ValueError("invalid verifier delay")
        after, duration, feasible = self.step(s, action)
        elapsed = min(HORIZON, delay+duration)
        return {"cost": elapsed + self.value(after, HORIZON-elapsed), "feasible": feasible,
                "dead_end": self.value(after, math.inf) == math.inf,
                "ruined_inputs": sorted(s.held-after.held) if not feasible else []}


def worlds():
    for args in product((2,4), BLOCKS, REGIMES, (False,True), (1,3)):
        yield World(*args)
