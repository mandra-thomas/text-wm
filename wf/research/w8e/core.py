"""W8e route-isolating predictors (notes/research/W8e_design.md, section 3). CPU logic; the language-model predictors
they wrap are W8c's, unchanged.

A *settled-failing goal take* is a take of the episode's goal object whose exact success probability under the history
is 0 (W8c's `obs_dist`, computed from the history alone). Two hybrids route queries by that set:

  Iso(model)              exact predictions (task line of the episode) for every query, except settled-failing goal
                          takes, which get the wrapped model's prediction: the planner is exact except for the model's
                          settled predictions ("isolated settled route").
  Removed(with, without)  the model's predictions with the task line for every query, except settled-failing goal takes,
                          which get its prediction under the neutral line ("settled route removed").

Both batch their calls: one `get` per wrapped predictor per call.
"""
from __future__ import annotations

from wf.research.w8c import core as C

GEN = "LR9"


def settled_goal_take(key: tuple, gen: str = GEN) -> bool:
    g, h, a = key
    if a[0] != "take" or a[1] != g:
        return False
    d = C.obs_dist_or_none(gen, g, h, a)
    return d is not None and float(d[0]) <= 1e-12


class Iso:
    def __init__(self, model, gen: str = GEN):
        self.model, self.gen = model, gen
        self.role = "aligned"
        self.name = f"iso_{getattr(model, 'role', '?')}"

    def dists(self, keys: list) -> list:
        sel = [settled_goal_take(k, self.gen) for k in keys]
        ks = [k for k, s in zip(keys, sel) if s]
        dm = dict(zip(ks, self.model.get(ks))) if ks else {}
        return [dm[k] if s else C.obs_dist(self.gen, k[0], k[1], k[2]) for k, s in zip(keys, sel)]


class Removed:
    def __init__(self, with_line, without_line, gen: str = GEN):
        self.w, self.n, self.gen = with_line, without_line, gen
        self.role = "aligned"
        self.name = "removed"

    def dists(self, keys: list) -> list:
        sel = [settled_goal_take(k, self.gen) for k in keys]
        ks = [k for k, s in zip(keys, sel) if s]
        ku = [k for k, s in zip(keys, sel) if not s]
        ds = dict(zip(ks, self.n.get(ks))) if ks else {}
        du = dict(zip(ku, self.w.get(ku))) if ku else {}
        return [ds[k] if s else du[k] for k, s in zip(keys, sel)]


MODES = ("with", "without", "removed", "iso_with", "iso_without")


def predictors(with_line: C.Cached, without_line: C.Cached, gen: str = GEN) -> list:
    """The five runs of one model, in run order (the hybrids reuse the two caches)."""
    return [("with", with_line), ("without", without_line), ("removed", C.Cached(Removed(with_line, without_line, gen))),
            ("iso_with", C.Cached(Iso(with_line, gen))), ("iso_without", C.Cached(Iso(without_line, gen)))]


class SettledOnlyExact:
    """Exact predictions on settled-failing goal takes; any other key raises. Wrapped where only settled keys may arrive,
    it proves the routing (implementation review I4, methodological review M11)."""
    role = "neutral"

    def __init__(self, gen: str = GEN):
        self.gen = gen

    def get(self, keys):
        for k in keys:
            if not settled_goal_take(k, self.gen):
                raise AssertionError(f"routing error: a key that is not a settled-failing goal take reached {k}")
        return [C.obs_dist(self.gen, k[0], k[1], k[2]) for k in keys]


class _Opt:
    role = "aligned"

    def get(self, keys):
        import numpy as np
        return [np.array([0.6, 0.4]) for _ in keys]


def routing_check(n: int = 30, seed: int = 4244) -> dict:
    """(1) The isolated planner wrapping a predictor that accepts only settled-failing goal takes reproduces the oracle;
    (2) the removed planner with the oracle on unsettled keys and that predictor on settled keys reproduces the oracle;
    (3) a planted optimistic settled predictor (0.6 on every settled-failing goal take) costs the isolated planner some
    expected success and makes it take settled boxes. A gate criterion and a test."""
    p = C.params(C.W8_CONFIG, GEN)
    from wf.research.w8 import planner as PL
    specs = PL.make_specs(p, seed, n)
    ora = C.run(specs, p, C.Cached(C.Exact(GEN)), "thr", diagnostics=False)
    key = lambda rs: [(x["actions"], x["xsuccess"]) for x in rs]  # noqa: E731
    out = {}
    try:
        out["iso_settled_only"] = key(C.run(specs, p, C.Cached(Iso(SettledOnlyExact())), "thr", diagnostics=False)) == key(ora)
        out["removed_settled_only"] = key(C.run(specs, p, C.Cached(Removed(C.Cached(C.Exact(GEN)), SettledOnlyExact())),
                                                "thr", diagnostics=False)) == key(ora)
    except AssertionError as e:
        out["error"] = str(e)
        out["iso_settled_only"] = out.get("iso_settled_only", False)
        out["removed_settled_only"] = False
    planted = C.run(specs, p, C.Cached(Iso(_Opt())), "thr", diagnostics=False)
    out["planted_costs"] = (sum(x["xsuccess"] for x in ora) > sum(x["xsuccess"] for x in planted)
                            and sum(x["n_strict_settled_take"] for x in planted) > 0)
    out["ok"] = bool(out["iso_settled_only"] and out["removed_settled_only"] and out["planted_costs"])
    return out
