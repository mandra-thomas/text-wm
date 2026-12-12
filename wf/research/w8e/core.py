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


def routing_check(n: int = 30, seed: int = 4244) -> dict:
    """With exact predictors in place of the model, both hybrids must reproduce the oracle exactly (W8's
    configuration). A gate criterion and a test."""
    p = C.params(C.W8_CONFIG, GEN)
    from wf.research.w8 import planner as PL
    specs = PL.make_specs(p, seed, n)
    ex = C.Cached(C.Exact(GEN))
    ora = C.run(specs, p, ex, "thr", diagnostics=False)
    out = {}
    for name, pred in (("iso", C.Cached(Iso(C.Cached(C.Exact(GEN))))),
                       ("removed", C.Cached(Removed(C.Cached(C.Exact(GEN)), C.Cached(C.Exact(GEN)))))):
        r = C.run(specs, p, pred, "thr", diagnostics=False)
        out[name] = [(x["actions"], x["xsuccess"]) for x in r] == [(x["actions"], x["xsuccess"]) for x in ora]
    out["ok"] = all(out.values())
    return out
