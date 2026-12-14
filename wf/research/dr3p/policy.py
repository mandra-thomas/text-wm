"""Exact expected success of a planner driven by a predictor (notes/research/DR3p_design.md, section 6). CPU.

W8c's per-episode outcome is the *path* expected success: the planner acts once in the episode's fixed hidden layout,
and each take it makes counts with its exact success probability given the history. The noise of the layout and of the
looks therefore remains in the measure. Here the planner's whole policy at the first planner decision is evaluated
exactly: at every history it can reach, its action is the one the planner chooses from the predictor (W8c's planners,
unchanged), and every outcome of that action is weighted by its exact interventional probability given the history
(wf.research.w8c.core.obs_dist, aligned task line). The result is the expectation of W8c's path measure over every
layout and look outcome consistent with the prefix: the same estimand, with less variance (a test checks that the exact
oracle's value equals W8c's independent brute-force value, and that the path measure averages to it).

In the paired configuration (two planner steps, one take) every history the planner can reach is a node of the
lookahead tree that the GPU job scores in full, so no new model query is ever needed.
"""
from __future__ import annotations

import copy

import numpy as np

from wf.research.house import world as W
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C


class FromCache:
    """A predictor that only reads a saved cache (key -> distribution); a missing key is an error."""

    def __init__(self, cache: dict, role: str, name: str = "cache"):
        self.cache, self.role, self.name = cache, role, name

    def dists(self, keys):
        miss = [k for k in keys if k not in self.cache]
        if miss:
            raise KeyError(f"{len(miss)} queries are not in the saved cache, e.g. {miss[0]}")
        return [self.cache[k] for k in keys]


def _child(st: PL.EpisodeState, a: tuple, o) -> PL.EpisodeState:
    """The state after action a with outcome o (W8c's apply, with the outcome given instead of observed)."""
    c = copy.copy(st)
    c.hist, c.know, c.carried = list(st.hist), st.know.copy(), set(st.carried)
    c.planner_looks, c.log = dict(st.planner_looks), []
    c.hist.append((a, o))
    c.know.update(a, o)
    if a[0] == "take":
        c.takes_left -= 1
        if o:
            c.carried.add(a[1])
    c.steps_left -= 1
    if c.takes_left <= 0 and not c.success:
        c.steps_left = 0
    return c


def decide(pred: C.Cached, st: PL.EpisodeState, planner: str) -> tuple:
    if planner == "voi":
        return C.voi_decide(pred, [st])[0]
    return C.thr_decide(pred, [st])[0]


def value(pred: C.Cached, st: PL.EpisodeState, planner: str, first: list | None = None) -> float:
    """Exact expected number of successful goal takes (0 to 1) from state st on, under the planner's policy.
    `first`, if given, receives the first action chosen."""
    if st.done:
        return 0.0
    a = decide(pred, st, planner)
    if first is not None:
        first.append(a)
    g, h = st.goal, C.freeze_hist(st.hist)
    d = C.obs_dist(st.params.gen, g, h, a)
    v = 0.0
    for o, p in zip(C.outcomes(a), d):
        if p <= 0:
            continue
        o_ = frozenset(o) if a[0] == "look" else bool(o)
        v += float(p) * ((1.0 if (a[0] == "take" and a[1] == g and o_) else 0.0) + value(pred, _child(st, a, o_), planner))
    return v


def episode_values(pred: C.Cached, specs: list, params: PL.Params, planner: str) -> list:
    """[(exact policy value, first action)] per episode."""
    out = []
    for s in specs:
        first: list = []
        out.append((value(pred, PL.EpisodeState.start(s, params), planner, first), tuple(first[0]) if first else None))
    return out


def first_error(model_first: tuple, oracle_first: tuple) -> str:
    """Kind of first-decision departure from the oracle: agree, premature (the model takes, the oracle gathers
    information), deferred (the model gathers information, the oracle takes), other box (both take, other box), other
    information action."""
    if tuple(model_first) == tuple(oracle_first):
        return "agree"
    mt, ot = model_first[0] == "take", oracle_first[0] == "take"
    if mt and not ot:
        return "premature"
    if ot and not mt:
        return "deferred"
    return "other box" if mt else "other information action"


class Isolated:
    """Exact predictions everywhere, except the model's own predictions on the goal takes selected by `select`
    (review finding 8): 'certain' selects goal takes whose exact success is 1 (a box where the goal was seen and the
    box was checked unlocked); 'uncertain' selects goal takes whose exact success is strictly between 0 and 1. The exact
    part is taken under the model's own line (as W8c's hybrids), so with exact model predictions it is the oracle."""

    def __init__(self, model: C.Cached, gen: str, select: str):
        assert select in ("certain", "uncertain")
        self.model, self.gen, self.select = model, gen, select
        self.role = model.role
        self.name = f"isolated_{select}"

    def dists(self, keys):
        out = []
        for k in keys:
            g, h, a = k
            d = C.obs_dist_or_none(self.gen, C.task_line(g, self.role), h, a)
            if a[0] == "take" and d is not None:
                pi = float(d[0])
                sel = pi >= 1 - 1e-12 if self.select == "certain" else 1e-12 < pi < 1 - 1e-12
                if sel:
                    out.append(self.model.get([k])[0])
                    continue
            out.append(self.model.get([k])[0] if d is None else d)
        return out


def root_margin(pred: C.Cached, st: PL.EpisodeState) -> tuple:
    """(best take value minus best look-or-check value, the best take's predicted success) at the first planner decision
    of the value-of-information planner: how close its take-or-gather choice is to a tie (fragility diagnostic,
    review finding 15)."""
    g, h = st.goal, C.freeze_hist(st.hist)
    C.expand(pred, [(g, h, st.steps_left, st.takes_left)])
    qv = C.q_values(pred, g, h, st.steps_left, st.takes_left, {})
    qt = max(q for a, q in qv if a[0] == "take")
    qi = max(q for a, q in qv if a[0] != "take")
    bt = max(((a, q) for a, q in qv if a[0] == "take"), key=lambda z: z[1])[0]
    p = float(pred.get([(g, h, bt)])[0][0])
    return qt - qi, p


__all__ = ["FromCache", "Isolated", "value", "episode_values", "first_error", "root_margin", "W", "np"]
