"""W9 v2: learners for the house iterated loop (notes/research/W9v2_design.md, section 4).

Both learners predict the success of a take from a CELL: the task line, the history and the queried take. Both
implement the reduced theory's update (iterated_learning_dynamics.md, section 1) cell by cell,

    q_k(cell) = (S_k(cell) + A * prior(cell)) / (C_k(cell) + A),
    C_k = sum_{r <= k} rho^(k - r) n_r(cell),   S_k = sum_{r <= k} rho^(k - r) n_r(cell) s_r(cell),

where n_r is the number of times round r's data contain the cell (the take chosen after that history under that task)
and s_r the share of those takes that succeeded. rho is RETENTION (0: each round trains on its own data only, "fresh";
1: all data are kept, "accumulate"; in between: old rounds down-weighted). A is the pseudo-count of a PRIOR (a
pretrained tendency), centred on the prior predictor's value. Where a cell has no data, no retained data and no prior
(C_k + A = 0), the previous predictor's value is kept (the theory's "not retrained"); in round 0 that is the start
predictor.

PopulationLearner  n_r and s_r are their EXACT expectations for N episodes of round r's collector:
                   n_r = N * P(task) * P(history, query chosen | task) and s_r the exact logged conditional
                   (exact.joint_weights). No sampling noise: this is the population map. With rho 0 and A 0 it equals
                   W9's ExactLearner wherever the cell has positive probability (tested).
SampleLearner      n_r and s_r are COUNTS in the sampled episodes of round r (finite-sample effects). key "full" uses
                   the same cells as the population learner (its expected counts equal the population ones; tested);
                   key "summary" pools histories with the same summary (wf.research.house.world._know_key: boxes looked
                   into, where objects were seen, failed takes, checks, carried objects), a coarser learner that
                   generalises across histories the planner may tell apart.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X

P_TASK = 1.0 / 3.0          # tasks are drawn uniformly over the three task lines


class Chain:
    """The collectors of one run (round 0, 1, ...) and memoized exact (expected count, logged success) per cell."""

    def __init__(self, gen: str, n_episodes: float):
        self.gen, self.N = gen, float(n_episodes)
        self.policies: list = []
        self._memo: dict = {}

    def mass(self, r: int, task: int, hist: tuple, query: tuple) -> tuple[float, float]:
        key = (r, task, hist, query)
        got = self._memo.get(key)
        if got is None:
            w = X.joint_weights(self.gen, task, list(hist), query, self.policies[r])
            z = float(w.sum())
            s = X.success_from_weights(w, list(hist), query) if z > 0 else 0.0
            got = (self.N * P_TASK * z, float(s))
            self._memo[key] = got
        return got


class _Base:
    def __init__(self, k: int, rho: float, A: float, prior, prev):
        self.k, self.rho, self.A, self.prior, self.prev = int(k), float(rho), float(A), prior, prev
        self._memo: dict = {}

    def _counts(self, task, hist, query) -> tuple[float, float]:
        raise NotImplementedError

    def p_success(self, task: int, history, query: tuple) -> float:
        hist = tuple(history)
        key = (task, hist, query)
        v = self._memo.get(key)
        if v is None:
            C, S = self._counts(task, hist, query)
            if C > 0 or self.A > 0:
                v = (S + (self.A * self.prior.p_success(task, hist, query) if self.A > 0 else 0.0)) / (C + self.A)
            elif self.rho == 1.0 and getattr(self, "start", None) is not None:
                # all data kept and still none on this cell: no earlier round had any either, so every earlier
                # predictor kept the start value (a shortcut through the chain of previous predictors)
                v = self.start.p_success(task, hist, query)
            else:
                v = self.prev.p_success(task, hist, query)
            self._memo[key] = float(v)
        return v

    def count(self, task: int, history, query: tuple) -> float:
        """C_k: the (retention-weighted) amount of data behind this cell's prediction."""
        return self._counts(task, tuple(history), query)[0]


class PopulationLearner(_Base):
    name = "population"

    def __init__(self, chain: Chain, k: int, rho: float = 0.0, A: float = 0.0, prior=None, prev=None):
        super().__init__(k, rho, A, prior, prev)
        self.chain = chain

    def _counts(self, task, hist, query):
        C = S = 0.0
        for r in range(self.k, -1, -1):
            wt = self.rho ** (self.k - r)
            if wt == 0.0:
                break
            n, s = self.chain.mass(r, task, hist, query)
            C += wt * n
            S += wt * n * s
        return C, S


_SUMMARY: dict = {}


def _summary(hist: tuple) -> tuple:
    """world._know_key of the history, cached (bounded: the cache is emptied when it grows past 500,000 entries)."""
    v = _SUMMARY.get(hist)
    if v is None:
        if len(_SUMMARY) > 500_000:
            _SUMMARY.clear()
        v = _SUMMARY[hist] = W._know_key(X.know_of(list(hist)))
    return v


def cell_key(key: str, task: int, hist: tuple, query: tuple):
    if key == "full":
        return (task, hist, query)
    if key == "summary":
        return (task, _summary(hist), query)
    raise ValueError(key)


def count_round(episodes: list, key: str) -> dict:
    """{cell: [takes, successes]} for every take in the round's episodes (any object, any chooser)."""
    out: dict = {}
    for ep in episodes:
        hist: list = []
        for st in ep.steps:
            if st.action[0] == "take":
                c = out.setdefault(cell_key(key, ep.task, tuple(hist), st.action), [0.0, 0.0])
                c[0] += 1.0
                c[1] += float(bool(st.obs))
            hist.append((st.action, st.obs))
    return out


class SampleLearner(_Base):
    name = "sample"

    def __init__(self, round_counts: list, k: int, key: str = "full", rho: float = 0.0, A: float = 0.0, prior=None,
                 prev=None):
        super().__init__(k, rho, A, prior, prev)
        self.round_counts, self.key = round_counts, key

    def _counts(self, task, hist, query):
        ck = cell_key(self.key, task, hist, query)
        C = S = 0.0
        for r in range(self.k, -1, -1):
            wt = self.rho ** (self.k - r)
            if wt == 0.0:
                break
            c = self.round_counts[r].get(ck)
            if c is not None:
                C += wt * c[0]
                S += wt * c[1]
        return C, S


def collect(gen: str, policy, n: int, rng: np.random.Generator, n_steps: int = 6) -> list:
    """n real episodes of the collector (W9's RealCollector stream layout: a world stream and an action stream)."""
    from wf.research.iterated.collectors import RealCollector
    return RealCollector(gen, n, n_steps).collect(policy, rng)
