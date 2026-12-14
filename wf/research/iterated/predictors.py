"""Predictors and trainers for W9's CPU infrastructure (spec section 6).

ExactInterventional   the environment's exact interventional predictive distribution (an oracle; a perfect world model).
ExactLearner          the exact logged conditional of a given behaviour policy (what an unlimited learner of that
                      policy's data would predict); `ExactLearnerTrainer` fits it.
TabularPredictor      a count model over observation outcomes, fitted by `TabularTrainer`. It is a learner of
                      limited capacity: it keys on a summary of the history (`world._know_key`: boxes looked into,
                      where objects were seen, failed takes, checked locks, carried objects), not the full history, so
                      it ignores how many times a box was looked into, and it backs off hierarchically from specific to
                      coarse keys with Dirichlet smoothing.

Back-off schemes (the learner's inductive bias about the task line):
  "aware"   (task, summary, action) -> (summary, action) -> (action,) -> (action type,) -> uniform
            The task line is used where data exist and shrinks toward a task-blind estimate where they are thin.
  "blind"   (summary, action) -> (action,) -> (action type,) -> uniform        (task-invariant by construction)
  "task"    (task, summary, action) -> (task, action) -> (task, action type) -> uniform
            The task line is kept at every level (no shrinkage toward invariance).

Every predictor can also sample an observation (`sample_obs`), so it can generate model rollouts.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.iterated.episodes import training_transitions

LOOK_OUTCOMES = (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1}))
BOOL_OUTCOMES = (False, True)


def outcomes_for(a: tuple) -> tuple:
    return LOOK_OUTCOMES if a[0] == "look" else BOOL_OUTCOMES


class ExactInterventional:
    name = "exact_interventional"

    def __init__(self, gen: str):
        self.gen = gen

    def p_success(self, task: int, history: list, query: tuple) -> float:
        return X.interventional(self.gen, task, history, query)

    def sample_obs(self, task: int, history: list, action: tuple, rng: np.random.Generator):
        return X.posterior_sample_obs(self.gen, task, history, action, rng)


class ExactLearner:
    """What an unlimited learner of a history-generating policy's real episodes would predict: the exact logged
    conditional of `policy` (memoized, because later policies query earlier predictors). It can also sample."""
    name = "exact_learner"

    def __init__(self, gen: str, policy):
        self.gen, self.policy, self._memo = gen, policy, {}

    def __getstate__(self):
        return {"gen": self.gen, "policy": self.policy, "_memo": {}}

    def describe(self):
        return {"class": "ExactLearner", "gen": self.gen}

    def p_success(self, task: int, history: list, query: tuple) -> float:
        key = (task, tuple(history), query)
        if key not in self._memo:
            p = X.observational(self.gen, task, history, query, self.policy)
            if p is None:
                raise ValueError("the policy never produces this history (exploration must be above zero)")
            self._memo[key] = p
        return self._memo[key]

    def sample_obs(self, task: int, history: list, action: tuple, rng: np.random.Generator):
        return X.sample_obs_from_weights(X.joint_weights(self.gen, task, history, action, self.policy), history,
                                         action, rng)


class ExactLearnerTrainer:
    """Milestone M1(a): the predictor of round k is the exact logged conditional of round k's policy (real data,
    "fresh" mode). It ignores the sampled episodes, so a run shows the population dynamics with no sampling error."""
    name = "exact_learner"

    def __init__(self, gen: str):
        self.gen = gen

    def train(self, episodes: list, rng, ctx):
        if ctx.mode != "fresh" or ctx.collector.kind != "policy":
            raise NotImplementedError("the exact learner needs real episodes and fresh mode")
        return ExactLearner(self.gen, ctx.policies[-1])


def _levels(scheme: str, task: int, kk: tuple, ai: int, atype: str) -> list:
    if scheme == "aware":
        return [("T", task, kk, ai), ("S", kk, ai), ("A", ai), ("Y", atype)]
    if scheme == "blind":
        return [("S", kk, ai), ("A", ai), ("Y", atype)]
    if scheme == "task":
        return [("T", task, kk, ai), ("TA", task, ai), ("TY", task, atype)]
    raise ValueError(scheme)


class TabularPredictor:
    def __init__(self, scheme: str = "aware", alpha: float = 1.0):
        self.scheme, self.alpha = scheme, float(alpha)
        self.counts: dict = defaultdict(lambda: defaultdict(float))   # key -> outcome -> count
        self.name = f"tabular_{scheme}_a{alpha:g}"

    def __getstate__(self):
        return {"scheme": self.scheme, "alpha": self.alpha,
                "counts": {k: dict(v) for k, v in self.counts.items()}, "name": self.name}

    def __setstate__(self, st):
        self.scheme, self.alpha, self.name = st["scheme"], st["alpha"], st["name"]
        self.counts = defaultdict(lambda: defaultdict(float))
        for k, v in st["counts"].items():
            self.counts[k].update(v)

    # ---------------------------------------------------------------------------------------------- fitting
    def add(self, task: int, know: W.Know, a: tuple, o, weight: float = 1.0) -> None:
        kk = W._know_key(know)
        for key in _levels(self.scheme, task, kk, W.ACTION_INDEX[a], a[0]):
            self.counts[key][o] += weight

    def fit_episodes(self, episodes: list) -> "TabularPredictor":
        for ep in episodes:
            for hist, a, target, _ in training_transitions(ep):
                self.add(ep.task, X.know_of(hist), a, target)
        return self

    # ---------------------------------------------------------------------------------------------- prediction
    def dist(self, task: int, know: W.Know, a: tuple) -> dict:
        outs = outcomes_for(a)
        p = {o: 1.0 / len(outs) for o in outs}                       # top of the hierarchy: uniform
        for key in reversed(_levels(self.scheme, task, W._know_key(know), W.ACTION_INDEX[a], a[0])):
            c = self.counts.get(key)
            if not c:
                continue
            n = sum(c.values())
            p = {o: (c.get(o, 0.0) + self.alpha * p[o]) / (n + self.alpha) for o in outs}
        return p

    def p_success(self, task: int, history: list, query: tuple) -> float:
        # The learner is not told any rule (not even that a carried object cannot be taken again): it learns from data.
        return float(self.dist(task, X.know_of(history), query)[True])

    def sample_obs(self, task: int, history: list, action: tuple, rng: np.random.Generator):
        p = self.dist(task, X.know_of(history), action)
        outs = list(p)
        return outs[int(rng.choice(len(outs), p=np.array([p[o] for o in outs])))]

    def n_keys(self) -> int:
        """Number of distinct most-specific keys seen (a crude size of the learned table)."""
        top = "T" if self.scheme in ("aware", "task") else "S"
        return sum(1 for k in self.counts if k[0] == top)


class TabularTrainer:
    def __init__(self, scheme: str = "aware", alpha: float = 1.0):
        self.scheme, self.alpha = scheme, alpha
        self.name = f"tabular_{scheme}_a{alpha:g}"

    def train(self, episodes: list, rng, ctx) -> TabularPredictor:
        return TabularPredictor(self.scheme, self.alpha).fit_episodes(episodes)
