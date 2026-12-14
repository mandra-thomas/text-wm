"""W9 v2: planners and collectors for the house iterated loop (notes/research/W9v2_design.md, section 3).

A PLANNER turns a success predictor into a policy. Two rules, both reading only the history and the predictor:

  soft       W9's rule (policies.SoftPolicy): for a task naming an object not yet carried, draw among the six takes of
             that object, weight exp(p_hat / temperature) each, and looking into an unlooked box, weight
             exp(look_value / temperature) in total. Smooth: small prediction errors change behaviour a little.
  threshold  W8's commit rule (wf/research/w8/planner.py, without the step budget): take the object from the box with
             the highest p_hat if that p_hat is at least tau (ties: lowest box); otherwise look into the lowest-numbered
             box not yet looked into; if every box has been looked into, take from the argmax box. Deterministic, so a
             pessimistic predictor can stop the planner from ever trying a take (the lock-in channel).
Otherwise (explore task, object carried) both act as B's same-information player.

A COLLECTOR is the policy that gathers the data: with probability eps a uniformly random action; otherwise, with
probability priv_mix, a PRIVILEGED component (reads the hidden layout); otherwise the planner. Privileged kinds:
  informed   B's privileged player (takes where it knows the goal can be taken, otherwise searches);
  anti       takes the goal object uniformly from the boxes where the take would FAIL
             (wf/research/theory_ae/house_loop.py, AntiSoftPolicy, unchanged logic).
priv_mix 0 is the same-information collector, 1 the privileged collector (its choices then never depend on the
predictor), in between the mixed collector.

Every collector reports `action_prob` (exact, per hidden state when a privileged component is present), so the exact
logged conditional of its data (exact.joint_weights) and the expected visit count of any history are computable.

PlantedPredictor is the exact interventional predictor with the log-odds of the goal takes shifted by a constant
(optimistic +c, pessimistic -c); settled takes (exact probability 0 or 1) are left exact. It is the start (round -1)
predictor and the prior of the learners.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.theory_ae.house_loop import N_FAIL, SUCC

N = W.N_ACTIONS
SUCC_F = SUCC.astype(float)
PLANNERS = ("soft", "threshold")
PRIV_KINDS = ("informed", "anti")


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def _sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


_PRIOR: dict = {}
_POST: "OrderedDict" = None
_POST_MAX = 4096


def _prior(gen: str, task: int) -> np.ndarray:
    v = _PRIOR.get((gen, task))
    if v is None:
        v = _PRIOR[(gen, task)] = W.prior_vector(gen, task)
    return v


def _posterior(gen: str, task: int, hist: tuple) -> np.ndarray:
    """Unnormalised interventional state weights given the history (world.posterior_weights with policy None), built
    by extending the cached parent history one step at a time (LRU cache)."""
    global _POST
    if _POST is None:
        from collections import OrderedDict
        _POST = OrderedDict()
    key = (gen, task, hist)
    w = _POST.get(key)
    if w is not None:
        _POST.move_to_end(key)
        return w
    if not hist:
        w = _prior(gen, task)
    else:
        a, o = hist[-1]
        carried = frozenset(X.know_of(list(hist[:-1])).carried)
        w = _posterior(gen, task, hist[:-1]) * W._obs_lik(a, o, carried)
    _POST[key] = w
    if len(_POST) > _POST_MAX:
        _POST.popitem(last=False)
    return w


def fast_interventional(gen: str, task: int, hist: tuple, query: tuple) -> float:
    """exact.interventional (= world.take_success_prob with policy None), from the cached posterior."""
    w = _posterior(gen, task, hist)
    obj, b = query[1], query[2]
    if any(a[0] == "take" and a[1] == obj and o for a, o in hist):      # the object is already carried
        return 0.0
    z = float(w.sum())
    if z <= 0:
        raise ValueError("history has probability zero")
    return float(w @ SUCC_F[obj, b - 1]) / z


class PlantedPredictor:
    """Exact interventional success probability; for takes of the task-named object with 0 < p < 1 the log-odds are
    shifted by `shift` nats. shift 0 is the exact predictor. Memoized (histories are hashable tuples)."""

    def __init__(self, gen: str, shift: float = 0.0):
        self.gen, self.shift = gen, float(shift)
        self.name = f"planted_{gen}_{self.shift:+g}"
        self._memo: dict = {}

    def __getstate__(self):
        return {"gen": self.gen, "shift": self.shift, "name": self.name, "_memo": {}}

    def describe(self):
        return {"class": "PlantedPredictor", "gen": self.gen, "shift": self.shift}

    def p_success(self, task: int, history, query: tuple) -> float:
        key = (task, tuple(history), query)
        v = self._memo.get(key)
        if v is None:
            v = fast_interventional(self.gen, task, tuple(history), query)
            if self.shift != 0.0 and task == query[1] and 0.0 < v < 1.0:
                v = _sigmoid(_logit(v) + self.shift)
            self._memo[key] = v
        return v


def anti_row(task: int, know: W.Know, layout: tuple) -> np.ndarray:
    """The anti-informed component's action distribution in a given layout (house_loop.AntiSoftPolicy._anti_row)."""
    goal = task if task in (0, 1) else None
    if goal is None or goal in know.carried:
        return W.informed_dist(task, know, None)
    zi = int(np.flatnonzero((W.S_LOC0 == layout[0]) & (W.S_LOC1 == layout[1])
                            & np.all(W.S_LOCKS == np.array(layout[2]), axis=1))[0])
    p = np.zeros(N)
    for b in range(1, W.K + 1):
        if not SUCC[goal, b - 1, zi]:
            p[W.ACTION_INDEX[("take", goal, b)]] = 1.0 / N_FAIL[goal, zi]
    return p


def anti_col(task: int, know: W.Know, ai: int):
    """P(anti component chooses ai | history, state) for every state (vector), or a scalar."""
    goal = task if task in (0, 1) else None
    if goal is None or goal in know.carried:
        return float(W.informed_dist(task, know, None)[ai])
    a = W.ACTIONS[ai]
    if a[0] == "take" and a[1] == goal:
        return (~SUCC[goal, a[2] - 1]) / N_FAIL[goal]
    return 0.0


def _draw(p: np.ndarray, rng: np.random.Generator) -> int:
    """One draw from the distribution p (inverse CDF; much cheaper than Generator.choice for a 24-vector)."""
    c = np.cumsum(p)
    return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(p) - 1)


class PlannerPolicy:
    """A collector: exploration eps, privileged component (kind, share priv_mix), planner on `predictor`."""

    def __init__(self, predictor, planner: str = "soft", eps: float = 0.2, priv_mix: float = 0.0,
                 priv_kind: str = "informed", look_value: float = 0.2, temperature: float = 0.05, tau: float = 0.5):
        if planner not in PLANNERS or priv_kind not in PRIV_KINDS:
            raise ValueError((planner, priv_kind))
        if predictor is None:
            raise ValueError("v2 planners always have a predictor (round 0 uses the start predictor)")
        self.predictor, self.planner, self.eps = predictor, planner, float(eps)
        self.priv_mix, self.priv_kind = float(priv_mix), priv_kind
        self.look_value, self.temperature, self.tau = float(look_value), float(temperature), float(tau)
        self.requires_layout = self.priv_mix > 0
        self.name = (f"{planner}_e{self.eps:g}_l{self.priv_mix:g}{priv_kind[0] if self.priv_mix > 0 else ''}"
                     f"_{'T' + format(self.temperature, 'g') if planner == 'soft' else 'tau' + format(self.tau, 'g')}")
        self._memo: dict = {}

    def __getstate__(self):
        d = dict(vars(self))
        d["_memo"] = {}
        return d

    def describe(self):
        return {k: v for k, v in vars(self).items() if k not in ("predictor", "_memo")}

    # ------------------------------------------------------------------------------------------- planner part
    def informed_same(self, task: int, know: W.Know, history) -> np.ndarray:
        goal = task if task in (0, 1) else None
        if goal is None or goal in know.carried:
            return W.informed_dist(task, know, None)
        key = (task, tuple(history))
        got = self._memo.get(key)
        if got is not None:
            return got
        ps = np.array([self.predictor.p_success(task, list(history), ("take", goal, b)) for b in range(1, W.K + 1)],
                      dtype=float)
        if not np.all(np.isfinite(ps)):
            raise ValueError("the predictor gave a non-finite probability")
        unlooked = [b for b in range(1, W.K + 1) if b not in know.looked]
        p = np.zeros(N)
        if self.planner == "soft":
            x = np.full(N, -np.inf)
            for b in range(1, W.K + 1):
                x[W.ACTION_INDEX[("take", goal, b)]] = ps[b - 1] / self.temperature
            for b in unlooked:
                x[W.ACTION_INDEX[("look", b)]] = self.look_value / self.temperature - np.log(len(unlooked))
            x = np.exp(x - x.max())
            p = x / x.sum()
        else:
            best = int(np.argmax(ps))                     # first maximum: the lowest box
            if ps[best] >= self.tau or not unlooked:
                p[W.ACTION_INDEX[("take", goal, best + 1)]] = 1.0
            else:
                p[W.ACTION_INDEX[("look", min(unlooked))]] = 1.0
        self._memo[key] = p
        return p

    # ------------------------------------------------------------------------------------------- collector
    def act(self, task, know, history, layout, rng):
        if rng.random() < self.eps:
            return int(rng.integers(0, N)), "explore"
        if self.priv_mix > 0 and rng.random() < self.priv_mix:
            if layout is None:
                raise ValueError("a privileged component needs the hidden layout")
            row = W.informed_dist(task, know, layout) if self.priv_kind == "informed" else anti_row(task, know, layout)
            return _draw(row, rng), "guide"
        return _draw(self.informed_same(task, know, history), rng), "informed"

    def action_prob(self, task, know, history, ai):
        same = self.informed_same(task, know, history)[ai]
        if self.priv_mix > 0:
            if self.priv_kind == "informed":
                col = W._priv_action_matrix(task, W._know_key(know))[:, ai]
            else:
                col = anti_col(task, know, ai)
            inf = self.priv_mix * col + (1 - self.priv_mix) * same
        else:
            inf = same
        return (1 - self.eps) * inf + self.eps / N


def deployment(policy: PlannerPolicy) -> PlannerPolicy:
    """The same planner on the same predictor, used by a same-information agent with no exploration: the decisions the
    predictor would drive if deployed (regret is measured on these)."""
    return PlannerPolicy(policy.predictor, policy.planner, eps=0.0, priv_mix=0.0, look_value=policy.look_value,
                         temperature=policy.temperature, tau=policy.tau)
