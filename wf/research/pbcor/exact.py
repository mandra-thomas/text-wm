"""Exact references and exact (perfect) learners of every training arm, by enumeration of the house's 3,136 hidden states.

Everything a privileged logger's choice can reveal about the hidden state is *which box the goal object can be taken
from now* (its box, when it is in the house and that box is unlocked, else none): the house module's privileged policy
reads the layout only through that. For the two possible goals this is a pair, the joint signature j(z) in 0..48
(7 x 7). So for any history h, task line g and action a, every quantity needed is

    J[j, o] = sum over states z with signature j of  p(z | g) * lik(h | z) * p(o | z, a)        (interventional mass)
    M_g[j]  = product over the logged actions (the queried one included) of mu(a_s | h_s, g, j)  (choice factor)

and an arm's perfect learner predicts p(o) proportional to sum_j K[j] J[j, o] with an arm-specific factor K.
Interventional: K = 1. Maximum likelihood on the privileged data: K = M. Stabilised inverse-propensity weights
W = prod m(a_s | h_s, g) / mu(a_s | h_s, g, j) clipped at c: K = M * min(W, c).

The module is checked against the house module's own exact functions (tests/research/test_PB_COR.py).
"""
from __future__ import annotations

import functools

import numpy as np

from wf.research.house import world as W

S = W.N_STATES
NJ = (W.K + 1) ** 2
# observation ids: the W6 order (LOOK_NONE, LOOK_0, LOOK_1, LOOK_01, TAKE_OK, TAKE_FAIL, CHECK_LOCKED, CHECK_UNLOCKED)
OBS = (("look", frozenset()), ("look", frozenset({0})), ("look", frozenset({1})), ("look", frozenset({0, 1})),
       ("take", True), ("take", False), ("check", True), ("check", False))
OBS_OF_KIND = {"look": (0, 1, 2, 3), "take": (4, 5), "check": (6, 7)}
KIND = [a[0] for a in W.ACTIONS]
FIRST = np.array([OBS_OF_KIND[k][0] for k in KIND])            # first observation id of each action's outcomes
NOUT = np.array([len(OBS_OF_KIND[k]) for k in KIND])


def obs_id(a: tuple, o) -> int:
    if a[0] == "look":
        s = frozenset(o)
        return (1 if 0 in s else 0) + (2 if 1 in s else 0)
    if a[0] == "take":
        return 4 if o else 5
    return 6 if o else 7


def obs_of_id(i: int):
    return OBS[i][1]


def _sig(obj: int) -> np.ndarray:
    loc = W.S_LOC0 if obj == 0 else W.S_LOC1
    lk = np.where(loc > 0, W.S_LOCKS[np.arange(S), np.clip(loc - 1, 0, W.K - 1)], 1)
    return np.where((loc > 0) & (lk == 0), loc, 0).astype(int)


SIG = np.stack([_sig(0), _sig(1)])                              # (2, S): box the object can be taken from, 0 none
JOINT = SIG[0] * (W.K + 1) + SIG[1]                              # (S,)
JS = np.stack([np.arange(NJ) // (W.K + 1), np.arange(NJ) % (W.K + 1)])     # (2, 49): the signature of each object
ONEHOT = np.zeros((S, NJ)); ONEHOT[np.arange(S), JOINT] = 1.0


@functools.lru_cache(maxsize=None)
def lik_table() -> np.ndarray:
    """(4 carried sets, 24 actions, 4 outcomes, S): P(outcome | state, action) given which objects are carried.
    Outcomes beyond an action's own are 0. Carried set index: bit 0 object 0, bit 1 object 1."""
    out = np.zeros((4, W.N_ACTIONS, 4, S))
    for c in range(4):
        carried = frozenset(o for o in (0, 1) if c >> o & 1)
        for ai, a in enumerate(W.ACTIONS):
            for k, oi in enumerate(OBS_OF_KIND[a[0]]):
                out[c, ai, k] = W._obs_lik(a, obs_of_id(oi), carried)
    return out


@functools.lru_cache(maxsize=None)
def prior(gen: str, task: int) -> np.ndarray:
    return W.prior_vector(gen, task)


# ------------------------------------------------------------------------------------------------ the logger


def choice_rows(task: int, know: W.Know, eps: float, policy: str = "priv") -> np.ndarray:
    """(49, 24): the logging policy's choice probabilities for each joint signature, after a history summary."""
    uni = eps / W.N_ACTIONS
    if policy == "tester":
        return np.full((NJ, W.N_ACTIONS), 1.0 / W.N_ACTIONS)
    goal = task if task in (0, 1) else None
    if policy == "same" or goal is None or goal in know.carried:
        row = (1 - eps) * W.informed_dist(task, know, None) + uni
        return np.broadcast_to(row, (NJ, W.N_ACTIONS))
    none_layout = (0, 0, (0,) * W.K)
    search = (1 - eps) * W.informed_dist(task, know, none_layout) + uni
    out = np.empty((NJ, W.N_ACTIONS))
    s = JS[goal]
    out[:] = search
    for b in range(1, W.K + 1):
        r = np.full(W.N_ACTIONS, uni)
        r[W.ACTION_INDEX[("take", goal, b)]] += 1 - eps
        out[s == b] = r
    return out


# ------------------------------------------------------------------------------------------------ one context


class Context:
    """A history under one task line: interventional state weights and, for the privileged logger, the choice factor M,
    the stabilised weight factor and the marginal (transcript-only) propensities, per joint signature."""

    def __init__(self, gen: str, task: int, eps: float, hist: list = (), w: np.ndarray | None = None):
        self.gen, self.task, self.eps = gen, task, eps
        self.w = prior(gen, task).copy()                         # interventional weights (unnormalised)
        self.know = W.Know()
        self.M = np.ones(NJ)                                     # product of mu over the logged actions
        self.N = np.ones(NJ)                                     # product of the marginal propensities m (constant in j)
        self.length = 0
        for a, o in hist:
            self.push(tuple(a), o)

    def copy(self) -> "Context":
        c = object.__new__(Context)
        c.gen, c.task, c.eps, c.length = self.gen, self.task, self.eps, self.length
        c.w, c.M, c.N, c.know = self.w.copy(), self.M.copy(), self.N.copy(), self.know.copy()
        return c

    def carried_idx(self) -> int:
        return sum(1 << o for o in self.know.carried)

    def rows(self) -> np.ndarray:
        return choice_rows(self.task, self.know, self.eps)

    def marginal(self, rows: np.ndarray | None = None) -> np.ndarray:
        """m(a | h, g): the logger's choice probabilities averaged over its own posterior of the hidden state (what a
        perfect transcript-only propensity model learns)."""
        rows = self.rows() if rows is None else rows
        b = (self.w @ ONEHOT) * self.M
        return (b @ rows) / b.sum()

    def push(self, a: tuple, o) -> None:
        ai = W.ACTION_INDEX[a]
        rows = self.rows()
        m = self.marginal(rows)
        self.M = self.M * rows[:, ai]
        self.N = self.N * m[ai]
        self.w = self.w * lik_table()[self.carried_idx(), ai, obs_id(a, o) - FIRST[ai]]
        self.know.update(a, o)
        self.length += 1

    def J(self, ai: int) -> np.ndarray:
        """(49, n outcomes) interventional mass for action ai."""
        L = lik_table()[self.carried_idx(), ai, :NOUT[ai]]
        return (ONEHOT.T @ (self.w[:, None] * L.T))

    def factor(self, ai: int) -> tuple:
        """(M including the query's choice, stabilised weight W including the query's) per joint signature."""
        rows = self.rows()
        M = self.M * rows[:, ai]
        return M, self.N * self.marginal(rows)[ai] / M


def _norm(x):
    z = x.sum()
    return x / z if z > 0 else np.full_like(x, np.nan)


def learner(kind: tuple, gen: str, eps: float, task: int, hist: list, query: tuple) -> np.ndarray:
    """The perfect learner's outcome distribution for a query under a shown task line. kind:
      ("int",)            interventional target; also the learner of replayed and same-information data, of unclipped
                          exact weights, of consistent hidden-state propensities and of soft interventional targets
      ("obs",)            maximum likelihood on the privileged data; also the learner of any weights that are a function
                          of the transcript alone, and of soft observational targets
      ("clip", c)         exact stabilised weights clipped at c
      ("mix", k)          a share k of the episodes comes from the random tester
      ("rand", q)         the shown line is redrawn uniformly in a share q of the episodes
      ("cons", lam)       maximum likelihood plus lam times the task-line consistency penalty (see cons_solve)"""
    ai = W.ACTION_INDEX[tuple(query)]
    if kind[0] in ("int", "obs", "clip", "mix"):
        c = Context(gen, task, eps, hist)
        J = c.J(ai)
        if kind[0] == "int":
            return _norm(J.sum(0))
        M, Wt = c.factor(ai)
        if kind[0] == "obs":
            return _norm(M @ J)
        if kind[0] == "clip":
            return _norm((M * np.minimum(Wt, kind[1])) @ J)
        t = (1.0 / W.N_ACTIONS) ** (c.length + 1)
        return _norm(((1 - kind[1]) * M + kind[1] * t) @ J)
    joint = []                                                    # (3 tasks, outcomes): logged mass under each true task
    for g in range(3):
        c = Context(gen, g, eps, hist)
        M, _ = c.factor(ai)
        joint.append(M @ c.J(ai) / 3.0)
    joint = np.array(joint)
    if kind[0] == "rand":
        q = kind[1]
        return _norm((1 - q) * joint[task] + q * joint.mean(0))
    if kind[0] == "cons":
        return cons_solve(joint, kind[1])[task]
    raise ValueError(kind)


def cons_solve(joint: np.ndarray, lam: float, iters: int = 400) -> np.ndarray:
    """Pointwise minimiser over three outcome distributions f_0, f_1, f_2 (one per task line) of

        sum_g sum_o joint[g, o] * (-log f_g(o))  +  lam * sum_g n_g * (1/3) sum_g' KL(f_g || f_g')

    with n_g = joint[g].sum(): the population form of the training penalty (for each step of each episode, the divergence
    of the prediction under the shown line from the prediction under a line drawn uniformly). Newton-free: full-batch
    gradient descent with line search on the logits."""
    n = joint.sum(1)
    tot = n.sum()
    P = joint / tot
    nn = n / tot
    ok = P.sum(0) > 0
    P = P[:, ok]
    k = P.shape[1]
    if k == 1:
        out = np.zeros((3, joint.shape[1])); out[:, ok] = 1.0
        return out
    eps = 1e-9
    x = np.log(P / P.sum(1, keepdims=True) + eps)

    def f_g(x):
        lf = x - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)) - x.max(1, keepdims=True)
        f = np.exp(lf)
        diff = lf[:, None, :] - lf[None, :, :]                   # (g, g', o)
        kl = (f[:, None, :] * diff).sum(-1)                      # (g, g')
        val = -(P * lf).sum() + lam * (nn[:, None] * kl).sum() / 3.0
        # gradients with respect to lf treated through softmax
        dlf = -P.copy()
        wt = lam * nn[:, None, None] / 3.0
        dlf += (wt * f[:, None, :] * (diff + 1.0)).sum(1)
        dlf -= (wt * f[:, None, :]).sum(0)
        grad = dlf - f * dlf.sum(1, keepdims=True)
        return val, grad

    from scipy.optimize import minimize
    r = minimize(lambda v: (lambda a: (a[0], a[1].ravel()))(f_g(v.reshape(3, k))), x.ravel(), jac=True,
                 method="L-BFGS-B", options={"maxiter": iters, "ftol": 1e-15, "gtol": 1e-12})
    x = r.x.reshape(3, k)
    f = np.exp(x - x.max(1, keepdims=True)); f /= f.sum(1, keepdims=True)
    out = np.zeros((3, joint.shape[1])); out[:, ok] = f
    return out
