"""Round dynamics of the mixed informed collector at the empty history and on whole histories (PB-ILC, step 3)."""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.ilc import slope as SL
from wf.research.iterated.planners import fast_interventional


def root_chain(planner: str, N: int, rounds: int, seed: int, eps=0.2, lam=0.5, T=0.05, tau=0.5, freeze=False,
               gen="LR1") -> np.ndarray:
    """The count learner's six estimates at the empty history, rounds x 6, simulated from the empty history's own map
    plus Poisson counts (no other history matters there). No free parameter."""
    rng = np.random.default_rng([seed, 77])
    L = SL.Local(0, (), W.prior_vector(gen, 0), eps, lam, T)
    q0 = L.Wb / L.W
    q, out = q0.copy(), []
    for _ in range(rounds):
        d = q0 if freeze else q
        if planner == "soft":
            pi = SL.planner_row(d, 6, T)
        else:
            pi = np.zeros(6)
            if d.max() >= tau:
                pi[int(np.argmax(d))] = 1.0
        s = rng.poisson(N / 3 * (L.A + L.u * pi * L.Wb))
        f = rng.poisson(N / 3 * np.maximum(L.B - L.A + L.u * pi * (L.W - L.Wb), 0))
        q = np.where(s + f > 0, s / np.maximum(s + f, 1), q)
        out.append(q)
    return np.array(out)


def alternation(q: np.ndarray, burn: int = 5) -> dict:
    """Lag-1 and lag-2 autocorrelation of the between-box contrasts (estimate minus the mean over boxes)."""
    x = q[burn:] - q[burn:].mean(1, keepdims=True)
    v = (x * x).mean()
    return {"lag1": float((x[1:] * x[:-1]).mean() / v), "lag2": float((x[2:] * x[:-2]).mean() / v),
            "top_repeats": float(np.mean(q[burn:].argmax(1)[1:] == q[burn:].argmax(1)[:-1]))}


class ExactLoop:
    """The exact full-history learner's loop on a prefix-closed set of decision points, trained on fresh data."""

    def __init__(self, points: set, eps=0.2, lam=0.5, T=0.05, gen="LR1"):
        self.points = sorted(points, key=lambda p: (len(p[1]), repr(p)))
        self.kw = (gen, eps, lam, T)
        self.q = {(t, h): np.array([fast_interventional(gen, t, h, ("take", t, b)) for b in range(1, 7)])
                  for t, h in self.points}

    def step(self):
        m = SL.HouseMap(*self.kw)
        m._q = self.q
        self.q = {(t, h): m.local(t, h).F(self.q[(t, h)]) for t, h in self.points}
        return self.q


def decision_points(cells: list) -> set:
    """Every prefix of the given goal-task histories at which the goal is not yet carried."""
    from wf.research.iterated import exact as X
    pts = set()
    for c in cells:
        if c["task"] in (0, 1):
            h = tuple(c["hist"])
            pts |= {(c["task"], h[:i]) for i in range(len(h) + 1)}
    return {p for p in pts if p[0] not in X.know_of(list(p[1])).carried}
