"""Local slope of the round-to-round map of the exact full-history learner in the house (PB-ILC, step 3).

Collector: with probability eps uniform; otherwise with probability lam the informed privileged component, else the
soft planner on the previous predictor. Learner: the exact logged conditional of the round's collector (fresh data).

The new value at (history h, take b) depends on the old predictor only at h and at the prefixes of h. Ordered by
prefix, the map's Jacobian is block triangular, so its eigenvalues are those of the 6 x 6 diagonal blocks, one per
history. With w_h(s) the state weights at h (prefix choices included), u = (1 - eps)(1 - lam), base_b(s) the part of
the take's probability that does not involve the predictor and pi_b the planner's take probability,

    F_b = sum_s w succ_b (base_b + u pi_b) / sum_s w (base_b + u pi_b),
    dF_b/dpi_b = u (W_b B_b - A_b W) / (B_b + u pi_b W)^2,   W = sum w, W_b = sum w succ_b, A_b = sum w succ_b base_b,
                                                             B_b = sum w base_b,
    block = diag(dF/dpi) (diag pi - pi pi^T) / temperature.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.theory_ae.house_loop import SUCC

SUCC_F = SUCC.astype(float)


def planner_row(q: np.ndarray, n_unlooked: int, T: float, v: float = 0.2) -> np.ndarray:
    """Soft planner's probabilities of the six goal takes."""
    x = np.r_[q / T, v / T if n_unlooked else -np.inf]
    x = np.exp(x - x.max())
    return (x / x.sum())[:6]


class Local:
    """The round map at one decision point, given the state weights there."""

    def __init__(self, task: int, hist: tuple, w: np.ndarray, eps: float, lam: float, T: float):
        know = X.know_of(list(hist))
        self.nu, self.T, self.u = W.K - len(know.looked), T, (1 - eps) * (1 - lam)
        col = W._priv_action_matrix(task, W._know_key(know))
        idx = [W.ACTION_INDEX[("take", task, b)] for b in range(1, W.K + 1)]
        base = eps / W.N_ACTIONS + (1 - eps) * lam * col[:, idx]
        s = SUCC_F[task].T                                   # states x boxes
        self.W = w.sum()
        self.Wb, self.B, self.A = w @ s, w @ base, w @ (s * base)

    def F(self, q):
        pi = planner_row(q, self.nu, self.T)
        den = self.B + self.u * pi * self.W
        return np.where(den > 0, (self.A + self.u * pi * self.Wb) / np.where(den > 0, den, 1), q)

    def fixed_point(self, tol=1e-13, itmax=200000):
        """Damped iteration from the interventional-like value; step halved until it converges. The fixed point of a
        decision point is unique when every dF_b/dpi_b <= 0 (see the note)."""
        step = 0.5
        while step > 1e-4:
            q = self.Wb / self.W
            for _ in range(itmax):
                d = self.F(q) - q
                if np.abs(d).max() < tol:
                    return q
                q = q + step * d
                if _ > 5000:
                    break
            step /= 2
        raise RuntimeError(f"no convergence: {np.abs(d).max()}")

    def dpi(self, q):
        pi = planner_row(q, self.nu, self.T)
        den = self.B + self.u * pi * self.W
        return np.where(den > 0, self.u * (self.Wb * self.B - self.A * self.W) / np.where(den > 0, den, 1) ** 2, 0.0)

    def block(self, q):
        pi = planner_row(q, self.nu, self.T)
        return self.dpi(q)[:, None] * (np.diag(pi) - np.outer(pi, pi)) / self.T

    def slopes(self, q, hist) -> tuple[float, float]:
        """(most negative eigenvalue, most negative eigenvalue among directions that treat interchangeable boxes
        alike). Boxes are interchangeable when the history contains the same facts about them."""
        J = self.block(q)
        full = np.linalg.eigvals(J).real.min()
        facts: dict = {}
        for b in range(1, W.K + 1):
            f = tuple((t, a[0], a[1] if a[0] == "take" else -1, tuple(sorted(o)) if isinstance(o, frozenset) else o)
                      for t, (a, o) in enumerate(hist) if a[-1] == b)
            facts.setdefault(f, []).append(b - 1)
        cl = list(facts.values())
        R = np.array([[J[c1[0], c2].sum() for c2 in cl] for c1 in cl])
        return float(full), float(np.linalg.eigvals(R).real.min())


class HouseMap:
    """Fixed point of the full map, decision point by decision point along each history."""

    def __init__(self, gen: str, eps: float, lam: float, T: float):
        self.gen, self.eps, self.lam, self.T = gen, eps, lam, T
        self._w: dict = {}
        self._q: dict = {}

    def local(self, task, hist) -> Local:
        return Local(task, hist, self.weights(task, hist), self.eps, self.lam, self.T)

    def q_star(self, task, hist):
        k = (task, hist)
        if k not in self._q:
            self._q[k] = self.local(task, hist).fixed_point()
        return self._q[k]

    def weights(self, task, hist):
        k = (task, hist)
        if k in self._w:
            return self._w[k]
        if not hist:
            w = W.prior_vector(self.gen, task)
        else:
            h, (a, o) = hist[:-1], hist[-1]
            know = X.know_of(list(h))
            ai = W.ACTION_INDEX[a]
            if task in know.carried:
                same = W.informed_dist(task, know, None)[ai]
            else:
                q = self.q_star(task, h)
                un = W.K - len(know.looked)
                pi = planner_row(q, un, self.T)
                if a[0] == "take" and a[1] == task:
                    same = pi[a[2] - 1]
                elif a[0] == "look" and a[1] not in know.looked:
                    same = (1 - pi.sum()) / un
                else:
                    same = 0.0
            col = W._priv_action_matrix(task, W._know_key(know))[:, ai]
            p = self.eps / W.N_ACTIONS + (1 - self.eps) * (self.lam * col + (1 - self.lam) * same)
            w = self.weights(task, h) * p * W._obs_lik(a, o, frozenset(know.carried))
            w = w / w.sum()
        self._w[k] = w
        return w
