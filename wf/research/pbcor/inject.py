"""Causal tests on the planner: put the measured task-line distortion into the exact predictor, or take it out of the
trained one (notes/research/PB_COR_design.md, section 7).

A predictor is the triple (R, C, G) of plan.py with a leading episode axis. The distortion of a trained model on one query
is the part of its task-line effect that the exact model does not have, outcome by outcome:

    X = [log f_aligned - log f_neutral] - [log T_aligned - log T_neutral]

(f the model, T the exact interventional model, probabilities floored at FLOOR). Injecting multiplies the exact aligned
distribution by exp(X) and renormalises; removing divides the model's aligned distribution by exp(X). Versions of X:
  hist    each query's own value (the profile over histories)
  depth   its mean within action kind, outcome and tree depth (root, after one step, after two)
  mean    its mean within action kind and outcome only (the average, the three depths weighted equally)
  shuf    the query's values permuted among queries of the same kind, depth and exact status
Means are over queries whose exact outcome is uncertain and whose history is possible."""
from __future__ import annotations

import numpy as np

from wf.research.pbcor import plan as PN

FLOOR = 1e-3
KIND_ID = np.array([0] * 6 + [1] * 6 + [2] * 6)                 # look, take, check


def to_full(p):
    """[(E, nodes, queries, 4)] for the three depths."""
    R, C, G = p
    E = R.shape[0]
    g = np.zeros((E, PN.NC * PN.NC, 6, 4)); g[..., 0] = G.reshape(E, -1, 6); g[..., 1] = 1 - g[..., 0]
    return [R[:, None], C, g]


def from_full(f):
    E = f[0].shape[0]
    return f[0][:, 0], f[1], f[2][..., 0].reshape(E, PN.NC, PN.NC, 6)


VAL = [PN.VALID, PN.VALID, np.array([[True, True, False, False]] * 6)]
KID = [KIND_ID, KIND_ID, np.ones(6, int)]


def flog(x):
    return np.log(np.clip(x, FLOOR, 1.0))


def goal_first(full, goals):
    """Swap the two single-object look outcomes when the goal is object 1, so outcome 1 always reports the goal."""
    out = []
    for x in full:
        y = x.copy()
        if y.shape[2] == PN.NA:
            m = goals == 1
            t = y[m][:, :, :6][..., [0, 2, 1, 3]]
            z = y[m]; z[:, :, :6] = t; y[m] = z
        out.append(y)
    return out


class Distortion:
    def __init__(self, f_al, f_ne, T_al, T_ne, goals, seed=0):
        self.goals = goals
        F, N, A, B = (goal_first(to_full(x), goals) for x in (f_al, f_ne, T_al, T_ne))
        self.F, self.A = F, A
        self.X, self.unc = [], []
        for d in range(3):
            x = (flog(F[d]) - flog(N[d]) - flog(A[d]) + flog(B[d])) * VAL[d]
            self.X.append(x)
            tot = A[d].sum(-1)
            self.unc.append((A[d].max(-1) < 1 - 1e-9) & (tot > 0.5) & self._possible(A, d))
        self.rng = np.random.default_rng([seed, 77])

    @staticmethod
    def _possible(A, d):
        """Nodes whose history has positive exact probability."""
        E = A[0].shape[0]
        if d == 0:
            return np.ones((E, 1, 1), bool)
        p1 = A[0][:, 0][:, PN.CH_A, PN.CH_O] > 0
        if d == 1:
            return p1[:, :, None]
        p2 = p1[:, :, None] & (A[1][:, :, PN.CH_A, PN.CH_O] > 0)
        return p2.reshape(E, -1)[:, :, None]

    def means(self) -> np.ndarray:
        """(3 depths, 3 kinds, 4 outcomes); NaN where a kind is absent at a depth."""
        out = np.full((3, 3, 4), np.nan)
        for d in range(3):
            for k in range(3):
                q = KID[d] == k
                if q.any():
                    m = self.unc[d][:, :, q]
                    if m.any():
                        out[d, k] = self.X[d][:, :, q][m].mean(0)
        return out

    def version(self, name):
        if name == "hist":
            return self.X
        mu = self.means()
        if name in ("mean", "depth"):
            if name == "mean":
                mu = np.repeat(np.nanmean(mu, 0)[None], 3, 0)
            mu = np.nan_to_num(mu)
            return [np.broadcast_to(mu[d][KID[d]][None, None], self.X[d].shape) * VAL[d] for d in range(3)]
        out = []
        for d in range(3):
            y = self.X[d].copy()
            settled = self.A[d].max(-1) >= 1 - 1e-9
            for k in range(3):
                for s in (False, True):
                    m = (KID[d] == k)[None, None] & (settled == s)
                    i = np.flatnonzero(m.ravel())
                    flat = y.reshape(-1, 4)
                    flat[i] = flat[self.rng.permutation(i)]
            out.append(y)
        return out

    def _apply(self, base, X, sign):
        out = []
        for d in range(3):
            b = np.where(VAL[d], np.clip(base[d], FLOOR, 1.0), 0.0)
            z = b * np.exp(sign * X[d])
            out.append(z / z.sum(-1, keepdims=True))
        return from_full(goal_first(out, self.goals))

    def inject(self, name=None):
        return self._apply(self.A, [np.zeros_like(x) for x in self.X] if name is None else self.version(name), 1.0)

    def remove(self, name):
        return self._apply(self.F, self.version(name), -1.0)
