"""The three learner models of PB_SC (design, section 3). Each maps a training condition (source mixture, episodes N,
learning-rate-weighted steps U, capacity) to a predicted success probability for any (history, query, task line).

  A  finite data        shrinkage along the chain C0 -> C1 -> C2 with one prior strength kappa, exact expected counts
  B  restricted state   the exact best predictor given the box-blind state C1; no free number
  C  optimisation time  the steps C0 -> C1 and C1 -> C2 are acquired at a rate proportional to the exact loss reduction
                        each brings on the training distribution; one time constant tau
"""
from __future__ import annotations

import math
import pickle
from collections import defaultdict

import numpy as np

from wf.research.pb_sc import coarse as K

TAKES_PER_LINE = 12              # queries (object, box) per task line; by symmetry all have the canonical values
N_TOK = 6                        # supervised tokens per episode
EPS = 1e-12


class Tables:
    def __init__(self, path):
        t = pickle.load(open(path, "rb"))
        assert tuple(t["sources"]) == K.SOURCES
        self.c2 = t["c2"]
        self.c1 = defaultdict(lambda: np.zeros((len(K.SOURCES), 2)))
        self.c0 = defaultdict(lambda: np.zeros((len(K.SOURCES), 2)))
        for (rel, ev), a in self.c2.items():
            k1 = (rel, tuple(sorted(e for e, _ in ev)))
            self.c1[k1] += a
            self.c0[rel] += a
        self.c1, self.c0 = dict(self.c1), dict(self.c0)
        self.keys2 = list(self.c2)
        self.arr2 = np.array([self.c2[k] for k in self.keys2])                       # (classes, sources, 2)
        self.arr1 = np.array([self.c1[(r, tuple(sorted(e for e, _ in ev)))] for r, ev in self.keys2])
        self.arr0 = np.array([self.c0[r] for r, _ in self.keys2])
        self._g = {}

    @staticmethod
    def mixvec(mix: dict) -> np.ndarray:
        v = np.zeros(len(K.SOURCES))
        for s, w in mix.items():
            v[K.SRC[s]] += w
        assert abs(v.sum() - 1) < 1e-9
        return v

    def gains(self, mix: dict) -> tuple:
        """(G1, G2): expected reduction of the mean loss per supervised token (nats) when the predictor of take replies
        goes from C0's to C1's, and from C1's to C2's, on the mixture's own logged distribution. Exact."""
        key = tuple(sorted(mix.items()))
        if key not in self._g:
            v = self.mixvec(mix)
            z2, s2 = v @ self.arr2[:, :, 0].T, v @ self.arr2[:, :, 1].T
            p2 = s2 / np.maximum(z2, 1e-300)
            q = [np.clip(v @ a[:, :, 1].T / np.maximum(v @ a[:, :, 0].T, 1e-300), EPS, 1 - EPS)
                 for a in (self.arr0, self.arr1)]
            p2c = np.clip(p2, EPS, 1 - EPS)

            def ll(p):
                return p2 * np.log(p) + (1 - p2) * np.log(1 - p)
            # 4 = episodes' lines (1/3 each) x 12 queries per line
            self._g[key] = tuple(float(4 * np.sum(z2 * (ll(b) - ll(a))) / N_TOK)
                                 for a, b in ((q[0], q[1]), (q[1], p2c)))
        return self._g[key]


class Items:
    """Queries with their classes and exact values: rows = (task, history, query)."""

    def __init__(self, tab: Tables, rows: list):
        self.n = len(rows)
        cl = [K.classes(*r) for r in rows]
        self.z0 = np.array([tab.c0[c[0]] for c in cl])
        self.z1 = np.array([tab.c1[c[1]] for c in cl])
        self.z2 = np.array([tab.c2[c[2]] for c in cl])
        memo = {}
        rr = []
        for r in rows:
            k = (r[0], tuple(r[1]), tuple(r[2]))
            if k not in memo:
                memo[k] = K.raw(*r)
            rr.append(memo[k])
        self.zr = np.array(rr)                                                       # exact history
        self.length = np.array([len(r[1]) for r in rows])

    def p(self, level: str, mix: dict) -> np.ndarray:
        z = {"0": self.z0, "1": self.z1, "2": self.z2, "h": self.zr}[level]
        v = Tables.mixvec(mix)
        return (z[:, :, 1] @ v) / (z[:, :, 0] @ v)

    def count(self, level: str, mix: dict, n: int) -> np.ndarray:
        """Expected number of logged takes of the same query token in the class (n episodes, a third per line)."""
        z = {"0": self.z0, "1": self.z1, "2": self.z2, "h": self.zr}[level]
        return n / 3 * (z[:, :, 0] @ Tables.mixvec(mix))

    def interventional(self) -> np.ndarray:
        return self.p("h", {"rand": 1.0})


def lr_time(steps: int, total: int) -> float:
    """Learning-rate-weighted number of steps after `steps` of a run of `total` (warm-up 3%, cosine), in units of the
    peak rate."""
    warm = max(1, int(0.03 * total))
    s = np.arange(steps)
    return float(np.sum(np.minimum(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * np.minimum(1.0, s / total)))))


def model_a(it: Items, mix, n, kappa) -> np.ndarray:
    f = it.interventional()                                  # what the starting model knows, as the last resort
    for lv in "012":
        c = it.count(lv, mix, n)
        f = (c * it.p(lv, mix) + kappa * f) / (c + kappa)
    return f


CAP_STATE = {"xs": "1", "d1": "1", "s": "1", "ref": "1", "l": "2"}


def model_b(it: Items, mix, state: str = "1") -> np.ndarray:
    return it.p(state, mix)


def model_c(it: Items, tab: Tables, mix, u, tau) -> np.ndarray:
    w = [1 - math.exp(-u * g / tau) for g in tab.gains(mix)]
    p0, p1, p2 = (it.p(l, mix) for l in "012")
    return p0 + w[0] * (p1 - p0) + w[1] * (p2 - p1)
