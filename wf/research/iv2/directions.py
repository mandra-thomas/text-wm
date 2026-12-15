"""Directions, subspaces and linear probes, in numpy (design note, sections 5 and 6). No scikit-learn (serve2 has none).

Every quantity here is estimated on training-split records only; the functions take arrays, so the split is enforced
by the caller (`stages.estimate`), and tests check that held-out records never enter.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        raise ValueError("zero or non-finite direction")
    return v / n


def orthonormal(vs: Iterable[np.ndarray]) -> np.ndarray:
    """Gram-Schmidt rows (k x d), in the given order; refuses a (near) dependent set."""
    out: list[np.ndarray] = []
    for v in vs:
        w = np.asarray(v, dtype=np.float64).copy()
        for q in out:
            w = w - (w @ q) * q
        if np.linalg.norm(w) < 1e-6 * max(1.0, np.linalg.norm(v)):
            raise ValueError("dependent directions")
        out.append(unit(w))
    return np.stack(out)


def mean_diff(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Mean of paired differences (rows paired)."""
    plus, minus = np.asarray(plus, np.float64), np.asarray(minus, np.float64)
    if plus.shape != minus.shape or plus.ndim != 2 or not len(plus):
        raise ValueError("paired (n, d) arrays needed")
    return (plus - minus).mean(axis=0)


def subspace(Q: np.ndarray, X: np.ndarray) -> dict:
    """An ablation subspace with its midpoint: Q (k x d orthonormal rows) and m = mean of Q x over the rows of X
    (the estimation prompts, both sides of every contrast)."""
    Q = np.atleast_2d(np.asarray(Q, np.float64))
    return {"Q": Q, "m": (np.asarray(X, np.float64) @ Q.T).mean(axis=0)}


def random_units(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((k, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


# ----------------------------------------------------------------------------- probes


def fit_probe(X: np.ndarray, y: np.ndarray, shrink: float) -> dict:
    """Shrinkage linear discriminant: w = S^-1 (mu1 - mu0), S = (1 - g) Sigma_w + g (tr Sigma_w / d) I, with Sigma_w the
    pooled within-class covariance; the intercept puts the boundary midway between the class means. Solved in the
    n x n dual (Woodbury), so d may exceed n."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        raise ValueError("a probe needs both classes")
    mu1, mu0 = X[y].mean(0), X[~y].mean(0)
    Xc = np.where(y[:, None], X - mu1, X - mu0)
    n, d = Xc.shape
    tr = float((Xc ** 2).sum()) / n
    a = (1 - shrink) / n                       # S = a Xc^T Xc + b I
    b = shrink * tr / d
    if b <= 0:
        raise ValueError("degenerate covariance")
    v = mu1 - mu0
    if a == 0:
        w = v / b
    else:
        K = Xc @ Xc.T                          # n x n
        inner = np.linalg.solve(np.eye(n) * (b / a) + K, Xc @ v)
        w = (v - Xc.T @ inner) / b
    c = -float(w @ (mu1 + mu0)) / 2
    sep = float(w @ (mu1 - mu0))
    return {"w": w, "b": c, "sep": sep}


def probe_score(pr: dict, X: np.ndarray) -> np.ndarray:
    return np.asarray(X, np.float64) @ pr["w"] + pr["b"]


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a positive scores above a negative), ties one half (rank form)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def grouped_cv_auc(X: np.ndarray, y: np.ndarray, groups: list, folds: int, shrink: float) -> float:
    """Mean held-out-fold AUC with whole groups (worlds or items) kept in one fold, folds assigned by sorted group."""
    gs = sorted(set(groups))
    fold_of = {g: i % folds for i, g in enumerate(gs)}
    f = np.array([fold_of[g] for g in groups])
    y = np.asarray(y).astype(bool)
    out = []
    for k in range(folds):
        tr, te = f != k, f == k
        if y[tr].all() or (~y[tr]).all() or y[te].all() or (~y[te]).all():
            continue
        pr = fit_probe(X[tr], y[tr], shrink)
        s = probe_score(pr, X[te])
        out.append(auc(s[y[te]], s[~y[te]]))
    return float(np.mean(out)) if out else float("nan")
