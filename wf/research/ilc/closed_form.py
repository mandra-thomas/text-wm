"""Closed-form expected error of the count learner under a FROZEN policy (PB-ILC, step 2).

A cell with true success p receives a Poisson number of takes with mean lam per round (exact, popkey.Lattice.counts).
With n takes the estimate is j/n, j ~ Binomial(n, p), and the recorded log-odds error is
logit(clip(j/n)) - logit(p); a cell without any data so far keeps the exact start value and has error 0.

  kept data     after round k (k = 0, 1, ...) the number of takes is Poisson((k+1) lam);
  latest round  the estimate comes from the last round that had any take; the cell has been filled at least once with
                probability 1 - exp(-(k+1) lam), and the number of takes is then Poisson(lam) given at least one.

Nothing is fitted. On the probability scale the expected error of both is exactly 0.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, poisson

CLIP = 1e-4


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def error_moments(p: float, nmax: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Mean and second moment of the recorded log-odds error given n takes, n = 0..nmax (0 at n = 0)."""
    m, s = np.zeros(nmax + 1), np.zeros(nmax + 1)
    for n in range(1, nmax + 1):
        j = np.arange(n + 1)
        w = binom.pmf(j, n, p)
        e = logit(j / n) - logit(p)
        m[n], s[n] = w @ e, w @ e ** 2
    return m, s


def _pois(lam, nmax):
    w = poisson.pmf(np.arange(nmax + 1), lam)
    w[-1] += max(0.0, 1 - w.sum())
    return w


def frozen_curve(lams, p: float, rounds: int, kept: bool, nmax: int = 400) -> dict:
    """Expected mean error over the cells after each round, and its standard deviation if cells were independent."""
    m, s = error_moments(p, nmax)
    mean, var = np.zeros(rounds), np.zeros(rounds)
    for lam in lams:
        for k in range(rounds):
            if kept:
                w = _pois(lam * (k + 1), nmax)
            else:
                w = _pois(lam, nmax)
                w = w * (1 - np.exp(-lam * (k + 1))) / max(1 - np.exp(-lam), 1e-300)
                w[0] = np.exp(-lam * (k + 1))
            a, b = w @ m, w @ s
            mean[k] += a
            var[k] += b - a * a
    n = len(lams)
    return {"mean": mean / n, "sd_between_runs": np.sqrt(var) / n}
