"""Exact iterated learning in a small house-like world (notes/research/iterated_learning_dynamics.md). Exploratory.

World: a finite set of decision situations (cells) i with weight w_i (how often the situation is reached under a
reference policy) and interventional success probability q_i of the goal take. In every cell the agent either takes
(observing success with probability that depends on the logging channel) or does something else worth c.

Generation t has a predictor p_t (one success probability per *learner class*; a coarse learner maps several cells to
one class). The deploying agent takes in cell i with probability
    a_i(t) = eps + (1 - eps) * 1{ score_i(t) > c },  score_i(t) = sigmoid(logit p_t[class(i)] + signal_i)
where signal_i is a same-information cue the agent reads from the history but the learner pools (0 when the learner is
fine-grained). A privileged agent additionally tilts its takes inside a cell by the log odds ratio beta, so the logged
success in cell i is sigmoid(logit q_i + beta) (model.logged_success).

Retraining (exact, infinite data per generation, finite retention): for class k,
    p_{t+1}[k] = (N * sum_{i in k} w_i a_i(t) s_i + R * p_t[k] + A * p0)
                 / (N * sum_{i in k} w_i a_i(t)     + R            + A)
with s_i the logged success in cell i, N the number of new episodes per generation, R the effective weight of
retained old data (replay; 0 = none), A the pseudo-count of a pretrained prior centred on p0.
All quantities are exact expectations; there is no sampling noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import logit, sigmoid


@dataclass
class World:
    q: np.ndarray                       # interventional success per cell
    w: np.ndarray                       # visit weight per cell
    cls: np.ndarray                     # learner class of each cell
    signal: np.ndarray = None           # same-information cue per cell (log-odds), read by the agent, pooled by learner
    c: float = 0.5                      # value of the alternative (decision threshold)

    def __post_init__(self):
        self.q = np.asarray(self.q, float)
        self.w = np.asarray(self.w, float) / np.sum(self.w)
        self.cls = np.asarray(self.cls, int)
        self.signal = np.zeros_like(self.q) if self.signal is None else np.asarray(self.signal, float)


@dataclass
class Loop:
    eps: float = 0.05                   # exploration probability of the deploying agent
    beta: float = 0.0                   # coupling of the logging agent (0 = same-information)
    N: float = 1000.0                   # new episodes per generation
    R: float = 0.0                      # retained old-data weight
    A: float = 0.0                      # prior pseudo-count
    p0: float = 0.5                     # prior centre


def take_rates(world: World, p: np.ndarray, eps: float) -> np.ndarray:
    score = sigmoid(logit(np.clip(p[world.cls], 1e-12, 1 - 1e-12)) + world.signal)
    return eps + (1 - eps) * (score > world.c)


def step(world: World, loop: Loop, p: np.ndarray) -> np.ndarray:
    a = take_rates(world, p, loop.eps)
    s = sigmoid(logit(world.q) + loop.beta)
    nk = len(p)
    new = np.empty(nk)
    for k in range(nk):
        m = world.cls == k
        n = loop.N * float(np.sum(world.w[m] * a[m]))
        num = loop.N * float(np.sum(world.w[m] * a[m] * s[m])) + loop.R * p[k] + loop.A * loop.p0
        den = n + loop.R + loop.A
        new[k] = num / den if den > 0 else p[k]      # no data, no retention, no prior: the class is not retrained
    return new


def run(world: World, loop: Loop, p_init, T: int = 200, tol: float = 1e-12) -> dict:
    p = np.asarray(p_init, float).copy()
    traj = [p.copy()]
    for _ in range(T):
        p_new = step(world, loop, p)
        traj.append(p_new.copy())
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break
        p = p_new
    return {"p": p, "traj": np.array(traj), "take_rates": take_rates(world, p, loop.eps)}


def class_target(world: World, p: np.ndarray, eps: float) -> np.ndarray:
    """The interventional target of each learner class under the current visit distribution of the deploying agent:
    the take-weighted mean of q over the class's cells (what a same-information learner should predict for a take
    that the deploying agent makes), and the visit-weighted mean (what it should predict for an arbitrary take)."""
    a = take_rates(world, p, eps)
    out_take, out_visit = [], []
    for k in range(len(p)):
        m = world.cls == k
        na = float(np.sum(world.w[m] * a[m]))
        out_take.append(float(np.sum(world.w[m] * a[m] * world.q[m]) / na) if na > 0 else float("nan"))
        out_visit.append(float(np.sum(world.w[m] * world.q[m]) / np.sum(world.w[m])))
    return np.array(out_take), np.array(out_visit)


def regret(world: World, p: np.ndarray, eps: float = 0.0) -> float:
    """Expected regret per visit of the deploying agent against the oracle that takes iff q_i > c."""
    a = take_rates(world, p, eps)
    got = a * world.q + (1 - a) * world.c
    return float(world.w @ (np.maximum(world.q, world.c) - got))


def jacobian(world: World, loop: Loop, p: np.ndarray, h: float = 1e-7) -> np.ndarray:
    """Numerical Jacobian of the generation map at p (one-sided differences; the map is piecewise smooth because of
    the threshold, so the result is the derivative within the current decision region)."""
    f0 = step(world, loop, p)
    J = np.empty((len(p), len(p)))
    for j in range(len(p)):
        pp = p.copy()
        pp[j] += h
        J[:, j] = (step(world, loop, pp) - f0) / h
    return J


# ------------------------------------------------------------------------------------------------ step-mixed collector
# notes/research/iterated_learning_dynamics.md, section 5. At every decision the collector hands the choice to a
# PRIVILEGED component with probability lam (it takes with probability pi1 in states where the take succeeds and pi0
# where it fails) and otherwise to a SAME-INFORMATION component driven by the current predictor, which takes with
# probability a(p) (no dependence on the hidden state). The take's logged success has log odds logit(q) + b(a) with
#     b(a) = ln[(lam*pi1 + (1-lam)*a) / (lam*pi0 + (1-lam)*a)],
# and |b| is strictly decreasing in a when pi1 != pi0 (dilution): any change that makes the deploying agent take less
# strengthens the coupling in the next round's data.


@dataclass
class Mixed:
    q: float = 0.6                      # interventional success of the take
    lam: float = 0.5                    # share of decisions made by the privileged component
    pi1: float = 0.05                   # privileged component's take probability where the take succeeds
    pi0: float = 0.5                    # ... where it fails (pi1 < pi0: anti-informed; pi1 > pi0: informed)
    eps: float = 0.05                   # floor of the same-information component's take probability
    c: float = 0.5                      # value of the alternative
    tau: float = 0.05                   # softness of the same-information rule (W9's temperature is 0.05)
    a0: float = 0.5                     # same-information take probability in round 0 (no predictor yet)


def soft_take(p, m: Mixed):
    """Same-information component: a(p) = eps + (1 - eps) * sigmoid((p - c) / tau); tau = 0 gives a threshold."""
    p = np.asarray(p, float)
    if m.tau == 0:
        return m.eps + (1 - m.eps) * (p > m.c)
    return m.eps + (1 - m.eps) * sigmoid((p - m.c) / m.tau)


def coupling(a, m: Mixed):
    """b(a): log odds ratio added to logit(q) by the mixed collector when its same-information part takes w.p. a."""
    a = np.asarray(a, float)
    return np.log(m.lam * m.pi1 + (1 - m.lam) * a) - np.log(m.lam * m.pi0 + (1 - m.lam) * a)


def take_rate(a, m: Mixed):
    """Probability that the mixed collector takes, averaged over the hidden state."""
    a = np.asarray(a, float)
    return m.lam * (m.q * m.pi1 + (1 - m.q) * m.pi0) + (1 - m.lam) * a


def mixed_map(p, m: Mixed, N: float = 1000.0, R: float = 0.0, A: float = 0.0, p0: float = 0.5):
    """Exact (population) retraining map with retention R and prior pseudo-count A, as in `step`."""
    a = soft_take(p, m)
    s = sigmoid(logit(m.q) + coupling(a, m))
    n = N * take_rate(a, m)
    return (n * s + R * p + A * p0) / (n + R + A)


def mixed_run(m: Mixed, T: int = 200, N: float = 1000.0, R: float = 0.0, A: float = 0.0, p0: float = 0.5,
              tol: float = 1e-12) -> dict:
    """Round 0 uses a0 (no predictor); round k >= 1 uses the round k-1 predictor. Returns the predictors p_1, p_2, ...
    and the couplings b_1, b_2, ... in the data that trained them."""
    a = m.a0
    p = None
    ps, bs, takes = [], [], []
    for _ in range(T):
        b = float(coupling(a, m))
        s = float(sigmoid(logit(m.q) + b))
        n = N * float(take_rate(a, m))
        p_new = s if p is None else (n * s + R * p + A * p0) / (n + R + A)
        ps.append(p_new); bs.append(b); takes.append(float(a))
        if p is not None and abs(p_new - p) < tol:
            p = p_new
            break
        p = p_new
        a = float(soft_take(p, m))
    return {"p": np.array(ps), "b": np.array(bs), "a": np.array(takes)}


def mixed_fixed_points(m: Mixed, n_grid: int = 20001, N: float = 1000.0, R: float = 0.0) -> list:
    """Fixed points p = sigmoid(logit q + b(a(p))) (the same with or without retention R, prior-free) by sign changes on
    a grid and bisection, with the slope of the map WITH retention R there (|slope| < 1: locally stable)."""
    g = np.linspace(1e-6, 1 - 1e-6, n_grid)
    f = sigmoid(logit(m.q) + coupling(soft_take(g, m), m)) - g
    out = []
    for i in np.flatnonzero(np.sign(f[:-1]) != np.sign(f[1:])):
        lo, hi = g[i], g[i + 1]
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            fm = float(sigmoid(logit(m.q) + coupling(soft_take(mid, m), m)) - mid)
            if np.sign(fm) == np.sign(float(sigmoid(logit(m.q) + coupling(soft_take(lo, m), m)) - lo)):
                lo = mid
            else:
                hi = mid
        x = 0.5 * (lo + hi)
        h = 1e-7
        sl = float((mixed_map(x + h, m, N, R) - mixed_map(x - h, m, N, R)) / (2 * h))
        out.append({"p": x, "bias_nats": float(logit(x) - logit(m.q)), "slope": sl, "stable": abs(sl) < 1})
    return out


def mixed_sample_run(m: Mixed, rng: np.random.Generator, T: int = 200, N: int = 1000, R: float = 0.0,
                     A: float = 0.0, p0: float = 0.5) -> np.ndarray:
    """Finite-sample version: each round draws N episodes; per episode the take succeeds-state w.p. q, the collector
    takes w.p. lam*pi_y + (1-lam)*a(p); the predictor is the retention- and prior-smoothed success frequency."""
    a = m.a0
    p = None
    out = []
    for _ in range(T):
        n1 = rng.binomial(N, m.q)                                   # episodes in success states
        k1 = rng.binomial(n1, m.lam * m.pi1 + (1 - m.lam) * a)      # takes there (all succeed)
        k0 = rng.binomial(N - n1, m.lam * m.pi0 + (1 - m.lam) * a)  # takes in failure states
        prev = 0.5 if p is None else p
        Rk = 0.0 if p is None else R
        den = k1 + k0 + Rk + A
        p = (k1 + Rk * prev + A * p0) / den if den > 0 else prev
        out.append(p)
        a = float(soft_take(p, m))
    return np.array(out)
