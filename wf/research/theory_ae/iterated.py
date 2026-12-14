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
