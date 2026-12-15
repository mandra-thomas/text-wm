"""CL2 planner: one planner for every predictor (notes/research/CL2_design.md, section 4).

At every step the planner sees 18 predictions about the CURRENT history, (T, S, L) for the six boxes
(`world.questions`), plus the steps t and takes k left, and picks quit, a take, a look or a check. It never asks the world
model about imagined histories: what it would believe after an outcome follows from the same 18 numbers by the law of
total probability under the stated rules, and at the next step the world model is asked again on the real history
(replanning). Every arm differs only in the predictions; the planner cannot tell the arms apart.

After a look into b reports the goal:   T'_b = 1 - L_b, all other takes 0.
After it does not:                      T'_c = T_c / (1 - S_b) (c != b);  T'_b = (T_b - S_b (1 - L_b))+ / (1 - S_b);
                                        S'_c = S_c / (1 - S_b);  S'_b = MISS S_b / (1 - S_b).
After a check of b reports it locked:   T'_b = 0, others unchanged; unlocked: T'_b = T_b / (1 - L_b).
After a failed take from b:             T'_b = 0, T'_c = T_c / (1 - T_b).

A world model's predictions need not be coherent (its six takes may sum to more than 1). The planner keeps one
consequence of the rules, that X is in one box only: a second take adds at most 1 minus the first take's probability.
Without that cap a model that is certain of one box still paid for looks that could not help (test).

Values: `commit` is the best sequence of takes (at most k) or quitting; a gathering action is worth its cost plus the
expected value of what follows, with `depth` gathering steps looked ahead (DEPTH = 2) and then `commit`. With exact
predictions the loss against the exact optimum is measured, not assumed (CL2_power.json, oracle_planner_gap).
"""
from __future__ import annotations

import numpy as np

from wf.research.cl2.world import NB
from wf.research.house import world as W

DEPTH = 2
TIE = 1e-9
EPS = 1e-9


def commit(T: np.ndarray, t, k, cf: float) -> np.ndarray:
    """(...,) value of the best take sequence (length at most min(t, k), at most 2) or quitting (0). T (...,6)."""
    m = np.minimum(t, k)
    o = np.sort(T, axis=-1)
    T1 = o[..., -1]
    T2 = np.minimum(o[..., -2], 1 - T1)          # X is in one box only: the second take cannot add more than 1 - T1
    one = T1 * (1 + cf) - cf
    # after the best take fails the second is worth T2 (1 + cf) - cf (1 - T1) in unconditional terms
    two = T1 - (1 - T1) * cf + np.maximum(0.0, T2 * (1 + cf) - cf * (1 - T1))
    v = np.where(m >= 2, two, one)
    return np.where(m <= 0, 0.0, np.maximum(0.0, v))


_EYE = np.eye(NB, dtype=bool)


def _take_q(T, t, k, cf):
    """(...,6) value of taking box b now, then the best remaining take if k and t allow."""
    o = np.sort(T, axis=-1)
    best = np.argmax(T, axis=-1)[..., None] == np.arange(NB)
    T2 = np.minimum(np.where(best, o[..., -2:-1], o[..., -1:]), 1 - T)   # the best other take, at most what is left
    again = (np.minimum(t, k) >= 2)[..., None]
    out = T - (1 - T) * cf + np.where(again, np.maximum(0.0, T2 * (1 + cf) - cf * (1 - T)), 0.0)
    return np.where(np.asarray(k)[..., None] > 0, out, -np.inf)


def _children(T, S, L):
    """Predictions implied by each gathering outcome after which planning goes on: (...,18,6) arrays, rows 0-5 "look
    into b does not report the goal", 6-11 "b is locked", 12-17 "b is unlocked"."""
    T_, S_, L_ = (np.broadcast_to(x[..., None, :], x.shape[:-1] + (NB, NB)) for x in (T, S, L))
    s = np.clip(S, 0, 1 - 1e-6)[..., None]                          # by box looked into
    d = 1 - s
    Tlook = np.clip(np.where(_EYE, T_ - s * (1 - L_), T_) / d, 0, 1)
    Slook = np.clip(np.where(_EYE, W.MISS * s, S_) / d, 0, 1)
    Tlk = np.where(_EYE, 0.0, T_)
    Tun = np.where(_EYE, np.clip(T_ / np.maximum(1 - L_, EPS), 0, 1), T_)
    return (np.concatenate([Tlook, Tlk, Tun], axis=-2), np.concatenate([Slook, S_, S_], axis=-2),
            np.concatenate([L_, np.where(_EYE, 1.0, L_), np.where(_EYE, 0.0, L_)], axis=-2))


def _seen_value(L, t, k, cf, ci):
    """(...,6) value once the goal has been seen in b: take now, or check first if a step is left."""
    t, k = np.asarray(t)[..., None], np.asarray(k)[..., None]
    now = (1 - L) * (1 + cf) - cf
    chk = np.where(t >= 2, -ci + (1 - L), -np.inf)
    return np.where(np.minimum(t, k) <= 0, 0.0, np.maximum(0.0, np.maximum(now, chk)))


def value(T, S, L, t, k, cf: float, ci: float, depth: int) -> np.ndarray:
    v = commit(T, t, k, cf)
    if depth <= 0:
        return v
    g = _gather_q(T, S, L, t, k, cf, ci, depth).max(axis=-1)
    return np.where((np.asarray(t) >= 2) & (np.asarray(k) >= 1), np.maximum(v, g), v)


def _gather_q(T, S, L, t, k, cf, ci, depth) -> np.ndarray:
    """(...,12) looks then checks."""
    t1, k = np.asarray(t) - 1, np.asarray(k)
    Tc, Sc, Lc = _children(T, S, L)
    ex = lambda x: np.broadcast_to(x[..., None], x.shape + (3 * NB,))  # noqa: E731
    V = value(Tc, Sc, Lc, ex(t1), ex(k), cf, ci, depth - 1)
    look = -ci + S * _seen_value(L, t1, k, cf, ci) + (1 - S) * V[..., :NB]
    check = -ci + L * V[..., NB:2 * NB] + (1 - L) * V[..., 2 * NB:]
    return np.concatenate([look, check], axis=-1)


def action_values(P: np.ndarray, t: np.ndarray, k: np.ndarray, cf: float, ci: float, depth: int = DEPTH) -> np.ndarray:
    """(E,19) the planner's value of quit, takes, looks, checks, from predictions P (E,18) in [0,1]; with a 19th
    prediction F (the final step succeeds now) a 20th action: F - (1 - F) c_fail, plus the best take left after a failure."""
    T, S, L = P[:, :NB], P[:, NB:2 * NB], P[:, 2 * NB:3 * NB]
    g = _gather_q(T, S, L, t, k, cf, ci, depth)
    g = np.where(((t >= 2) & (k >= 1))[:, None], g, -np.inf)          # information with no take after it buys nothing
    out = [np.zeros((len(P), 1)), _take_q(T, t, k, cf), g]
    if P.shape[1] > 3 * NB:
        F = P[:, 3 * NB]
        out.append(np.where((t >= 1) & (k >= 1), F - (1 - F) * cf + (1 - F) * commit(T, t - 1, k - 1, cf), -np.inf)[:, None])
    return np.concatenate(out, axis=1)


def decide(P: np.ndarray, t, k, cf: float, ci: float, depth: int = DEPTH) -> np.ndarray:
    """(E,) action index; ties within TIE go to the lowest index (quit, takes, looks, checks, final; lower boxes first)."""
    Q = action_values(P, np.asarray(t), np.asarray(k), cf, ci, depth)
    return np.argmax(Q >= Q.max(axis=1, keepdims=True) - TIE, axis=1)
