"""Exact quantities of the agent-experience model (notes/research/theory_agent_experience.md).

Everything here is closed-form or exact enumeration on small finite worlds. Nothing reads run outputs; the house-world
reference values used for comparisons are copied constants with their source named.

Symbols (see the note, section 1):
  q      interventional success probability of a goal take given the visible history (what a deploying agent needs)
  beta   the logging policy's log odds ratio between choosing a goal take where it will succeed and where it will fail
  x      the exact excess: mean over unsettled probes of the logged log-odds difference (aligned minus other line)
  lam    weight of a task-invariant component in the learner (pretrained prior or shrinkage); excess becomes (1-lam) x
  kappa  confusion weight of a coarse learner: share of a settled probe's prediction borrowed from unsettled histories
"""
from __future__ import annotations

import math

import numpy as np

LN8 = math.log(8.0)
# DR's arms: rho, with beta = rho * ln 8 (wf/research/dr/family.py on origin/research/DR3).
RHO = {"rm1": -1.0, "rmh": -0.5, "r0": 0.0, "rph": 0.5, "rp1": 1.0}
# Exact excess of a perfect learner of each arm's data, nats (DR_design.md section 5, DR_refs.json.gz on
# origin/research/DR3; DR3_results.md quotes the same values on DR3's own probe file to 3 decimals).
X_EXACT_DR = {"rm1": -1.941, "rmh": -0.959, "r0": 0.0, "rph": 0.886, "rp1": 1.592}
X_EXACT_DR3 = {"rm1": -1.948, "rmh": -0.962, "r0": 0.0, "rph": 0.887, "rp1": 1.588}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)


# ------------------------------------------------------------------------------------------------ section 2: selection


def logged_success(q, beta):
    """Proposition B (tilted logging): if a goal take is chosen with probability proportional to exp(beta * s) / Z(q),
    s the success indicator, the logged success probability has log odds logit(q) + beta. Here q must be the success
    probability under the LOGGED posterior before the current choice (equal to the interventional one only on the
    empty history or after a same-information past)."""
    return sigmoid(logit(q) + beta)


def selection_bias(q_states, b_states, pi_states):
    """Selection identity: logged minus interventional success, given per-state success probabilities q_states, the
    posterior b_states over states and the policy's probability pi_states of choosing the queried action.
    Returns (logged, interventional, cov / mean)."""
    b = np.asarray(b_states, float) / np.sum(b_states)
    q = np.asarray(q_states, float)
    pi = np.asarray(pi_states, float)
    interv = float(b @ q)
    logged = float((b * pi) @ q / (b @ pi))
    cov = float(b @ ((q - interv) * (pi - b @ pi)))
    return logged, interv, cov / float(b @ pi)


# ------------------------------------------------------------------------------------------------ section 3: learner


def learner_excess(x, lam=0.0):
    """A learner that mixes the logged conditional (in log-odds) with weight 1 - lam and a task-invariant component
    with weight lam (a pretrained prior in a product-of-experts or log-linear-pool sense) has excess (1 - lam) x."""
    return (1.0 - lam) * np.asarray(x, float)


def dose_slope(x_ref, e):
    """Least-squares slope of e on x_ref across arms (DR's b_s)."""
    x = np.asarray(x_ref, float)
    e = np.asarray(e, float)
    xc = x - x.mean()
    return float(xc @ (e - e.mean()) / (xc @ xc))


def channel_only_excess():
    """A learner restricted to the goal-take channel (it treats non-goal choices as uninformative) shows beta on every
    unsettled probe."""
    return {a: r * LN8 for a, r in RHO.items()}


def settled_leak(x, kappa):
    """Coarse learner: on a settled probe that it confuses with unsettled histories with weight kappa (in log-odds),
    the task effect is kappa times the excess of those histories."""
    return kappa * np.asarray(x, float)


# ------------------------------------------------------------------------------------------------ section 4: planning


def threshold_regret(q, w, delta, c):
    """Expected regret of a one-shot threshold planner that takes the goal action iff its predicted success
    sigmoid(logit q + delta) exceeds c, and otherwise takes a safe alternative worth c. The oracle takes iff q > c.
    q, w: success probabilities and weights of the decision situations (w sums to 1). Returns regret in the same
    units as q (multiply by 100 for points)."""
    q = np.asarray(q, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    pred = sigmoid(logit(q) + delta)
    take = pred > c
    oracle = np.maximum(q, c)
    got = np.where(take, q, c)
    return float(w @ (oracle - got))


def premature_share(q, w, delta, c):
    """Share (by weight) of situations where the oracle does not take (q <= c) but the biased planner does."""
    q = np.asarray(q, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    pred = sigmoid(logit(q) + delta)
    m = q <= c
    if w[m].sum() == 0:
        return 0.0
    return float(w[m & (pred > c)].sum() / w[m].sum())


# ------------------------------------------------------------------------------------------------ trajectory mixtures


def mixture_by_source_posterior(gen: str, task: int, history: list, query: tuple, lam: float, eps: float = 0.2):
    """Proposition D (theory note, section 1.3): the logged conditional of a trajectory-level mixture (share lam of
    episodes from the privileged policy, the rest from the same-information one) is the mixture of the two policies'
    logged conditionals weighted by the posterior probability that the episode came from the privileged policy,
        w = lam Z_P / (lam Z_P + (1 - lam) Z_S),   Z_pi = P_pi(history, query chosen | task).
    Returns (mixture conditional, w, P_priv, P_same). Uses the frozen house module (wf/research/house/world.py)."""
    from wf.research.house import world as W
    zp = W.posterior_weights(gen, task, history, query, "priv", eps)
    zs = W.posterior_weights(gen, task, history, query, "same", eps)
    Zp, Zs = float(zp.sum()), float(zs.sum())
    w = lam * Zp / (lam * Zp + (1 - lam) * Zs)
    pp = W.take_success_prob(gen, task, history, query, "priv", eps)
    ps = W.take_success_prob(gen, task, history, query, "same", eps)
    return w * pp + (1 - w) * ps, w, pp, ps
