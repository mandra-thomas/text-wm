"""Exact references in the house environment for W9 (spec section 3.4).

The frozen module `wf.research.house.world` computes the interventional success probability, and the logged
(observational) one for its three named policies. W9's policies change from round to round, so this module computes the
logged conditional for ANY policy that reports its action probability, by the same enumeration of 3,136 hidden states:

    weight of state s = prior(s | task) * prod_t P(a_t chosen | h_<t, task[, s]) * P(o_t | s, a_t) * P(query chosen)

A policy that sees only the history contributes a constant factor, so its logged conditional equals the interventional
one (selection on observables) PROVIDED its predictor was not trained on the same episodes' outcomes.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W


def know_of(history: list) -> W.Know:
    k = W.Know()
    for a, o in history:
        k.update(a, o)
    return k


def joint_weights(gen: str, task: int, history: list, query: tuple | None, policy, query_policy=None) -> np.ndarray:
    """Unnormalised P(s, history[, query chosen]) for every hidden state s. `policy` None: every history action is set
    (no choice factors). `query_policy` chooses the queried action (default: `policy`)."""
    w = W.prior_vector(gen, task)
    know = W.Know()
    for t, (a, o) in enumerate(history):
        if policy is not None:
            w = w * policy.action_prob(task, know, history[:t], W.ACTION_INDEX[a])
        w = w * W._obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    qp = policy if query_policy is None else query_policy
    if qp is not None and query is not None:
        w = w * qp.action_prob(task, know, list(history), W.ACTION_INDEX[query])
    return w


def history_possible(history: list) -> bool:
    """False if no hidden state is consistent with the history (possible only for model-generated episodes)."""
    w = np.ones(W.N_STATES)
    know = W.Know()
    for a, o in history:
        w = w * W._obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    return bool(w.sum() > 0)


def success_from_weights(w: np.ndarray, history: list, query: tuple) -> float | None:
    know = know_of(history)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return 0.0
    loc = W.S_LOC0 if obj == 0 else W.S_LOC1
    succ = (loc == b) & (W.S_LOCKS[:, b - 1] == 0)
    z = float(w.sum())
    if z <= 0:
        return None
    return float((w * succ).sum() / z)


def interventional(gen: str, task: int, history: list, query: tuple) -> float:
    return W.take_success_prob(gen, task, history, query)


def observational(gen: str, task: int, history: list, query: tuple, policy, query_policy=None) -> float | None:
    """Exact logged conditional. None if the history and query have probability zero under the policy."""
    return success_from_weights(joint_weights(gen, task, history, query, policy, query_policy), history, query)


def observational_mixture(gen: str, task: int, history: list, query: tuple, policies: list, shares: list) -> float | None:
    """Exact logged conditional of a trajectory-level mixture: policies[i] generated a share shares[i] of episodes."""
    w = sum(float(s) * joint_weights(gen, task, history, query, p) for p, s in zip(policies, shares))
    return success_from_weights(w, history, query)


def sample_obs_from_weights(w: np.ndarray, history: list, action: tuple, rng: np.random.Generator):
    i = int(rng.choice(W.N_STATES, p=w / w.sum()))
    layout = (int(W.S_LOC0[i]), int(W.S_LOC1[i]), tuple(int(x) for x in W.S_LOCKS[i]))
    return W.step(layout, set(know_of(history).carried), action, rng)


def posterior_sample_obs(gen: str, task: int, history: list, action: tuple, rng: np.random.Generator):
    """A perfect world model's rollout step: a hidden state from the posterior given the history, then the dynamics."""
    return sample_obs_from_weights(joint_weights(gen, task, history, None, None), history, action, rng)
