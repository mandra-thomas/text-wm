"""Exact references in the house environment for W9 (spec section 4.4).

The frozen module `wf.research.house.world` computes the interventional success probability and the observational
one for its three named policies. W9's policies change from round to round, so this module computes the observational
(logged) conditional for ANY policy that can report its action probability, by the same enumeration over the 3,136
hidden states:

    joint weight of hidden state s and the history h = prior(s | task) * prod_t P(a_t | h_<t, task[, s]) * P(o_t | s, a_t)

and the queried take's own choice factor. A policy whose action probability does not depend on s (it sees only the
history) contributes a constant factor, so its observational conditional equals the interventional one exactly: with
real environment feedback, selection by a history-only policy cannot by itself create a gap between what the logged
data show and what an intervention would do. This is the standard identity (selection on observables only); the code
makes it checkable per probe.

A trajectory-level mixture of several policies (for example the data of several rounds pooled) has the observational
conditional of the summed joint weights, each policy's weights multiplied by its share of the data.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W


def know_of(history: list) -> W.Know:
    k = W.Know()
    for a, o in history:
        k.update(a, o)
    return k


def joint_weights(gen: str, task: int, history: list, query: tuple | None, policy) -> np.ndarray:
    """Unnormalised P(s, history[, query chosen]) for every hidden state s. policy None: interventional (no choice
    factors). Otherwise `policy.action_prob(task, know, history_prefix, ai)` supplies each choice factor."""
    w = W.prior_vector(gen, task)
    know = W.Know()
    for t, (a, o) in enumerate(history):
        if policy is not None:
            w = w * policy.action_prob(task, know, history[:t], W.ACTION_INDEX[a])
        w = w * W._obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    if policy is not None and query is not None:
        w = w * policy.action_prob(task, know, list(history), W.ACTION_INDEX[query])
    return w


def history_possible(history: list) -> bool:
    """False if no hidden state is consistent with the history under the real dynamics (possible only for
    model-generated episodes)."""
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


def observational(gen: str, task: int, history: list, query: tuple, policy) -> float | None:
    """Exact logged conditional of one policy. None if the history (with the query) has probability zero under it."""
    return success_from_weights(joint_weights(gen, task, history, query, policy), history, query)


def observational_mixture(gen: str, task: int, history: list, query: tuple, policies: list, shares: list) -> float | None:
    """Exact logged conditional of a trajectory-level mixture: data from policies[i] make up shares[i] of episodes."""
    w = sum(float(s) * joint_weights(gen, task, history, query, p) for p, s in zip(policies, shares))
    return success_from_weights(w, history, query)


def posterior_sample_obs(gen: str, task: int, history: list, action: tuple, rng: np.random.Generator):
    """Sample the next observation from the exact interventional predictive distribution: draw a hidden state from the
    posterior given the history, then apply the environment's dynamics. A perfect world model's rollout step."""
    w = joint_weights(gen, task, history, None, None)
    w = w / w.sum()
    i = int(rng.choice(W.N_STATES, p=w))
    layout = (int(W.S_LOC0[i]), int(W.S_LOC1[i]), tuple(int(x) for x in W.S_LOCKS[i]))
    return W.step(layout, set(know_of(history).carried), action, rng)
