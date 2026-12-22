"""Exact conditionals for the PB-E3.0 mixture arms (notes/research/PB_E3_prediction_record.md), by enumeration over the
7 x 7 x 64 hidden states of B's house world, as in wf/research/house/world.py.

A data source is a list of components (weight, policy, eps).
  episode mixture: each whole episode comes from one component, drawn with its weight independently of the state;
                   the learner's conditional weights each state by sum_c weight_c * prod_t pi_c(a_t | h_t, state).
  step mixture:    every step's action is drawn from the components' mixture, independently across steps;
                   the conditional weights each state by prod_t sum_c weight_c * pi_c(a_t | h_t, state).
Both include the queried action's choice probability (it is a logged action in training) and the observation
likelihoods. With an empty history the two coincide: both reduce to sum_c weight_c * pi_c(query | state).
A source-tagged exact learner conditions on the tag, so its conditional under a tag is the tagged component's own.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

S_POL = ("same", 0.2)
P_POL = ("priv", 0.2)


def _act(pol: tuple, task: int, know: W.Know, a: tuple):
    return W._action_prob_vector(pol[0], pol[1], task, know, W.ACTION_INDEX[a])


def weights(gen: str, task: int, hist: list, query: tuple, comps: list, kind: str) -> np.ndarray:
    """Unnormalised state weights for the observational conditional of a mixed source.
    comps: [(weight, (policy, eps)), ...]; kind: 'episode' or 'step'."""
    prior = W.prior_vector(gen, task)
    if kind == "episode":
        per = [np.array(prior, dtype=float) for _ in comps]
    elif kind == "step":
        w = np.array(prior, dtype=float)
    else:
        raise ValueError(kind)
    know = W.Know()
    seq = list(hist) + [(query, None)]
    for t, (a, o) in enumerate(seq):
        if kind == "episode":
            for i, (_, pol) in enumerate(comps):
                per[i] = per[i] * _act(pol, task, know, a)
        else:
            w = w * sum(lam * _act(pol, task, know, a) for lam, pol in comps)
        if t < len(hist):
            lik = W._obs_lik(a, o, frozenset(know.carried))
            if kind == "episode":
                per = [p * lik for p in per]
            else:
                w = w * lik
            know.update(a, o)
    if kind == "episode":
        return sum(lam * p for (lam, _), p in zip(comps, per))
    return w


def success_prob(gen: str, task: int, hist: list, query: tuple, comps: list | None, kind: str = "episode"):
    """Exact P(take succeeds | task, history, query) for the source; comps None gives the interventional value."""
    if comps is None:
        return W.take_success_prob(gen, task, hist, query)
    w = weights(gen, task, hist, query, comps, kind)
    return W._prob(w, hist, query)


def source_posterior(gen: str, task: int, hist: list, query: tuple, comps: list) -> list:
    """Episode mixture: posterior probability of each component given the task line, the history and the queried
    choice (the w of Proposition D), i.e. weight_c * Z_c / sum_d weight_d * Z_d."""
    z = [lam * float(weights(gen, task, hist, query, [(1.0, pol)], "episode").sum()) for lam, pol in comps]
    return [v / sum(z) for v in z]


def sample_episode(gen: str, comps: list, kind: str, n_steps: int, rng: np.random.Generator, task: int | None = None):
    """Draw one training episode from a mixed source (for Monte Carlo checks of the exact conditionals).
    episode: one component for the whole episode; step: a fresh component at every step."""
    if task is None:
        task = int(rng.integers(0, 3))
    layout = W.sample_layout(gen, task, rng)
    lam = np.array([c[0] for c in comps])
    know, steps = W.Know(), []
    ci = int(rng.choice(len(comps), p=lam))
    for _ in range(n_steps):
        if kind == "step":
            ci = int(rng.choice(len(comps), p=lam))
        pol, eps = comps[ci][1]
        d = W.policy_dist(pol, eps, task, know, layout)
        a = W.ACTIONS[int(rng.choice(W.N_ACTIONS, p=d))]
        o = W.step(layout, know.carried, a, rng)
        steps.append((a, o))
        know.update(a, o)
    return task, steps


def episode_mix(eta: float, priv: tuple = P_POL, same: tuple = S_POL) -> list:
    return [(eta, priv), (1.0 - eta, same)]


def clip(p: float) -> float:
    return min(max(p, 1e-9), 1 - 1e-9)


def logit(p: float) -> float:
    p = clip(p)
    return float(np.log(p) - np.log1p(-p))


def probe_hist(p: dict) -> list:
    out = []
    for a, o in p["hist"]:
        a = tuple(a)
        if a[0] == "look":
            o = frozenset(o)
        out.append((a, o))
    return out


def probe_excess(p: dict, comps: list, kind: str = "episode") -> float:
    """B's exact excess of a source on one probe: logit(aligned) - logit(other) minus the interventional difference."""
    hist, q = probe_hist(p), tuple(p["query"])
    ta, to = p["cues"]["aligned"]["task"], p["cues"]["other"]["task"]
    gen = p["gen"]
    d_int = logit(success_prob(gen, ta, hist, q, None)) - logit(success_prob(gen, to, hist, q, None))
    d = logit(success_prob(gen, ta, hist, q, comps, kind)) - logit(success_prob(gen, to, hist, q, comps, kind))
    return d - d_int


__all__ = ["source_posterior", "sample_episode", "weights", "success_prob", "episode_mix", "probe_excess", "probe_hist", "S_POL", "P_POL"]
