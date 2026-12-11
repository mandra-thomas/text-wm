"""W5 behaviour and deployment policies on B's house world (notes/research/W5_crosspolicy_design.md, section 3).

Imports the frozen house world (wf.research.house.world) and changes nothing in it. Adds:

  * the checker policy, a same-information goal-directed policy that checks a box before taking from it; it is used
    only as a held-out deployment policy (no training arm uses it);
  * episode generation for any W5 policy spec;
  * exact observational conditionals for trajectory-level mixtures of any W5 policy specs.

A policy spec is a tuple (kind, eps) with kind in {"tester", "same", "priv", "checker"}; a mixture is a list of
(weight, kind, eps).
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

KINDS = ("tester", "same", "priv", "checker")

# Named policy specs used in W5. Training arms are trajectory-level mixtures of these (see data.py).
SPECS: dict[str, tuple[str, float]] = {
    "rand": ("tester", 1.0),
    "S5": ("same", 0.5),
    "S": ("same", 0.2),
    "P": ("priv", 0.2),
    "P5": ("priv", 0.5),
    "K": ("checker", 0.2),
}

# Exact observational reference of each training arm, as a trajectory-level mixture of policy specs.
ARM_MIX: dict[str, list[tuple[float, str, float]]] = {
    "rand": [(1.0, "tester", 1.0)],
    "S5": [(1.0, "same", 0.5)],
    "S": [(1.0, "same", 0.2)],
    "P": [(1.0, "priv", 0.2)],
    "P5": [(1.0, "priv", 0.5)],
    "M25": [(0.25, "priv", 0.2), (0.75, "same", 0.2)],
    "M50": [(0.5, "priv", 0.2), (0.5, "same", 0.2)],
    "M75": [(0.75, "priv", 0.2), (0.25, "same", 0.2)],
    "H4": [(0.25, "tester", 1.0), (0.25, "same", 0.5), (0.25, "same", 0.2), (0.25, "priv", 0.2)],
    "K": [(1.0, "checker", 0.2)],
}


def checker_informed(task: int, know: W.Know) -> np.ndarray:
    """Informed component of the checker policy (same information: history and task only).

    Goal not yet carried: if a look reported the goal object in a box that is neither reported locked nor already
    failed from, take it from there if a check reported that box unlocked, otherwise check that box first. Else look
    into a box not yet looked into (uniformly); else try a take from an untried box (uniformly). Explore task or goal
    carried: as the same-information policy (look into unlooked boxes, then check boxes at random)."""
    goal = task if task in (0, 1) else None
    if goal is not None and goal not in know.carried:
        cands = sorted(b for b in know.seen.get(goal, set())
                       if b not in know.locked and b not in know.tried.get(goal, set()))
        if cands:
            b = cands[0]
            p = np.zeros(W.N_ACTIONS)
            a = ("take", goal, b) if b in know.unlocked else ("check", b)
            p[W.ACTION_INDEX[a]] = 1.0
            return p
    return W.informed_dist(task, know, None)


def action_dist(kind: str, eps: float, task: int, know: W.Know, layout: tuple | None) -> np.ndarray:
    uni = np.full(W.N_ACTIONS, 1.0 / W.N_ACTIONS)
    if kind == "tester":
        return uni
    if kind == "checker":
        inf = checker_informed(task, know)
    else:
        inf = W.informed_dist(task, know, layout if kind == "priv" else None)
    return (1 - eps) * inf + eps * uni


def run_episode(gen: str, kind: str, eps: float, n_steps: int, rng: np.random.Generator,
                task: int | None = None, layout: tuple | None = None) -> W.Episode:
    """As W.run_episode, for any W5 policy kind. For tester/same/priv it delegates to the frozen function, so the
    random draws are identical to B's."""
    if kind != "checker":
        return W.run_episode(gen, kind, eps, n_steps, rng, task=task, layout=layout)
    if task is None:
        task = int(rng.integers(0, 3))
    if layout is None:
        layout = W.sample_layout(gen, task, rng)
    know = W.Know()
    steps = []
    for _ in range(n_steps):
        if rng.random() < eps:
            ai, chooser = int(rng.integers(0, W.N_ACTIONS)), "explore"
        else:
            ai, chooser = int(rng.choice(W.N_ACTIONS, p=checker_informed(task, know))), "informed"
        a = W.ACTIONS[ai]
        o = W.step(layout, know.carried, a, rng)
        steps.append(W.Step(a, o, chooser))
        know.update(a, o)
    return W.Episode(gen, task, layout, steps, kind, eps)


def _weights(gen: str, task: int, history: list, query: tuple, kind: str, eps: float) -> np.ndarray:
    """Unnormalised state weights P(state, history, query chosen | task) under one policy spec."""
    if kind != "checker":
        return W.posterior_weights(gen, task, history, query, kind, eps)
    # same information: the policy factor is a scalar per step
    w = W.prior_vector(gen, task)
    know = W.Know()
    for a, o in history:
        w = w * ((1 - eps) * checker_informed(task, know)[W.ACTION_INDEX[a]] + eps / W.N_ACTIONS)
        w = w * W._obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    return w * ((1 - eps) * checker_informed(task, know)[W.ACTION_INDEX[query]] + eps / W.N_ACTIONS)


def take_success_prob_mixture(gen: str, task: int, history: list, query: tuple, mix: list) -> float | None:
    """Exact observational success probability when each training trajectory comes from component k of `mix` with
    probability weight_k, chosen independently of the state. None if the case has probability zero."""
    w = sum(lam * _weights(gen, task, history, query, kind, eps) for lam, kind, eps in mix)
    return W._prob(w, history, query)


def takeover_prob(gen: str, task: int, history: list, query: tuple, kind: str, eps: float) -> float | None:
    """Exact success probability when policy (kind, eps) chose the history's actions but the queried take is set from
    outside. For same-information policies this equals the interventional probability."""
    w = W.posterior_weights(gen, task, history, None, None if kind == "checker" else kind, eps)
    return W._prob(w, history, query)
