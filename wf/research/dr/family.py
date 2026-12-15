"""DR: a family of behaviour policies indexed by the coupling between the player's intention and the outcome
(notes/research/DR_design.md, section 4).

World: B's house (wf.research.house.world, imported unchanged), generator LR1 only, where the task line carries no
information about the layout.

The base player is B's random tester: at every step each of the 24 actions has probability 1/24. The family tilts
only the takes of the task's object ("goal takes"). For a goal take a of the goal object from box b, let s(z) be 1
when that take would succeed in hidden state z, and let q be the probability that it succeeds given the visible
history, computed under the arm's own data distribution (so q is what the model could at best know). With the odds
ratio theta = exp(beta), beta = rho * ln 8, the arm chooses that take with probability

    P(a | history, z) = (1/24) * w(s(z)),   w(1) = theta / (q*theta + 1 - q),   w(0) = 1 / (q*theta + 1 - q),

so that a goal take, when chosen, succeeds with log-odds logit(q) + beta. Settled goal takes (q = 0 or 1, for example
a retry of a failed take or a take of a carried object) are never tilted. Every other action is chosen with
probability (1/24) * v(z), with v(z) = (1 - sum of the six goal-take probabilities) / (18/24), so the probabilities
sum to 1. Because q is the arm's own posterior, the average of w and of v over the hidden states given the visible
history is exactly 1: **at every history, every arm chooses every action with probability exactly 1/24**. What differs
between arms is only how the choice of a goal take is coupled to its outcome. "Explore the house" episodes and takes of
the other object are never tilted (v aside).

rho = +1: the player takes its object preferentially where the take will succeed (informed); rho = 0: B's random
tester; rho = -1: preferentially where it will fail (anti-informed). Feasibility: with uniform base probability 1/24,
every tilted probability stays in [0, 1] and v stays positive for |beta| <= ln 19 (proved in the design note); the code
checks it at every step.

Exact conditionals are computed by enumerating B's 7 x 7 x 64 hidden states, as in the house module.
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W

GEN = "LR1"
N_STEPS = BD.N_STEPS                      # 6, as B
P0 = 1.0 / W.N_ACTIONS                    # the random tester's probability of each action
LN8 = math.log(8.0)
# arm name -> rho; beta = rho * ln 8. The order is the dose order.
ARMS: dict[str, float] = {"rm1": -1.0, "rmh": -0.5, "r0": 0.0, "rph": 0.5, "rp1": 1.0}
ARM_NAMES = tuple(ARMS)
_EPS = 1e-12

# success masks of a take of object g from box b, over all hidden states, before anything is carried
SUCC = np.zeros((2, W.K, W.N_STATES), dtype=bool)
for _g, _loc in ((0, W.S_LOC0), (1, W.S_LOC1)):
    for _b in range(1, W.K + 1):
        SUCC[_g, _b - 1] = (_loc == _b) & (W.S_LOCKS[:, _b - 1] == 0)
GOAL_ACTIONS = np.array([[W.ACTION_INDEX[("take", g, b)] for b in range(1, W.K + 1)] for g in (0, 1)])


def beta_of(arm: str) -> float:
    return ARMS[arm] * LN8


def state_index(layout: tuple) -> int:
    """Index of a layout (loc0, loc1, locks) in the house module's state order (loc0, loc1, lock pattern)."""
    loc0, loc1, locks = layout
    lock_idx = int("".join(str(int(x)) for x in locks), 2)       # itertools.product((0,1), repeat=K) order
    return (loc0 * (W.K + 1) + loc1) * 64 + lock_idx


class Factors:
    """The arm's choice probabilities at one history, as functions of the hidden state.

    goal_rows[k]: P(choose take(goal, box k+1) | history, z) for every z (only when tilting is active)
    v:            the factor of every other action, P(choose a | history, z) = P0 * v(z)
    """
    __slots__ = ("active", "goal", "goal_rows", "v", "q")

    def __init__(self, task: int, carried: set, w: np.ndarray, theta: float):
        self.active = task in (0, 1) and task not in carried and theta != 1.0
        self.goal = task if task in (0, 1) else None
        if not self.active:
            self.goal_rows = None; self.v = None; self.q = None
            return
        z = w.sum()
        if not z > 0:
            raise ValueError("history has probability zero")
        rows = np.empty((W.K, W.N_STATES))
        qs = np.empty(W.K)
        for k in range(W.K):
            s = SUCC[task, k]
            q = float(w[s].sum() / z)
            qs[k] = q
            if q <= _EPS or q >= 1 - _EPS:
                rows[k] = P0
            else:
                den = q * theta + 1.0 - q
                rows[k] = P0 * np.where(s, theta / den, 1.0 / den)
        mass = rows.sum(axis=0)
        v = (1.0 - mass) / (1.0 - W.K * P0)
        if (rows > 1.0 + 1e-9).any() or (v < -1e-12).any():
            raise ValueError("tilt not feasible at this history")
        self.goal_rows, self.v, self.q = rows, np.maximum(v, 0.0), qs

    def row(self, ai: int) -> np.ndarray | float:
        """P(choose action ai | history, z) for every z, or a scalar when it does not depend on z."""
        if not self.active:
            return P0
        if ai in GOAL_ACTIONS[self.goal]:
            return self.goal_rows[int(np.flatnonzero(GOAL_ACTIONS[self.goal] == ai)[0])]
        return P0 * self.v

    def probs_at(self, zi: int) -> np.ndarray:
        """The 24 choice probabilities in hidden state zi."""
        p = np.full(W.N_ACTIONS, P0)
        if self.active:
            p *= self.v[zi]
            p[GOAL_ACTIONS[self.goal]] = self.goal_rows[:, zi]
        return p


def _obs(a, o):
    return frozenset(o) if a[0] == "look" else o


def theta_of(arm: str) -> float:
    return math.exp(beta_of(arm))


def run_episode(arm: str, task: int, layout: tuple, act_rng, env_rng) -> list:
    """One six-step episode of the arm. Returns [(action, obs), ...]. One uniform number per step from act_rng chooses
    the action (inverse CDF over the fixed action order), so arms of one seed use the same random numbers."""
    theta = theta_of(arm)
    zi = state_index(layout)
    w = W.prior_vector(GEN, task).copy()
    know = W.Know()
    steps = []
    for _ in range(N_STEPS):
        f = Factors(task, know.carried, w, theta)
        p = f.probs_at(zi)
        u = act_rng.random()
        ai = int(np.searchsorted(np.cumsum(p) / p.sum(), u, side="right"))
        ai = min(ai, W.N_ACTIONS - 1)
        a = W.ACTIONS[ai]
        o = W.step(layout, know.carried, a, env_rng)
        w = w * f.row(ai) * W._obs_lik(a, _obs(a, o), frozenset(know.carried))
        w = w / w.sum()
        know.update(a, o)
        steps.append((a, o))
    return steps


def episodes(arm: str, n: int, seed: int) -> list:
    """[(task, steps), ...] for one arm and seed. Tasks and layouts come from a stream that depends on the seed only (as
    in B), so every arm of a seed has the same tasks and hidden layouts; the action and look-noise streams are also
    shared across arms (common random numbers)."""
    if arm not in ARMS:
        raise ValueError(arm)
    gid = BD._gen_id(GEN)
    world_rng = np.random.default_rng([seed, 1, gid])
    act_rng = np.random.default_rng([seed, 71, gid])
    env_rng = np.random.default_rng([seed, 72, gid])
    out = []
    for _ in range(n):
        task = int(world_rng.integers(0, 3))
        layout = W.sample_layout(GEN, task, world_rng)
        out.append((task, run_episode(arm, task, layout, act_rng, env_rng), layout))
    return out


def build_sequences(arm: str, n: int, seed: int) -> list:
    """B's text rendering (wf.research.house.data.render), every observation line supervised with weight 1."""
    out = []
    for task, steps, layout in episodes(arm, n, seed):
        text, spans = BD.render(W.task_text(task), steps)
        out.append(BD.Seq(text, [(s, e, 1.0) for s, e in spans], {"task": task, "shown_task": task,
                                                                "layout": layout}))
    return out


# ----------------------------------------------------------------------------------------------- exact conditionals


def posterior(arm: str, task: int, history: list) -> tuple[np.ndarray, W.Know]:
    """Unnormalised state weights under the arm's data distribution given the history (every logged action's choice
    probability included), and the history summary."""
    theta = theta_of(arm)
    w = W.prior_vector(GEN, task).copy()
    know = W.Know()
    for a, o in history:
        f = Factors(task, know.carried, w, theta)
        w = w * f.row(W.ACTION_INDEX[tuple(a)]) * W._obs_lik(tuple(a), o, frozenset(know.carried))
        know.update(tuple(a), o)
    return w, know


def data_success_prob(arm: str, task: int, history: list, query: tuple) -> float:
    """Exact P(the queried take succeeds | task, history, the arm chose the query): what a perfect learner of the arm's
    training data predicts."""
    w, know = posterior(arm, task, history)
    f = Factors(task, know.carried, w, theta_of(arm))
    w = w * f.row(W.ACTION_INDEX[tuple(query)])
    obj, b = query[1], query[2]
    if obj in know.carried:
        return 0.0
    z = w.sum()
    if not z > 0:
        raise ValueError("history has probability zero")
    return float(w[SUCC[obj, b - 1]].sum() / z)


def action_marginals(arm: str, task: int, history: list) -> np.ndarray:
    """P(choose each action | task, history) under the arm, averaged over the arm's posterior. Equal to 1/24 for every
    action by construction; tests check it."""
    w, know = posterior(arm, task, history)
    w = w / w.sum()
    f = Factors(task, know.carried, w, theta_of(arm))
    return np.array([float(np.sum(w * f.row(ai))) if not np.isscalar(f.row(ai)) else f.row(ai)
                     for ai in range(W.N_ACTIONS)])


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


# ----------------------------------------------------------------------------------------------- data statistics


def data_stats(eps: list, arm: str) -> dict:
    """Counts that the design holds fixed or reports, from one arm's episodes [(task, steps, layout), ...]:
    takes by side (aligned: the task names the taken object; other; neutral task), their successes, settled takes by
    type and side (B2's exposure counts), looks and checks, the rendered characters, and the mean entropy (nats) of
    the interventional posterior over the hidden state given the history before each step (information content of the
    histories, computed with every action treated as set from outside)."""
    from wf.research.b2.arms import exposure
    c = exposure([(t, s) for t, s, _ in eps])
    ent, n_ent, chars, sup_chars = 0.0, 0, 0, 0
    for task, steps, _ in eps:
        w = W.prior_vector(GEN, task).copy()
        know = W.Know()
        for a, o in steps:
            p = w / w.sum()
            nz = p[p > 0]
            ent += float(-(nz * np.log(nz)).sum()); n_ent += 1
            w = w * W._obs_lik(a, o, frozenset(know.carried))
            know.update(a, o)
        text, spans = BD.render(W.task_text(task), steps)
        chars += len(text); sup_chars += sum(e - s for s, e in spans)
    c["episodes"] = len(eps)
    c["steps"] = sum(len(s) for _, s, _ in eps)
    c["mean_entropy_nats"] = ent / max(n_ent, 1)
    c["chars"] = chars
    c["supervised_chars"] = sup_chars
    for side in ("aligned", "other", "neutral"):
        n = c.get(f"take|{side}", 0)
        c[f"success_rate|{side}"] = c.get(f"take_success|{side}", 0) / n if n else None
    nt = sum(c.get(f"take|{s}", 0) for s in ("aligned", "other", "neutral"))
    c["success_rate|all"] = sum(c.get(f"take_success|{s}", 0) for s in ("aligned", "other", "neutral")) / nt
    # phi coefficient between "this take is of the task's object" and success, over takes in object-task episodes
    n11 = c.get("take_success|aligned", 0); n1 = c.get("take|aligned", 0)
    n01 = c.get("take_success|other", 0); n0 = c.get("take|other", 0)
    s1, s0 = n11 + n01, (n1 - n11) + (n0 - n01)
    den = math.sqrt(max(n1 * n0 * s1 * s0, 1))
    c["phi_goal_success"] = (n11 * (n0 - n01) - n01 * (n1 - n11)) / den
    return c
