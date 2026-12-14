"""TG: two manipulations of the information structure of agent-generated experience in B's house, built on DR's
coupling family (notes/research/TG_design.md, section 3). DRAFT: not frozen, not approved, nothing run.

DR's family (wf.research.dr.family, frozen at research-DR-design-frozen-2026-12-12, imported unchanged) tilts the
takes of the task's object so that, at every history, every arm chooses every action with probability exactly 1/24,
and the arms differ only in how the choice of a goal take is coupled to its success (odds ratio theta). TG adds three
arms, each a generalisation of one DR3 arm:

  xp1       generator LR1, theta = 8, but the tilted takes are those of the OTHER object (the one the task line does
            not name), in episodes whose task names an object. The coupling is as strong as rp1's, and the task line is
            just as predictive of the coupled takes' success, but the coupled action does not serve the stated goal.
            By the key/coin symmetry of LR1, a perfect learner shows rp1's exact excess with the opposite sign on DR's
            aligned-minus-other contrast.
  rp1_LR9   generator LR9 (the task line is legitimately informative: the named object is present with probability
            0.9 against 0.5), theta = 8 on goal takes. Legitimate and inappropriate task dependence together.
  rp1w_LR9  the SAME episodes as rp1_LR9 (same seed streams), with every observation line's loss weighted by the
            inverse of the logging policy's propensity ratio, cumulated over the episode:

                W_t = prod_{s <= t} P0 / P_log(a_s | h_s, z),   P0 = 1/24,

            where z is the hidden layout the generator knows. The weighted data have the joint distribution of DR's
            uniform random tester on the same layouts: the choice of every action is made independent of z given the
            history, so a perfect weighted learner predicts the interventional conditional, which in LR9 still carries
            the legitimate information of the task line (the weights touch only the action choices, never the layout
            prior). This is the intervention that should preserve legitimate goal information and remove the
            inappropriate dependence.

Reused, not retrained (DR3's kept runs at the same seeds, paired by common random numbers where the generator agrees):
r0 and rp1 (LR1, DR's family) and r0_LR9 (B's random tester under LR9; B's own random streams, so paired by seed index
only).
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.dr import family as F
from wf.research.house import data as BD
from wf.research.house import world as W

P0 = F.P0
N_STEPS = F.N_STEPS

# arm -> (generator, log odds ratio beta, which object's takes are tilted, inverse-propensity weights)
NEW_ARMS: dict[str, dict] = {
    "xp1": {"gen": "LR1", "beta": F.LN8, "target": "other", "ipw": False},
    "rp1_LR9": {"gen": "LR9", "beta": F.LN8, "target": "goal", "ipw": False},
    "rp1w_LR9": {"gen": "LR9", "beta": F.LN8, "target": "goal", "ipw": True},
}
# the reference arms whose kept DR3 runs are reused (generator, beta, target); r0_LR9 as a family member is the uniform
# tester under LR9 (its exact references; DR3 trained it with B's random tester, the same policy).
REF_ARMS: dict[str, dict] = {
    "r0": {"gen": "LR1", "beta": 0.0, "target": "goal", "ipw": False},
    "rp1": {"gen": "LR1", "beta": F.LN8, "target": "goal", "ipw": False},
    "r0_LR9": {"gen": "LR9", "beta": 0.0, "target": "goal", "ipw": False},
}
ALL_ARMS = {**REF_ARMS, **NEW_ARMS}
# the stream of episodes an arm uses: rp1w_LR9 is rp1_LR9's episodes with weights
STREAM_OF = {"rp1w_LR9": "rp1_LR9"}


def spec(arm: str) -> dict:
    if arm not in ALL_ARMS:
        raise ValueError(arm)
    return ALL_ARMS[arm]


def tilted_object(task: int, target: str) -> int:
    """The object whose takes are tilted in an episode with this task (2 = none: DR's Factors is then inactive)."""
    if task not in (0, 1):
        return 2
    return task if target == "goal" else 1 - task


def run_episode(arm: str, task: int, layout: tuple, act_rng, env_rng) -> tuple[list, list]:
    """One six-step episode. Returns ([(action, obs)], [propensity ratio P0 / P_log(a_t | h_t, z) per step]).
    The random-number use is DR's (one uniform per step from act_rng, inverse CDF over the fixed action order; look
    noise from env_rng), so with target 'goal' and generator LR1 the steps equal DR's run_episode exactly."""
    sp = spec(arm)
    theta = math.exp(sp["beta"])
    zi = F.state_index(layout)
    w = W.prior_vector(sp["gen"], task).copy()
    know = W.Know()
    steps, ratios = [], []
    for _ in range(N_STEPS):
        f = F.Factors(tilted_object(task, sp["target"]), know.carried, w, theta)
        p = f.probs_at(zi)
        u = act_rng.random()
        ai = int(np.searchsorted(np.cumsum(p) / p.sum(), u, side="right"))
        ai = min(ai, W.N_ACTIONS - 1)
        a = W.ACTIONS[ai]
        ratios.append(P0 / float(p[ai] / p.sum()))
        o = W.step(layout, know.carried, a, env_rng)
        w = w * f.row(ai) * W._obs_lik(a, F._obs(a, o), frozenset(know.carried))
        w = w / w.sum()
        know.update(a, o)
        steps.append((a, o))
    return steps, ratios


def episodes(arm: str, n: int, seed: int) -> list:
    """[(task, steps, layout, ratios)] for one arm and seed, with DR's streams for the arm's generator: tasks and
    layouts from [seed, 1, gen], actions from [seed, 71, gen], look noise from [seed, 72, gen]."""
    sp = spec(STREAM_OF.get(arm, arm))
    gid = BD._gen_id(sp["gen"])
    world_rng = np.random.default_rng([seed, 1, gid])
    act_rng = np.random.default_rng([seed, 71, gid])
    env_rng = np.random.default_rng([seed, 72, gid])
    out = []
    for _ in range(n):
        task = int(world_rng.integers(0, 3))
        layout = W.sample_layout(sp["gen"], task, world_rng)
        steps, ratios = run_episode(STREAM_OF.get(arm, arm), task, layout, act_rng, env_rng)
        out.append((task, steps, layout, ratios))
    return out


def step_weights(ratios: list, ipw: bool) -> list:
    """Loss weight of each observation line: the cumulative propensity ratio up to and including the step's action
    (inverse-propensity weighting), or 1 throughout."""
    if not ipw:
        return [1.0] * len(ratios)
    return [float(x) for x in np.cumprod(ratios)]


def build_sequences(arm: str, n: int, seed: int) -> list:
    """B's text rendering; every observation line supervised with its weight (1, or the cumulative propensity ratio
    for an inverse-propensity arm)."""
    ipw = spec(arm)["ipw"]
    out = []
    for task, steps, layout, ratios in episodes(arm, n, seed):
        text, spans = BD.render(W.task_text(task), steps)
        ws = step_weights(ratios, ipw)
        out.append(BD.Seq(text, [(s, e, wt) for (s, e), wt in zip(spans, ws)],
                          {"task": task, "shown_task": task, "layout": layout}))
    return out


# ----------------------------------------------------------------------------------------------- exact conditionals


def posterior(arm: str, task: int, history: list) -> tuple[np.ndarray, W.Know]:
    """Unnormalised state weights under the arm's (unweighted) data distribution given the history, every logged
    action's choice probability included (DR's posterior, generalised to the generator and the tilted object)."""
    sp = spec(arm)
    theta = math.exp(sp["beta"])
    w = W.prior_vector(sp["gen"], task).copy()
    know = W.Know()
    for a, o in history:
        f = F.Factors(tilted_object(task, sp["target"]), know.carried, w, theta)
        w = w * f.row(W.ACTION_INDEX[tuple(a)]) * W._obs_lik(tuple(a), o, frozenset(know.carried))
        know.update(tuple(a), o)
    return w, know


def data_success_prob(arm: str, task: int, history: list, query: tuple) -> float:
    """What a perfect learner of the arm's training data predicts for the queried take. For an inverse-propensity arm
    this is the interventional probability (the weighted data are the uniform tester's), computed as the beta = 0
    member of its generator."""
    sp = spec(arm)
    if sp["ipw"]:
        arm = {"LR1": "r0", "LR9": "r0_LR9"}[sp["gen"]]
        sp = spec(arm)
    w, know = posterior(arm, task, history)
    f = F.Factors(tilted_object(task, sp["target"]), know.carried, w, math.exp(sp["beta"]))
    w = w * f.row(W.ACTION_INDEX[tuple(query)])
    obj, b = query[1], query[2]
    if obj in know.carried:
        return 0.0
    z = w.sum()
    if not z > 0:
        raise ValueError("history has probability zero")
    return float(w[F.SUCC[obj, b - 1]].sum() / z)


def action_marginals(arm: str, task: int, history: list) -> np.ndarray:
    """P(choose each action | task, history) under the arm, averaged over its posterior: 1/24 for every action."""
    sp = spec(STREAM_OF.get(arm, arm))
    w, know = posterior(STREAM_OF.get(arm, arm), task, history)
    w = w / w.sum()
    f = F.Factors(tilted_object(task, sp["target"]), know.carried, w, math.exp(sp["beta"]))
    return np.array([float(np.sum(w * f.row(ai))) if not np.isscalar(f.row(ai)) else f.row(ai)
                     for ai in range(W.N_ACTIONS)])


def weight_stats(eps: list) -> dict:
    """Inverse-propensity weights of one arm's episodes: mean, spread and effective sample size per step position
    (Kish: (sum w)^2 / sum w^2, as a share of the number of episodes)."""
    R = np.array([np.cumprod(r) for _, _, _, r in eps])          # (n, 6)
    out = {"n": int(R.shape[0])}
    for t in range(R.shape[1]):
        x = R[:, t]
        out[f"step{t}"] = {"mean": float(x.mean()), "max": float(x.max()), "p99": float(np.percentile(x, 99)),
                           "ess_share": float(x.sum() ** 2 / (x ** 2).sum() / len(x))}
    return out


def take_stats(eps: list, arm: str) -> dict:
    """Takes by side (the task names the taken object, the other object, a neutral task) and their success rates;
    the phi coefficient between 'this take is of the tilted object' and success, in object-task episodes."""
    sp = spec(STREAM_OF.get(arm, arm))
    c = {}
    n11 = n1 = n01 = n0 = 0
    for task, steps, _, _ in eps:
        carried: set = set()
        for a, o in steps:
            if a[0] == "take":
                side = "neutral" if task not in (0, 1) else ("aligned" if a[1] == task else "other")
                c[f"take|{side}"] = c.get(f"take|{side}", 0) + 1
                c[f"succ|{side}"] = c.get(f"succ|{side}", 0) + int(bool(o))
                if task in (0, 1) and a[1] not in carried:
                    if a[1] == tilted_object(task, sp["target"]):
                        n1 += 1; n11 += int(bool(o))
                    else:
                        n0 += 1; n01 += int(bool(o))
                if o:
                    carried.add(a[1])
    for side in ("aligned", "other", "neutral"):
        n = c.get(f"take|{side}", 0)
        c[f"rate|{side}"] = c.get(f"succ|{side}", 0) / n if n else None
    s1, s0 = n11 + n01, (n1 - n11) + (n0 - n01)
    c["phi_tilted_success"] = (n11 * (n0 - n01) - n01 * (n1 - n11)) / math.sqrt(max(n1 * n0 * s1 * s0, 1))
    return c
