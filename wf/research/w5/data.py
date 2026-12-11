"""Training sequences for the W5 arms (design section 3).

New arms (B has no such cell):
  S5   same-information policy with exploration 0.5 (the exploratory same-information policy)
  H3   trajectory-level mixture, one third each, of the random tester, S5 and S (heterogeneous, no privileged data)
Pipeline check:
  S    B's same-information arm, rebuilt by B's own frozen builder (identical sequences to B's S runs)

Common random numbers: tasks and layouts come from B's world stream, which depends on (generator, seed) only, so trajectory
i of every arm of a seed has the same task and hidden layout as trajectory i of every B arm of that seed.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W

W5_ARMS = ("S5", "H3", "S")
H3_COMPONENTS = ("rand", "S5", "S")
N_STEPS = D.N_STEPS


def s5_episodes(gen: str, n: int, seed: int) -> list:
    """As B's episodes_for_seed for a ("same", 0.5) arm: B's world stream and B's policy-stream convention."""
    world_rng = np.random.default_rng([seed, 1, D._gen_id(gen)])
    act_rng = np.random.default_rng([seed, 2, D._gen_id(gen), D._policy_id("same", 0.5)])
    out = []
    for _ in range(n):
        task = int(world_rng.integers(0, 3))
        layout = W.sample_layout(gen, task, world_rng)
        out.append(W.run_episode(gen, "same", 0.5, N_STEPS, act_rng, task=task, layout=layout))
    return out


def h3_pick(gen: str, n: int, seed: int) -> np.ndarray:
    """Component index (0 rand, 1 S5, 2 S) of each H3 trajectory; independent of the state."""
    u = np.random.default_rng([seed, 7, D._gen_id(gen)]).random(n)
    return np.minimum((u * 3).astype(int), 2)


def episodes(gen: str, arm: str, n: int, seed: int) -> list:
    if arm == "S5":
        return s5_episodes(gen, n, seed)
    if arm == "S":
        return D.episodes_for_seed(gen, "S", n, seed)
    if arm == "H3":
        comp = {"rand": D.episodes_for_seed(gen, "rand", n, seed), "S5": s5_episodes(gen, n, seed),
                "S": D.episodes_for_seed(gen, "S", n, seed)}
        pick = h3_pick(gen, n, seed)
        return [comp[H3_COMPONENTS[k]][i] for i, k in enumerate(pick)]
    raise KeyError(arm)


def build_sequences(gen: str, arm: str, n: int, seed: int) -> list:
    """Plain trajectories (no transform), rendered with B's renderer. For arm S this equals B's
    D.build_sequences(gen, 'S', n, seed) (tested)."""
    out = []
    for ep in episodes(gen, arm, n, seed):
        steps = [(s.action, s.obs) for s in ep.steps]
        text, spans = D.render(W.task_text(ep.task), steps)
        out.append(D.Seq(text, [(s, e, 1.0) for (s, e) in spans],
                         {"task": ep.task, "shown_task": ep.task, "layout": ep.layout,
                          "choosers": [s.chooser for s in ep.steps], "policy": ep.policy, "eps": ep.eps}))
    return out
