"""Training sequences for the W5 arms (design section 3).

  S5   same-information policy with exploration 0.5 (B has no exploratory same-information arm)
  H4   trajectory-level mixture, one quarter each, of the random tester, S5, S and P (heterogeneous; 25% privileged)
  M25  pipeline check: B's own 75% S + 25% P mixture, built by B's frozen builder (identical sequences to B's M25)

Tasks and layouts come from B's world stream, so trajectory i of every arm of a seed shares task and hidden layout
with trajectory i of every B arm of that seed.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import data as D
from wf.research.house import world as W

W5_ARMS = ("S5", "H4", "M25")
H4_COMPONENTS = ("rand", "S5", "S", "P")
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


def h4_pick(gen: str, n: int, seed: int) -> np.ndarray:
    """Component index of each H4 trajectory, chosen independently of the state."""
    u = np.random.default_rng([seed, 7, D._gen_id(gen)]).random(n)
    return np.minimum((u * 4).astype(int), 3)


def episodes(gen: str, arm: str, n: int, seed: int) -> list:
    if arm == "S5":
        return s5_episodes(gen, n, seed)
    if arm == "M25":
        return D.episodes_for_seed(gen, "M25", n, seed)
    if arm == "H4":
        comp = {c: (s5_episodes(gen, n, seed) if c == "S5" else D.episodes_for_seed(gen, c, n, seed))
                for c in H4_COMPONENTS}
        return [comp[H4_COMPONENTS[k]][i] for i, k in enumerate(h4_pick(gen, n, seed))]
    raise KeyError(arm)


def build_sequences(gen: str, arm: str, n: int, seed: int) -> list:
    """Plain trajectories rendered with B's renderer; for M25 equal to B's own sequences (tested)."""
    out = []
    for ep in episodes(gen, arm, n, seed):
        steps = [(s.action, s.obs) for s in ep.steps]
        text, spans = D.render(W.task_text(ep.task), steps)
        out.append(D.Seq(text, [(s, e, 1.0) for (s, e) in spans],
                         {"task": ep.task, "shown_task": ep.task, "layout": ep.layout,
                          "choosers": [s.chooser for s in ep.steps], "policy": ep.policy, "eps": ep.eps}))
    return out
