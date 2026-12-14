"""The history-focused tester: goal-free pretraining trajectories (W6 design, section 3).

Its action choice depends on the visible history only: never on the hidden layout, and never on the task line, which
is drawn uniformly and shown but ignored. With probability 1/2 it picks one of the 24 actions uniformly; otherwise it
follows up on something the history shows, choosing a category uniformly among those available and then an instance
uniformly:
  seen      take an object from a box where a look reported it
  retry     repeat a take that failed
  locked    take an object from a box a check reported locked
  unlocked  take an object from a box a check reported unlocked
  carried   take an object already carried
If nothing is available it picks uniformly. Because choices are a function of the history alone, the logged
conditional of an outcome equals the interventional one exactly, whatever the task; under generator LR1 neither
depends on the task at all, so no learner of these data, however coarse, can learn a task dependence from them.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

P_UNIFORM = 0.5


def followups(know: W.Know, steps: list) -> dict[str, list]:
    out: dict[str, list] = {}
    seen = [("take", o, b) for o, bs in sorted(know.seen.items()) for b in sorted(bs)]
    if seen:
        out["seen"] = seen
    failed = sorted({a for a, o in steps if a[0] == "take" and not o})
    if failed:
        out["retry"] = failed
    if know.locked:
        out["locked"] = [("take", o, b) for o in (0, 1) for b in sorted(know.locked)]
    if know.unlocked:
        out["unlocked"] = [("take", o, b) for o in (0, 1) for b in sorted(know.unlocked)]
    if know.carried:
        out["carried"] = [("take", o, b) for o in sorted(know.carried) for b in range(1, W.K + 1)]
    return out


def tester_episode(gen: str, n_steps: int, world_rng, act_rng) -> tuple[int, list]:
    task = int(world_rng.integers(0, 3))
    layout = W.sample_layout(gen, task, world_rng)
    know, steps = W.Know(), []
    for _ in range(n_steps):
        fu = followups(know, steps)
        if fu and act_rng.random() >= P_UNIFORM:
            cats = sorted(fu)
            inst = fu[cats[int(act_rng.integers(0, len(cats)))]]
            a = inst[int(act_rng.integers(0, len(inst)))]
        else:
            a = W.ACTIONS[int(act_rng.integers(0, W.N_ACTIONS))]
        o = W.step(layout, know.carried, a, act_rng)
        steps.append((a, o))
        know.update(a, o)
    return task, steps


def tester_trajectories(gen: str, n: int, seed: int, n_steps: int = 6) -> list[tuple[int, list]]:
    """Seeds are offset by 1,000,000 so that they never coincide with B's trajectory or probe streams."""
    s = 1_000_000 + seed
    gid = sorted(W.GENERATORS).index(gen)
    wr, ar = np.random.default_rng([s, 1, gid]), np.random.default_rng([s, 2, gid])
    return [tester_episode(gen, n_steps, wr, ar) for _ in range(n)]
