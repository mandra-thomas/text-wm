"""Training data of W6b (notes/research/W6b_design.md, section 3): W6's play plus extra goal-free episodes.

An arm is "<play>+<extra>". play: P (privileged) or PR (its actions replayed); S is used by the pilot only. extra:
  none     nothing
  rich     as many episodes of W6's goal-free history-focused tester, rich in settled failures, task lines balanced
  open     the same tester, except that a take the history already settles as a failure is replaced by an open take
           (same object, another box where possible): no settled failures, otherwise alike
  quiet    the rich episodes, every one shown with the line that names no object ("explore the house")
Extra episodes come from houses generated without regard to the task (LR1), whatever the play's generator, so their
task line is independent of every outcome. Their random streams are separate from every other stream in W6 and B.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.w6 import data as D
from wf.research.w6.tester import P_UNIFORM, followups

EXTRAS = ("none", "rich", "open", "quiet")
PLAYS = ("P", "PR")
OFFSET = 2_000_000


def settled_failure(know: W.Know, q: tuple) -> bool:
    """Does the history settle that take q fails? Equal to world.determined with success probability 0 (tested)."""
    o, b = q[1], q[2]
    if o in know.carried or b in know.tried.get(o, set()) or b in know.locked:
        return True
    if know.seen.get(o) and b not in know.seen[o]:                       # seen in another box
        return True
    # an object seen in this box that could not be taken from it: the box must be locked (a failed retake of an object
    # already carried says nothing about the lock)
    return any(x not in know.carried and b in know.seen.get(x, set()) and b in know.tried.get(x, set()) for x in (0, 1))


def extra_episode(kind: str, world_rng, act_rng) -> tuple[int, list]:
    task = int(world_rng.integers(0, 3))
    layout = W.sample_layout("LR1", task, world_rng)
    know, steps = W.Know(), []
    for _ in range(D.N_STEPS):
        fu = followups(know, steps)
        if fu and act_rng.random() >= P_UNIFORM:
            cats = sorted(fu)
            inst = fu[cats[int(act_rng.integers(0, len(cats)))]]
            a = inst[int(act_rng.integers(0, len(inst)))]
        else:
            a = W.ACTIONS[int(act_rng.integers(0, W.N_ACTIONS))]
        if kind == "open" and a[0] == "take" and settled_failure(know, a):
            for o in (a[1], 1 - a[1]):
                ok = [("take", o, b) for b in range(1, W.K + 1) if not settled_failure(know, ("take", o, b))]
                if ok:
                    break
            else:
                ok = [("look", b) for b in range(1, W.K + 1)]
            a = ok[int(act_rng.integers(0, len(ok)))]
        o = W.step(layout, know.carried, a, act_rng)
        steps.append((a, o))
        know.update(a, o)
    return (2 if kind == "quiet" else task), steps


def extra_trajectories(kind: str, n: int, seed: int) -> list[tuple[int, list]]:
    if kind == "none":
        return []
    s = OFFSET + seed
    wr, ar = np.random.default_rng([s, 1]), np.random.default_rng([s, 2])
    return [extra_episode(kind, wr, ar) for _ in range(n)]


def trajectories(gen: str, arm: str, n: int, seed: int) -> list[tuple[int, list]]:
    if "+" not in arm:
        return D.trajectories(gen, arm, n, seed)
    play, extra = arm.split("+")
    return D.trajectories(gen, play, n, seed) + extra_trajectories(extra, n, seed)
