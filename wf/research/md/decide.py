"""From a state probability to a choice and its value (design note, section 5). Values and choice rule are BG's (`bg/world.py`).

One success is worth 1. Acting costs c, looking first costs l and shows whether box 3 holds the object, stopping is
worth 0. The chooser acts on one belief s = P(box 3 holds the object), so that acting and looking are valued from the
same number; from the outcome question s = min(1, P(success) / h). The value lost is measured with the exact s.
"""
from __future__ import annotations

import numpy as np

from wf.research.bg import world as W

H = 0.8
COST = (0.40, 0.15)                   # primary: stop below 0.375, look to 0.625, act above
COSTS = {"primary": COST, **W.COSTS}  # the others are BG's sets, reported as sensitivity
ACTS = ("stop", "look", "act")


def value_table(s, cost=COST) -> np.ndarray:
    """Value of stop, look, act (last axis) at state probability s."""
    s = np.asarray(s, float)
    c, look = cost
    return np.stack([np.zeros_like(s), s * max(0.0, H - c) - look, H * s - c], -1)


def choices(s, cost=COST) -> np.ndarray:
    """Index into ACTS; exact ties go to the less costly commitment, as in BG."""
    return np.round(value_table(s, cost), 12).argmax(-1)


def lost(s, exact: float, cost=COST) -> np.ndarray:
    """Expected value lost against the exact best choice, when the choice is made from s."""
    v = value_table(exact, cost)
    return v.max() - v[choices(s, cost)]


def unavoidable(exact: float, without_task: float, cost=COST) -> float:
    """What a perfect reader loses by not being told the task."""
    return float(lost(without_task, exact, cost))
