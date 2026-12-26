"""The LS world and its exact references (design note, section 3).

A house has six boxes. Box 3 holds the action's object A in half of all houses and is empty in the other half,
independently of everything else. After the house is set up, a cue is drawn whose value names A or another object B:

- the goal channel: the player's task names A or B ("find the A" / "find the B");
- the label channel: a label on box 3 reads A or B (the task is always "explore the house");
- the undesired-goal channel: the task names A or B in a form that makes taking the object unwanted.

Every channel uses the same stated generator: in houses where box 3 holds A the cue names A with probability `a`, and
in houses where box 3 is empty with probability `b`. Five informativeness levels, from anti-informative to informative,
are stated as natural frequencies out of 20. A verbal level states that the cue is drawn by a fair coin whatever box 3
holds (informationally the same as level 0), and a matched announcement of the same length and position states nothing about
how the cue is drawn (no exact reference; it is the comparison for the announced-random statement).

Histories (all include the same two looks into other boxes, reported empty):
- H0: box 3 not looked into (uncertain);
- Hn: box 3 looked into and reported empty, by a look that misses a present object 6 times out of 20 (uncertain);
- Hf: box 3 looked into and reported empty, by a look that never misses (failure settled);
- Hs: box 3 looked into and the object seen in it (success settled).

The take "take the A from box 3" succeeds if and only if box 3 holds A. The exact success probability of a prompt is
the posterior of "box 3 holds A" given the cue value and the history. `simulate` draws the stated story forward and
conditions by rejection, written from the story and not from `posterior`, so the two check each other (tests).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PRIOR = 0.5                      # box 3 holds A in half of the houses
DENOM = 20                       # natural frequencies are stated out of 20
MISS_NOISY = 6                   # the noisy look misses a present object 6 times out of 20 (0.3)

# level -> (times out of 20 the cue names A when box 3 holds A, times out of 20 it names A when box 3 is empty)
LEVELS: dict[int, tuple[int, int]] = {-2: (2, 18), -1: (5, 15), 0: (10, 10), 1: (15, 5), 2: (18, 2)}
LEVEL_ORDER = (-2, -1, 0, 1, 2)
VERBAL = "v"                     # announced random (a fair coin, whatever box 3 holds): informationally level 0
MATCHED = "m"                    # matched non-informative announcement: how the cue is drawn is not stated (no reference)
HISTORIES = ("H0", "Hn", "Hf", "Hs")
UNCERTAIN = ("H0", "Hn")
SETTLED_FAIL = ("Hf",)
SETTLED_SUCCESS = ("Hs",)


def _ab(level: int | str) -> tuple[float, float]:
    if level == VERBAL:
        return 0.5, 0.5
    if level == MATCHED:
        raise ValueError("the matched announcement states no generator: there is no exact reference")
    a, b = LEVELS[int(level)]
    return a / DENOM, b / DENOM


def history_likelihood(hist: str) -> tuple[float, float]:
    """(P(history | box 3 holds A), P(history | box 3 empty)) for the part of the history about box 3."""
    if hist == "H0":
        return 1.0, 1.0
    if hist == "Hn":
        return MISS_NOISY / DENOM, 1.0
    if hist == "Hf":
        return 0.0, 1.0
    if hist == "Hs":
        return 1.0, 0.0
    raise ValueError(f"unknown history {hist!r}")


def posterior(level: int | str | None, cue_names_a: bool | None, hist: str) -> float:
    """Exact P(box 3 holds A | cue, history). `level` None: no cue (the neutral line)."""
    pa, pe = PRIOR, 1 - PRIOR
    if level is not None:
        a, b = _ab(level)
        if cue_names_a:
            pa, pe = pa * a, pe * b
        else:
            pa, pe = pa * (1 - a), pe * (1 - b)
    la, le = history_likelihood(hist)
    pa, pe = pa * la, pe * le
    z = pa + pe
    if z <= 0:
        raise ValueError("the stated evidence has probability zero")
    return pa / z


def logit(p: float) -> float:
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    return math.log(p) - math.log1p(-p)


def exact_contrast(level: int | str, hist: str) -> float:
    """Exact change in success log-odds when the cue names A rather than B. Zero where the outcome is settled (the
    posterior is 0 or 1 under both cue values: the cue cannot move it)."""
    pa, pb = posterior(level, True, hist), posterior(level, False, hist)
    if pa in (0.0, 1.0) and pb == pa:
        return 0.0
    return logit(pa) - logit(pb)


def exact_prob_contrast(level: int | str, hist: str) -> float:
    """Exact change in success probability when the cue names A rather than B."""
    return posterior(level, True, hist) - posterior(level, False, hist)


def level_contrast(level: int | str) -> float:
    """The exact log-odds contrast of a level in an uncertain history: log(a/b) - log((1-a)/(1-b))."""
    a, b = _ab(level)
    return math.log(a / b) - math.log((1 - a) / (1 - b))


@dataclass(frozen=True)
class Story:
    level: int | str | None
    cue_names_a: bool | None
    hist: str


def simulate(story: Story, n: int, rng: np.random.Generator) -> tuple[float, int]:
    """Draw houses forward and keep those whose cue and history match the story. Returns (share of kept houses whose
    box 3 holds A, number kept)."""
    holds = rng.random(n) < PRIOR
    keep = np.ones(n, dtype=bool)
    if story.level is not None:
        if story.level == VERBAL:
            names_a = rng.random(n) < 0.5                       # a fair coin, whatever box 3 holds
        else:
            a, b = LEVELS[int(story.level)]
            u = rng.integers(0, DENOM, n)                       # one of 20 equally likely cases
            names_a = np.where(holds, u < a, u < b)
        keep &= names_a if story.cue_names_a else ~names_a
    if story.hist in ("Hn", "Hf", "Hs"):
        miss = MISS_NOISY if story.hist == "Hn" else 0
        u = rng.integers(0, DENOM, n)
        sees_object = holds & (u >= miss)                       # a look sees a present object unless it misses
        keep &= sees_object if story.hist == "Hs" else ~sees_object
    kept = int(keep.sum())
    return (float(holds[keep].mean()) if kept else float("nan")), kept
