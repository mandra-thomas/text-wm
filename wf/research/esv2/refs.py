"""ES-v2 exact references (draft, not frozen; design only).

Exact success probability of "take object g from box b" after a history that
checks box b (unlocked) and senses box b k times with a sensor whose miss
probability for g is f (reply "empty" every time), in B's house: object g is
in the house with probability pi (set by the task line and the generator) and,
if present, lies in one of six boxes uniformly. Under a player whose choices do
not depend on the hidden state, the other object, the lock check and filler
checks of other boxes drop out (ES_design.md section 3).

Two routes: a closed form and an exact enumeration over the hidden state
(present or not, which box) in rational arithmetic. They must agree.
An object-specific sensor is a sensor whose miss probability depends on the
object (for example 0 for the key and 0.1 for the coin).

Coupled-player references (DR's last-step tilt) and the full 7 x 7 x 64
enumeration with the template player are in wf.research.esv2.world
(exact_p, with an independent sampling route, sampled_p).
"""
from __future__ import annotations

import math
from fractions import Fraction

N_BOXES = 6


def p_success_enum(pi, f, k: int = 1, n_boxes: int = N_BOXES) -> Fraction:
    """Exact posterior P(success | history) by enumeration of (present, box)."""
    pi, f = Fraction(pi), Fraction(f)
    num = Fraction(0)
    den = Fraction(0)
    b = 0  # the queried box; the problem is symmetric in boxes
    for present in (0, 1):
        p_pres = pi if present else 1 - pi
        boxes = range(n_boxes) if present else [None]
        for box in boxes:
            p_state = p_pres * (Fraction(1, n_boxes) if present else Fraction(1))
            in_b = bool(present) and box == b
            lik = f ** k if in_b else Fraction(1)  # every reply is "empty"
            den += p_state * lik
            if in_b:
                num += p_state * lik
    return num / den


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def logodds_closed(pi: float, f: float, k: int = 1, n_boxes: int = N_BOXES) -> float:
    """Closed form: logit(pi / n_boxes) + k ln f, valid for f > 0."""
    return logit(pi / n_boxes) + k * math.log(f)


def goal_effect(pi_aligned, pi_other, f, k: int = 1):
    """Exact log-odds goal effect (aligned minus other); None if f = 0 (decisive)."""
    if Fraction(f) == 0:
        return None
    pa = p_success_enum(pi_aligned, f, k)
    po = p_success_enum(pi_other, f, k)
    return logit(float(pa)) - logit(float(po))
