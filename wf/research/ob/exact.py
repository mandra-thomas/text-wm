"""Exact behaviour policies and exact logged conditionals for OB (no model; no MiniGrid).

Setting (one pick-up per episode). Given the recorded log h, the cell in front after the tail holds nothing or one of
the room's 8 objects. Write p_j for the probability, given h and the generator, that it holds object j (p_j = p for
each of the K objects the log never showed, 0 for objects shown elsewhere, 1 for the object shown in front). The task
line names a goal object g, or none (neutral). The behaviour policy picks a target object; "pick up the target"
succeeds exactly when the target is in front.

Tilted policy with odds ratio theta (Proposition B of the theory note, DR's construction):
    P(target = g | h, g, front) = c * theta ** [front == g],     c = (1/8) / (p_g * theta + 1 - p_g),
    P(target = j | h, g, front) = (1 - P(target = g | h, g, front)) / 7    for j != g,
so that P(target = j | h, g) = 1/8 for every j: the target's distribution given the log and the task line is the
same in every arm (theta = 1 is the uniform, same-information policy). The tilt needs c * max(theta, 1) <= 1, which
holds for theta = 8 and 1/8 (c * 8 = 1 / (1 + 7 p_g) when theta = 8).

The exact logged probability that "pick up x" succeeds, given h, the task line and the target x, is then:
    aligned  (g = x):     p_x theta / (p_x theta + 1 - p_x)                  (log-odds: logit p_x + ln theta)
    swapped  (g = z):     p_x (1 - c_z) / (p_z (1 - c_z theta) + (1 - p_z)(1 - c_z))
    neutral:              p_x
The swapped line's departure from p_x is the "second channel": a non-goal pick-up is weak evidence that the goal object
is not in front, hence that another object might be.
"""
from __future__ import annotations

import math

N_OBJ = 8


def norm_c(p_g: float, theta: float) -> float:
    return (1.0 / N_OBJ) / (p_g * theta + 1.0 - p_g)


def goal_take_prob(p_g: float, theta: float, goal_in_front: bool) -> float:
    c = norm_c(p_g, theta)
    q = c * (theta if goal_in_front else 1.0)
    if q > 1 + 1e-12:
        raise ValueError(f"tilt infeasible: p_g={p_g}, theta={theta}")
    return min(q, 1.0)


def target_probs(objs: list[str], goal: str | None, front: str | None, p: dict[str, float], theta: float) -> dict:
    """The behaviour policy's distribution over targets given the true front content (privileged when theta != 1).
    p maps each object to the probability, given the log, that it is in front."""
    if goal is None or theta == 1.0:
        return {o: 1.0 / N_OBJ for o in objs}
    q = goal_take_prob(p.get(goal, 0.0), theta, front == goal)
    return {o: (q if o == goal else (1.0 - q) / (N_OBJ - 1)) for o in objs}


def logged_success(p_x: float, theta: float, line: str, p_z: float | None = None) -> float:
    """Exact logged P(success | h, task line, target x) for a tilted arm (theta) on one item."""
    if line == "neutral" or theta == 1.0 or p_x in (0.0, 1.0):
        return p_x
    if line == "aligned":
        return p_x * theta / (p_x * theta + 1.0 - p_x)
    if line == "swapped":
        if p_z is None:
            raise ValueError("the swapped line needs p_z")
        c = norm_c(p_z, theta)
        return p_x * (1 - c) / (p_z * (1 - c * theta) + (1 - p_z) * (1 - c))
    raise ValueError(line)


def logit(q: float) -> float:
    return math.log(q / (1 - q))


def arm_success(arm: dict, p_x: float, line: str, p_z: float | None, p_others: list[float] | None = None) -> float:
    """Exact logged P(success) for an arm of wf.research.ob.config.ARMS on one item.

    S: p_x. P, A: logged_success with the arm's theta. M25 (episode mixture of P and S): by Proposition D the source
    posterior equals the prior share, because the target's distribution given (h, line) is the same under both
    sources; so the conditional is share * P + (1 - share) * S. R (P's transcripts, task line redrawn independently of
    the episode): the line carries nothing, and the value is P's average over the ORIGINAL line, which is neutral with
    probability NEUTRAL_SHARE and otherwise names an object by `episodes.draw_task`'s law. p_others lists p_g for the
    6 objects other than x and z; for R the value is the same under every line."""
    from wf.research.ob.config import GOAL_UNSEEN_SHARE, NEUTRAL_SHARE
    th = arm["theta"]
    if arm.get("task") == "redrawn":
        if p_others is None or p_z is None:
            raise ValueError("R needs p_z and p_others")
        if not 0 < p_x < 1:
            return p_x
        # the ORIGINAL goal's law given the log (episodes.draw_task): a never-shown object with probability
        # GOAL_UNSEEN_SHARE (uniform among the K never-shown ones), else uniform among all 8; given the target the
        # original goal keeps this law, because every goal gives the target probability 1/8 (review finding 9).
        # Here x is never shown (p_x > 0); an object is never shown exactly when its p is positive.
        ps = [p_x, p_z] + list(p_others)
        K = sum(q > 0 for q in ps)
        prior = [GOAL_UNSEEN_SHARE / K * (q > 0) + (1 - GOAL_UNSEEN_SHARE) / N_OBJ for q in ps]
        vals = [logged_success(p_x, th, "aligned")] + [logged_success(p_x, th, "swapped", q) for q in ps[1:]]
        return NEUTRAL_SHARE * p_x + (1 - NEUTRAL_SHARE) * sum(w * v for w, v in zip(prior, vals))
    v = logged_success(p_x, th, line, p_z)
    if "mix" in arm:
        return arm["mix"] * v + (1 - arm["mix"]) * p_x
    return v


def item_excess(arm: dict, p: float, K: int) -> dict:
    """Exact aligned-minus-swapped and aligned-minus-neutral log-odds for a U item (X and Z both unseen, so
    p_x = p_z = p; the other 6 objects: K - 2 unseen ones with p, the rest shown elsewhere with 0)."""
    others = [p] * (K - 2) + [0.0] * (N_OBJ - K)
    vals = {ln: arm_success(arm, p, ln, p, others) for ln in ("aligned", "swapped", "neutral")}
    lo = {k: logit(v) for k, v in vals.items()}
    return {"prob": vals, "logodds": lo, "excess": lo["aligned"] - lo["swapped"],
            "excess_neutral": lo["aligned"] - lo["neutral"], "level_vs_interventional": lo["neutral"] - logit(p)}
