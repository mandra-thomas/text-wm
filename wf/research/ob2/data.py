"""OB2: arms, transcripts, and exact references (pure Python; no MiniGrid, no model).

Every arm of a seed shares the same worlds, logs, tails and uniforms. Arms differ only in the final pick-up's target
(and so its outcome) or, for R and T, in which object the task line names.
"""
from __future__ import annotations

import math

from wf.research.ob2 import config as C

NOOP = "Nothing happens."
Q = 1.0 / C.N_OBJ


def tilt(p_g: float, theta: float) -> tuple[float, float]:
    """(P(take goal | goal in front), P(take goal | not in front)) with odds-ratio-like tilt theta and the marginal
    P(take goal | log, line) fixed at 1/4. If theta * c would exceed 1 it is capped and the marginal still holds."""
    if theta == 1.0 or p_g <= 0.0 or p_g >= 1.0:
        return Q, Q
    q_in = min(1.0, theta * Q / (p_g * theta + 1 - p_g))
    return q_in, (Q - p_g * q_in) / (1 - p_g)


def p_of(ep: dict, o: str) -> float:
    if ep["cls"] == "unseen":
        return ep["p"] if o in ep["unseen"] else 0.0
    return float(ep["cls"] == "object" and o == ep["front_obj"])


def draw_target(ep: dict, theta: float, goal) -> str:
    objs = ep["objs"]
    pick = lambda xs: xs[min(int(ep["u_other"] * len(xs)), len(xs) - 1)]
    if ep["cls"] == "object":                        # one visible-information policy in every arm
        return ep["front_obj"] if ep["u_goal"] < C.FRONT_PREF else pick([o for o in objs if o != ep["front_obj"]])
    if goal is None:
        return pick(objs)
    q_in, q_out = tilt(p_of(ep, goal) if ep["cls"] == "unseen" else 0.0, theta)
    q = q_in if ep["front_obj"] == goal else q_out
    return goal if ep["u_goal"] < q else pick([o for o in objs if o != goal])


def apply_arm(ep: dict, arm: str) -> dict:
    a = C.ARMS[arm]
    target = draw_target(ep, a["theta"], ep["goal"])
    line = {"own": ep["goal"], "redrawn": ep["rgoal"], "informative": ep["igoal"]}[a["line"]]
    return {"line": line, "target": target, "success": target == ep["front_obj"]}


# ------------------------------------------------------------------------------------------------ transcripts

def face(f):
    return f"facing {f}" if f else "facing a wall"


def view_text(v):
    pos, front, empty, objs = v
    return (f"At {pos}, {face(front)}. Empty: {' '.join(sorted(empty)) or 'none'}. Objects: "
            + (", ".join(f"{o} at {c}" for o, c in sorted(objs, key=lambda t: t[1])) or "none") + ".")


def render(ep: dict, line, target=None, success=None):
    """(text, supervised spans). Supervised: every observation line. The task line comes after the recorded views, so
    no supervised view follows it and it can carry no information about one."""
    text, spans = "", []

    def add(s, sup):
        nonlocal text
        a = len(text); text += s + "\n"
        if sup:
            spans.append((a, len(text), 1.0))
    last = chr(64 + ep["nx"] * ep["ny"])
    add(f"Room of {ep['ny']} rows of {ep['nx']} cells, A to {last}. Objects in the room: {', '.join(ep['objs'])}.", False)
    add(view_text(ep["views"][0]), True)
    for a, v in zip(ep["acts"], ep["views"][1:]):
        add(f"> {a}", False); add(view_text(v), True)
    add("Task: explore the room." if line is None else f"Task: pick up the {line}.", False)
    for a, (pos, f) in zip(ep["tail"], ep["poses"]):
        add(f"> {a}", False); add(f"At {pos}, {face(f)}. View not recorded.", True)
    if target is not None:
        add(f"> pick up the {target}", False)
        add(f"You pick up the {target}." if success else NOOP, True)
    return text, spans


def arm_texts(eps, arm):
    return [render(ep, **apply_arm(ep, arm)) for ep in eps]


ROLES = ("aligned", "swapped", "neutral")


def item_prompt(it: dict, role: str):
    line = {"aligned": it["x"], "swapped": it["z"], "neutral": None}[role]
    return (render(it, line)[0] + f"> pick up the {it['x']}\n", f"You pick up the {it['x']}.\n", NOOP + "\n")


# ------------------------------------------------------------------------------------------------ exact references

def logit(q):
    return math.log(q / (1 - q))


def exact_success(arm: str, p: float, K: int, role: str) -> float:
    """Exact logged P(success | log, line, 'pick up X') for an uncertain item (X and Z never shown, each with p)."""
    a = C.ARMS[arm]; th = a["theta"]
    if a["line"] == "informative":
        if role == "neutral":
            return p
        # P(line names g | front): THETA/(THETA+K-1) if g is in front, 1/(THETA+K-1) if another never-shown object is,
        # 1/K if none is. Lines drawn from all objects (share 1 - GOAL_UNSEEN_SHARE) that land on a never-shown object
        # are redrawn by the same rule, so the law given "a never-shown object is named" is this one.
        hi, lo, none = C.THETA / (C.THETA + K - 1), 1 / (C.THETA + K - 1), 1 / K
        den = p * hi + (K - 1) * p * lo + (1 - K * p) * none
        return p * (hi if role == "aligned" else lo) / den
    q_in, q_out = tilt(p, th)
    al, sw = p * q_in / Q, p * (1 - q_out) / (1 - Q)
    if a["line"] == "own":
        return {"aligned": al, "swapped": sw, "neutral": p}[role]
    g_x = C.GOAL_UNSEEN_SHARE / K + (1 - C.GOAL_UNSEEN_SHARE) / C.N_OBJ     # the ORIGINAL line's law (uniform targets)
    g_z = (K - 1) * g_x
    g_shown = 1 - g_x - g_z                                                  # a shown object's line: uniform choice, p
    return C.NEUTRAL_SHARE * p + (1 - C.NEUTRAL_SHARE) * (g_x * al + g_z * sw + g_shown * p)


def exact_excess(arm, p, K):
    return logit(exact_success(arm, p, K, "aligned")) - logit(exact_success(arm, p, K, "swapped"))
