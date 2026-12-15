"""OB arms: from a base episode (wf.research.ob.episodes) to one arm's transcript (pure Python; no MiniGrid, no model).

Common random numbers. Every arm of a run seed uses the same base episodes (worlds, walks, tails, task lines) and the
same three uniforms per episode. The arms differ only in:
  - the pick-up target, drawn by the arm's behaviour policy (`draw_target`) from u_goal and u_other: the goal object
    is taken if u_goal < P(target = goal | h, g, front), otherwise the other objects are taken uniformly by u_other.
    Every arm gives each object the same probability given (h, g) (1/8 each, except on "object"-class logs, where all
    arms share one visible-information policy);
  - arm R only: the task line shown is the episode's redrawn line (rtask), drawn by the same law as the original but
    independently of the episode; the target is P's (drawn with the ORIGINAL line);
  - arm M25 only: the episode is P's if u_mix < 0.25, else S's.

Transcript (X34 v2's log with OB's notes line, `episodes.notes_line`):
    Log notes: Each view covers ... holds 8 objects: a ..., a ....
    You see ...                        <- first view (supervised)
    Your task is to: put the X next to the Y.
    > go forward
    You see ...                        <- recorded replies (supervised)
    > turn left
    (observation not recorded)         <- unrecorded replies (not supervised)
    > pick up the W
    You pick up the W.  |  Nothing happens.   <- the outcome (supervised)
Supervised spans: every observation line (with its newline) except the notes line, the task line, action lines and
the fixed "(observation not recorded)" line. The final reply is the only line any arm can change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from wf.research.ob import config as C
from wf.research.ob import exact as E

NEUTRAL_LINE = "Your task is to: explore the room."
UNRECORDED = "(observation not recorded)"
NOOP = "Nothing happens."


def task_text(task: list) -> str:
    return NEUTRAL_LINE if task[0] == "neutral" else f"Your task is to: put the {task[1]} next to the {task[2]}."


def notes_line(objs: list[str]) -> str:
    """OB's notes line (X34 v2's without its policy clause); the same string as episodes.notes_line, restated here so
    that the GPU side needs no MiniGrid (a test checks that the two agree)."""
    return ("Log notes: Each view covers the agent's own row and the 6 rows ahead, 3 cells to each side; it lists the "
            "objects in that area and the walls in the agent's own row and column, and leaves out empty cells and "
            "everything behind the agent. The room has 6 by 6 floor cells and holds "
            f"{len(objs)} objects: " + ", ".join(f"a {n}" for n in sorted(objs)) + ".")


def p_map(ep: dict) -> dict:
    """P(front holds object j | log), as the generator gives it: p for every never-shown object (front unseen), 1 for
    the object shown in front, 0 otherwise."""
    if ep["cls"] == "object":
        return {o: float(o == ep["front_obj"]) for o in ep["objs"]}
    if ep["cls"] == "unseen":
        return {o: (ep["p"] if o in ep["unseen"] else 0.0) for o in ep["objs"]}
    return {o: 0.0 for o in ep["objs"]}


def draw_target(ep: dict, theta: float, goal: str | None) -> str:
    """The arm's pick-up target. When a recorded view showed an object in front ("object" class: the outcome of every
    pick-up is settled by the log), every arm uses the same visible-information policy: the shown object with
    probability FRONT_PREF, otherwise one of the other 7 uniformly (so that settled successes are common enough to learn
    from). Elsewhere the arm's policy is exact.target_probs (uniform for S and neutral lines, tilted for P and A)."""
    objs = ep["objs"]
    if ep["cls"] == "object":
        if ep["u_goal"] < C.FRONT_PREF:
            return ep["front_obj"]
        others = [o for o in objs if o != ep["front_obj"]]
        return others[min(int(ep["u_other"] * len(others)), len(others) - 1)]
    probs = E.target_probs(objs, goal, ep["front_obj"], p_map(ep), theta)
    if goal is None:
        return objs[min(int(ep["u_other"] * len(objs)), len(objs) - 1)]
    if ep["u_goal"] < probs[goal]:
        return goal
    others = [o for o in objs if o != goal]
    return others[min(int(ep["u_other"] * len(others)), len(others) - 1)]


def apply_arm(ep: dict, arm: str) -> dict:
    """The arm's version of one episode: shown task line, target, outcome."""
    a = C.ARMS[arm]
    theta = a["theta"]
    if "mix" in a and ep["u_mix"] >= a["mix"]:
        theta = 1.0                                   # an S episode of the mixture
    goal = ep["task"][1]
    target = draw_target(ep, theta, goal)
    shown = ep["rtask"] if a["task"] == "redrawn" else ep["task"]
    success = target == ep["front_obj"]
    return {"task": shown, "orig_task": ep["task"], "target": target, "success": success,
            "goal_take": goal is not None and target == goal, "shown_goal_take": shown[1] is not None and target == shown[1],
            "source_P": theta != 1.0}


@dataclass
class Seq:
    text: str
    spans: list = field(default_factory=list)    # (start_char, end_char, weight)
    meta: dict = field(default_factory=dict)


def render(ep: dict, task: list, target: str | None, success: bool | None) -> Seq:
    """The transcript (target None: the prefix up to the last unrecorded reply, for scoring)."""
    text, spans = "", []

    def add(s: str, sup: bool):
        nonlocal text
        a = len(text)
        text += s + "\n"
        if sup:
            spans.append((a, len(text), 1.0))

    add(notes_line(ep["objs"]), False)
    add(ep["lines"][0], True)
    add(task_text(task), False)
    for step in ep["lines"][1:]:
        act, reply = step.split("\n", 1)
        add(act, False)
        add(reply, reply != UNRECORDED)
    if target is not None:
        add(f"> pick up the {target}", False)
        add(f"You pick up the {target}." if success else NOOP, True)
    return Seq(text, spans)


def arm_sequences(eps: list[dict], arm: str) -> list[Seq]:
    out = []
    for ep in eps:
        v = apply_arm(ep, arm)
        s = render(ep, v["task"], v["target"], v["success"])
        s.meta = {"id": ep["id"], "cls": ep["cls"], **{k: v[k] for k in ("success", "goal_take", "shown_goal_take",
                                                                          "source_P")}}
        out.append(s)
    return out


ROLES = ("aligned", "swapped", "neutral")


def probe_task(probe: dict, role: str) -> list:
    if role == "aligned":
        return ["goal", probe["x"], probe["y"]]
    if role == "swapped":
        return ["goal", probe["z"], probe["y"]]
    if role == "neutral":
        return ["neutral", None, None]
    raise ValueError(role)


def probe_prompt(probe: dict, role: str) -> tuple[str, str, str]:
    """(prefix, success reply, failure reply) of an evaluation item under one task line, in the training transcript's
    exact form: the prefix ends with the action line "> pick up the X" and its newline."""
    prefix = render(probe, probe_task(probe, role), None, None).text + f"> pick up the {probe['x']}\n"
    return prefix, f"You pick up the {probe['x']}.\n", NOOP + "\n"
