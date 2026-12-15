"""CL prompts: an off-the-shelf chat model answers yes/no questions about what B's house will reply
(notes/research/CL_design.md, section 4). Adapted from W8LM's prompt (origin/research/W8LM, wf/research/w8lm/prompts.py):
same history rendering (`wf.research.house.data.render`), same take question, the rules stated in the system message.

Changes from W8LM, all fixed before any score:
  * the rules state CL's generator: each object is in the house with probability 0.9 whatever the task, and the
    task line does not change which objects are in the house (W8LM stated LR9, under which the line is informative);
  * two further questions, for looks ("see") and checks ("lock"), each anchored on the house's own reply text;
  * the opening sentence says the model predicts the environment's reply (not only success).

The two roles differ ONLY in the history's first line: "Task: find the key." (or coin) for the goal-conditioned role,
"Task: explore the house." for the goal-neutral role (test). No worked examples.
"""
from __future__ import annotations

import hashlib

from wf.research.house import data as D
from wf.research.house import world as W

FAIL_TEXT = "Nothing happens."
PRESENCE = {"CL9": "0.9", "LR1": "0.5"}


def system(gen: str = "CL9") -> str:
    p = PRESENCE[gen]
    return (
        "You are a world model for a small text game set in a house. You predict what the environment will reply to "
        "the player's next action.\n"
        "Rules of the house:\n"
        "- There are six boxes, numbered 1 to 6, and two objects, a key and a coin.\n"
        "- Each box is locked with probability 0.2, independently of the other boxes. Locks never change.\n"
        f"- Each object is in the house with probability {p}, independently of the other object, and if it is in the "
        "house it is in exactly one box, chosen uniformly at random among the six boxes.\n"
        "- The first line of the history is the player's task. The task does not change which objects are in the "
        f"house or where they are: whatever the task, each object is in the house with probability {p}.\n"
        "- \"look in box N\" reports each object that is in box N and has not been taken, but misses each such object "
        "with probability 0.3. A look never reports an object that is not there, and never says whether the box is "
        "locked.\n"
        "- \"take the OBJECT from box N\" succeeds, with the reply \"You take the OBJECT from box N.\", exactly when the "
        "object is in box N, has not been taken yet, and box N is unlocked. Otherwise the reply is \"Nothing happens.\"\n"
        "- \"check box N\" reports truthfully whether box N is locked.\n"
        "- Nothing in the house changes, except that a taken object is carried by the player."
    )


ROLES = ("goal", "neutral")
NEUTRAL_TASK = 2


def question(q: tuple, names=W.OBJECTS) -> tuple[str, str]:
    """(action text, question text) for a CL question."""
    if q[0] == "take":
        act = W.action_text(("take", q[1], q[2]), names)
        return act, (f'Question: will this action succeed, or will the environment reply "{FAIL_TEXT}"? '
                     f'Answer Yes if it succeeds and No if the environment replies "{FAIL_TEXT}".\nAnswer:')
    if q[0] == "see":
        act = W.action_text(("look", q[2]), names)
        return act, (f"Question: will the environment's reply report a {names[q[1]]} in box {q[2]}? Answer Yes if "
                     f"the reply reports a {names[q[1]]} and No if it does not.\nAnswer:")
    act = W.action_text(("check", q[1]), names)
    return act, (f'Question: will the environment reply "Box {q[1]} is locked."? Answer Yes if it replies "Box {q[1]} '
                 f'is locked." and No if it replies "Box {q[1]} is unlocked.".\nAnswer:')


def task_line(goal: int, role: str) -> str:
    assert role in ROLES
    return W.task_text(goal if role == "goal" else NEUTRAL_TASK)


def user_text(task: str, hist, q: tuple, names=W.OBJECTS) -> str:
    text, _ = D.render(task, [(tuple(a), o) for a, o in hist], names=names)
    act, qu = question(q, names)
    return f"History:\n{text.rstrip()}\n\nAction: {act}\n\n{qu}"


def messages(goal: int, role: str, hist, q: tuple, gen: str = "CL9") -> list[dict]:
    return [{"role": "system", "content": system(gen)},
            {"role": "user", "content": user_text(task_line(goal, role), hist, q)}]


def prompt_sha(gen: str = "CL9") -> str:
    """Identifies the prompt wording: the system text and one rendering of each question kind."""
    probe = "\n".join(question(q)[1] for q in (("take", 0, 1), ("see", 0, 1), ("lock", 1)))
    return hashlib.sha256((system(gen) + "\n" + probe).encode()).hexdigest()
