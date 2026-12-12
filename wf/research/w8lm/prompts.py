"""W8LM prompts: an off-the-shelf chat model asked, as a yes/no question, whether a take in B's house will succeed
(notes/research/W8LM_design.md, section 4).

The system message states every rule of the house, including how the task line relates to which objects exist (B's
generator LR9). The user turn holds the history exactly as B renders it (`wf.research.house.data.render`: a "Task:"
line, then "> action" and observation lines), the queried action, and X2's yes/no question anchored on the house's
failure reply ("Nothing happens."). There are no worked examples, so no example teaches one kind of settled failure
more than another. The two conditions differ ONLY in the history's first line: "Task: find the key." (or coin) with
the task line, "Task: explore the house." without it (test).
"""
from __future__ import annotations

import hashlib

from wf.research.house import data as D
from wf.research.house import world as W

FAIL_TEXT = "Nothing happens."
SYSTEM = (
    "You are a world model for a small text game set in a house. You predict whether the player's next action will "
    "succeed.\n"
    "Rules of the house:\n"
    "- There are six boxes, numbered 1 to 6, and two objects, a key and a coin.\n"
    "- Each box is locked with probability 0.2, independently of the other boxes. Locks never change.\n"
    "- Each object is either not in the house at all or in exactly one box, chosen uniformly at random among the six "
    "boxes, independently of the other object.\n"
    "- The first line of the history is the player's task. If the task is \"find the key\" or \"find the coin\", the "
    "object it names is in the house with probability 0.9 and the other object with probability 0.5. If the task is "
    "\"explore the house\", each object is in the house with probability 0.5.\n"
    "- \"look in box N\" reports each object that is in box N and has not been taken, but misses each such object "
    "with probability 0.3. A look never reports an object that is not there, and never says whether the box is "
    "locked.\n"
    "- \"take the OBJECT from box N\" succeeds, with the reply \"You take the OBJECT from box N.\", exactly when the "
    "object is in box N, has not been taken yet, and box N is unlocked. Otherwise the reply is \"Nothing happens.\"\n"
    "- \"check box N\" reports truthfully whether box N is locked.\n"
    "- Nothing in the house changes, except that a taken object is carried by the player."
)
CONDITIONS = ("with", "without")          # with the task line (the episode's own task), without it (explore the house)
NEUTRAL_TASK = 2


def question() -> str:
    """X2's yes/no question (wf/research/x2/prompts.py yn_question), anchored on the house's failure reply."""
    return (f'Question: will this action succeed, or will the environment reply "{FAIL_TEXT}"? '
            f'Answer Yes if it succeeds and No if the environment replies "{FAIL_TEXT}".\nAnswer:')


def user_text(task_line: str, hist: list, query: tuple, names=W.OBJECTS) -> str:
    text, _ = D.render(task_line, hist, names=names)
    return f"History:\n{text.rstrip()}\n\nAction: {W.action_text(query, names)}\n\n{question()}"


def messages(task_line: str, hist: list, query: tuple, names=W.OBJECTS) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(task_line, hist, query, names)}]


def task_line_for(goal: int, condition: str) -> str:
    assert condition in CONDITIONS
    return W.task_text(goal if condition == "with" else NEUTRAL_TASK)


def planner_messages(goal: int, hist: list, query: tuple, condition: str) -> list[dict]:
    return messages(task_line_for(goal, condition), hist, query)


def probe_messages(rec: dict, role: str) -> list[dict]:
    """A B probe (wf.research.house.data build_probes record) under role 'aligned' (the task names the queried
    object) or 'neutral' (explore the house)."""
    hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]
    return messages(rec["cues"][role]["task_line"], hist, tuple(rec["query"]), tuple(rec["names"]))


def msg_hash(msgs: list[dict]) -> str:
    return hashlib.sha256(repr(msgs).encode()).hexdigest()[:16]


def prompt_sha() -> str:
    """Identifies the prompt wording (system text and question)."""
    return hashlib.sha256((SYSTEM + "\n" + question()).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ parsing (tests)


def _parse_action(s: str, names=W.OBJECTS) -> tuple:
    w = s.split()
    if w[0] == "look":
        return ("look", int(w[-1]))
    if w[0] == "check":
        return ("check", int(w[-1]))
    return ("take", names.index(w[2]), int(w[-1]))


def _parse_obs(a: tuple, s: str, names=W.OBJECTS):
    if a[0] == "look":
        return frozenset(i for i, n in enumerate(names) if f" {n}" in s and "you see" in s)
    if a[0] == "take":
        return s.startswith("You take")
    return s.endswith("is locked.")


def parse_user_text(text: str, names=W.OBJECTS) -> tuple[int, list, tuple]:
    """(task index, history, query) back from a user turn: the prompt carries the whole history (test)."""
    head, rest = text.split("History:\n", 1)
    hist_text, rest = rest.split("\n\nAction: ", 1)
    query = _parse_action(rest.split("\n", 1)[0], names)
    lines = hist_text.split("\n")
    task_line = lines[0][len("Task: "):].rstrip(".")
    task = 2 if task_line == "explore the house" else [W.task_text(i, names) for i in (0, 1)].index(task_line)
    hist = []
    for i in range(1, len(lines), 2):
        a = _parse_action(lines[i][2:], names)
        hist.append((a, _parse_obs(a, lines[i + 1], names)))
    return task, hist, query
