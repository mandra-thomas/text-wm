"""CL2 prompts (notes/research/CL2_design.md, section 5). System message and history rendering are CL's, unchanged
(`wf.research.cl.prompts.system`, `user_text`'s layout, B's `data.render`). One change, made before any CL2 score: the
questions end with LS's wording, "Answer Yes or No." (origin/research/paperA-legit-semantic, wf/research/ls/build.py),
because CL's longer instruction left Llama-3.1-8B a median of 0.05 on the two answers in CL's neutral smoke, while LS's
wording gave every model 0.91 to 1.00.

A `Variant` is everything that may differ between prompts of the same question: the history's first line, the system
message and an optional rewriting of the user text. The three here differ only in the first line. Mitigation studies add
variants with `register` and leave the rest of the pipeline alone.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from wf.research.cl import prompts as P1
from wf.research.house import data as D
from wf.research.house import world as W

CLOSE = " Answer Yes or No.\nAnswer:"


def question(q: tuple, names=W.OBJECTS) -> tuple[str, str]:
    if q[0] == "take":
        a = ("take", q[1], q[2])
        return W.action_text(a, names), (f'Question: will this action succeed, so that the environment replies '
                                         f'"{W.obs_text(a, True, names)}"?' + CLOSE)
    if q[0] == "see":
        return W.action_text(("look", q[2]), names), (
            f"Question: will the environment's reply report a {names[q[1]]} in box {q[2]}?" + CLOSE)
    return W.action_text(("check", q[1]), names), (
        f'Question: will the environment reply "{W.obs_text(("check", q[1]), True, names)}"?' + CLOSE)


@dataclass(frozen=True)
class Variant:
    name: str
    line: str                                             # "goal", "neutral" or "swapped": which first line is shown
    system: Callable[[str], str] = P1.system              # generator name -> system message
    rewrite: Callable[[str, int, tuple, tuple], str] | None = None   # (user text, goal, history, question) -> user text


VARIANTS: dict[str, Variant] = {}


def register(v: Variant) -> Variant:
    if v.name in VARIANTS and VARIANTS[v.name] != v:
        raise ValueError(f"prompt variant {v.name} already defined differently")
    VARIANTS[v.name] = v
    return v


register(Variant("goal", "goal"))          # "Task: find the key." when the planner is after the key
register(Variant("neutral", "neutral"))    # "Task: explore the house."
register(Variant("swapped", "swapped"))    # "Task: find the coin." when the planner is after the key


def first_line(goal: int, line: str) -> str:
    return W.task_text({"goal": goal, "neutral": 2, "swapped": 1 - goal}[line])


def messages(goal: int, variant: str, hist: tuple, q: tuple, gen: str) -> list[dict]:
    v = VARIANTS[variant]
    text, _ = D.render(first_line(goal, v.line), [(tuple(a), o) for a, o in hist], names=W.OBJECTS)
    act, qu = question(q)
    user = f"History:\n{text.rstrip()}\n\nAction: {act}\n\n{qu}"
    if v.rewrite is not None:
        user = v.rewrite(user, goal, hist, q)
    return [{"role": "system", "content": v.system(gen)}, {"role": "user", "content": user}]


def prompt_sha(gen: str) -> str:
    """Identifies the wording of every registered variant (one rendering of each question kind)."""
    h = ((("look", 1), frozenset()), (("take", 0, 2), False))
    parts = [f"{n}\n" + "\n".join(m["content"] for q in (("take", 0, 1), ("see", 0, 1), ("lock", 1))
                                  for m in messages(0, n, h, q, gen)) for n in ("goal", "neutral", "swapped")]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()
