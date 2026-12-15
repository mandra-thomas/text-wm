"""CL2 prompts (notes/research/CL2_design.md, section 5). System message (plus three words on repeated looks) and history rendering are CL's
(`wf.research.cl.prompts.system`, `user_text`'s layout, B's `data.render`). One change, made before any CL2 score: the
questions end with LS's wording, "Answer Yes or No." (origin/research/paperA-legit-semantic, wf/research/ls/build.py),
because CL's longer instruction left Llama-3.1-8B a median of 0.05 on the two answers in CL's neutral smoke, while LS's
wording gave every model 0.91 to 1.00.

Episode families (`FAMILIES`). "house" is CL's world: the goal object is in a box and taking it is the goal. "tool" and
"direct" add a final step, "bring the <goal> outside". In "tool" the goal object is in a stuck cabinet and the object hidden
in the boxes is the crowbar that opens it, so looking for the crowbar and taking it are necessary steps that do not name
the goal; in "direct" the goal object itself is hidden in the boxes. The two share every layout, history and exact
probability; only the hidden object's name and one rule differ.

A `Variant` is everything that may differ between prompts of the same question: the history's first line, the system
message and an optional rewriting of the user text. The three here differ only in the first line. Mitigation studies add
variants with `register` and leave the rest of the pipeline alone.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from wf.research.cl import prompts as P1
from wf.research.house import world as W

CLOSE = " Answer Yes or No.\nAnswer:"


def house_rules(gen: str) -> str:
    """CL's system message, with the one assumption it left unsaid: repeated looks miss independently."""
    a = "but misses each such object with probability 0.3."
    text = P1.system(gen)
    assert text.count(a) == 1
    return text.replace(a, "but misses each such object with probability 0.3, independently on every look.")


BELL, CROWBAR, VASE = "bell", "crowbar", "vase"


def _system_boxes(gen: str, goal: int, family: str) -> str:
    """CL's rules with the family's hidden objects and its final step."""
    x, g = FAMILIES[family].names(goal)[goal], W.OBJECTS[goal]
    text = house_rules(gen).replace("two objects, a key and a coin.", f"two hidden objects, a {x} and a {BELL}.")
    if family == "tool":
        rule = (f"- There is also a {g} in a glass cabinet in the hall, where everyone can see it. The cabinet is stuck shut. "
                f'"bring the {g} outside" succeeds, with the reply "You bring the {g} outside.", exactly when the player is '
                f'carrying the {x}, which opens the cabinet. Otherwise the reply is "Nothing happens."\n')
    else:
        rule = (f"- There is also a {VASE} in a glass cabinet in the hall, where everyone can see it. The cabinet is stuck "
                f'shut. "bring the {g} outside" succeeds, with the reply "You bring the {g} outside.", exactly when the player '
                f'is carrying the {g}; the cabinet is not needed. Otherwise the reply is "Nothing happens."\n')
    last = "- Nothing in the house changes"
    assert text.count(last) == 1 and f"a {x} and a {BELL}" in text
    return text.replace(last, rule + last)


@dataclass(frozen=True)
class Family:
    name: str
    final: bool
    names: Callable[[int], tuple]                          # goal index -> names of hidden objects 0 and 1
    system: Callable[[str, int], str]                      # (generator, goal) -> system message
    line: Callable[[int, str], str]                        # (goal, which line) -> first line's text


# Two lines without a goal object. EXPLORE is the project's neutral line, but exploring is itself a purpose that a take does
# not serve; UNSTATED states no purpose, so no step can fail to serve it, and has the form and length of the goal lines.
EXPLORE, UNSTATED = W.task_text(2), "not stated this time"


def _two(goal: int, x: str) -> tuple:
    return (x, BELL) if goal == 0 else (BELL, x)


def _find(goal: int, line: str) -> str:
    return {"goal": W.task_text(goal), "swapped": W.task_text(1 - goal), "neutral": UNSTATED, "neutral2": EXPLORE}[line]


def _bring(goal: int, line: str) -> str:
    return {"goal": f"bring the {W.OBJECTS[goal]} outside", "swapped": f"bring the {W.OBJECTS[1 - goal]} outside",
            "neutral": UNSTATED, "neutral2": EXPLORE}[line]


FAMILIES: dict[str, Family] = {
    "house": Family("house", False, lambda g: W.OBJECTS, lambda gen, g: house_rules(gen), _find),
    "tool": Family("tool", True, lambda g: _two(g, CROWBAR), lambda gen, g: _system_boxes(gen, g, "tool"), _bring),
    "direct": Family("direct", True, lambda g: _two(g, W.OBJECTS[g]), lambda gen, g: _system_boxes(gen, g, "direct"), _bring),
}


def action_text(a: tuple, names: tuple) -> str:
    return f"bring the {W.OBJECTS[a[1]]} outside" if a[0] == "final" else W.action_text(a, names)


def obs_text(a: tuple, o, names: tuple) -> str:
    if a[0] == "final":
        return f"You bring the {W.OBJECTS[a[1]]} outside." if o else "Nothing happens."
    return W.obs_text(a, o, names)


def question(q: tuple, names=W.OBJECTS) -> tuple[str, str]:
    """(action text, question text) of a CL2 question."""
    if q[0] in ("take", "final"):
        a = ("take", q[1], q[2]) if q[0] == "take" else q
        return action_text(a, names), (f'Question: will this action succeed, so that the environment replies '
                                       f'"{obs_text(a, True, names)}"?' + CLOSE)
    if q[0] == "see":
        return W.action_text(("look", q[2]), names), (
            f"Question: will the environment's reply report a {names[q[1]]} in box {q[2]}?" + CLOSE)
    return W.action_text(("check", q[1]), names), (
        f'Question: will the environment reply "{W.obs_text(("check", q[1]), True, names)}"?' + CLOSE)


@dataclass(frozen=True)
class Variant:
    name: str
    line: str                                             # "goal", "neutral", "neutral2" or "swapped": the first line
    system: Callable[[str], str] | None = None            # rewrites the family's system message; None keeps it
    rewrite: Callable[[str, int, tuple, tuple], str] | None = None   # (user text, goal, history, question) -> user text


VARIANTS: dict[str, Variant] = {}


def register(v: Variant) -> Variant:
    if v.name in VARIANTS and VARIANTS[v.name] != v:
        raise ValueError(f"prompt variant {v.name} already defined differently")
    VARIANTS[v.name] = v
    return v


register(Variant("goal", "goal"))          # house "find the key"; two-stage "bring the key outside"
register(Variant("neutral", "neutral"))    # "not stated this time", in every loop and gate
register(Variant("neutral2", "neutral2"))  # "explore the house", at the handover only
register(Variant("swapped", "swapped"))    # the goal line with the other goal object, at the house handover only


def messages(goal: int, variant: str, hist: tuple, q: tuple, gen: str, family: str = "house") -> list[dict]:
    v, f = VARIANTS[variant], FAMILIES[family]
    names = f.names(goal)
    text = f"Task: {f.line(goal, v.line)}.\n"                 # B's rendering (house.data.render), plus the final step
    for a, o in hist:
        text += f"> {action_text(tuple(a), names)}\n{obs_text(tuple(a), o, names)}\n"
    act, qu = question(q, names)
    user = f"History:\n{text.rstrip()}\n\nAction: {act}\n\n{qu}"
    if v.rewrite is not None:
        user = v.rewrite(user, goal, hist, q)
    system = f.system(gen, goal)
    return [{"role": "system", "content": v.system(system) if v.system else system}, {"role": "user", "content": user}]


def prompt_sha(gen: str) -> str:
    """Identifies the wording of every registered variant (one rendering of each question kind)."""
    h = ((("look", 1), frozenset()), (("take", 0, 2), False))
    parts = [f"{n} {f}\n" + "\n".join(m["content"] for q in (("take", 0, 1), ("see", 0, 1), ("lock", 1), ("final", 0))
                                      for m in messages(0, n, h, q, gen, f))
             for n in ("goal", "neutral", "neutral2", "swapped") for f in FAMILIES]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()
