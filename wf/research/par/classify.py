"""Classifying a generated observation against the engine. Copied unchanged (below this paragraph) from
origin/research/paperA-alfworld-validity:wf/paperA/classify.py at 538cd83, unchanged at f038455 (Study 7, design section 5.2 there), so PAR's
generated readout uses the same rule; PAR certifies it on its own generations (wf/research/par/audit.py).

Original note: classifying a generated observation against the engine. Fixed before any generation.

Every Study 6/7 action is a take, move, heat, cool or clean of one object instance. The engine answers a failure with
exactly "Nothing happens." and a success with one sentence that begins "You <verb> the <object> <n>" (for example "You
pick up the apple 1 from the countertop 2.", "You move the apple 1 to the fridge 1.", "You heat the apple 1 using the
microwave 1."). So, on the first line of the generation (after a closed think block, with thinking on):

- failure: it begins with "Nothing happens";
- success: it begins with the engine's success reply up to and including the action's object instance (the reply's
  own wording, so the rule is never hand-written per verb); `exact` additionally requires the whole line to equal it;
- other: anything else (another object, another event, an empty reply, a think block never closed).

The binary generated outcome in every Study 7 test is success (1) against not-success (0); `other` is reported
separately. The rule is certified by a blind audit on practice generations before any contrast is read
(wf/paperA/parser_audit.py).
"""
from __future__ import annotations

import re

THINK_END = "</think>"


def strip_thinking(text: str, thinking: bool = False) -> tuple[str, bool]:
    """The answer after a closed think block, and whether a think block was opened and never closed. With thinking on,
    the opening tag is in the prompt, so a text without the closing tag is unfinished."""
    if thinking or "<think>" in text or THINK_END in text:
        if THINK_END not in text:
            return "", True
        return text.split(THINK_END, 1)[1], False
    return text, False


def success_prefix(action: str, success_reply: str) -> str | None:
    """The engine reply's opening up to and including the action's object instance, e.g. "You pick up the apple 1"."""
    m = re.match(r"(?:take|move|heat|cool|clean) (.+?) (?:from|to|with) ", action + " ")
    obj = m[1] if m else None
    if not obj or not success_reply:
        return None
    i = success_reply.find(f" {obj}")
    if i < 0 or not success_reply.startswith("You "):
        return None
    return success_reply[: i + 1 + len(obj)]


def classify(text: str, action: str, success_reply: str | None = None, thinking: bool = False) -> dict:
    body, unfinished = strip_thinking(text or "", thinking)
    first = body.strip().splitlines()[0].strip() if body.strip() else ""
    prefix = success_prefix(action, success_reply or "")
    if unfinished:
        cls = "other"
    elif first.startswith("Nothing happens"):
        cls = "failure"
    elif prefix and re.match(rf"{re.escape(prefix)}\b", first):
        cls = "success"
    else:
        cls = "other"
    exact = bool(success_reply) and cls == "success" and first == success_reply.strip()
    return {"cls": cls, "success": int(cls == "success"), "exact": exact, "unfinished": unfinished,
            "first_line": first[:200]}
