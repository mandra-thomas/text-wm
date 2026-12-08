"""Second oracle for synthetic items: a solver that reads ONLY the rendered rules text and the rendered history text.

It does not import the generator. It parses the rule block (the two flag words, which one permits take, the set,
switch and shake commands), parses every display, action and reply in the history, and then enumerates every hidden
assignment the text leaves open: the flag of any box acted on before it was ever shown, and the result of every shake.
For each assignment it replays the history under the stated rules and keeps the assignment only if every predicted
reply and every displayed flag word matches the text. The test action's label is then

  success       if it works under every consistent assignment,
  failure       if it fails under every consistent assignment,
  undetermined  if consistent assignments disagree,
  inconsistent  if no assignment reproduces the history (a generator bug).

Words are matched whole (regular expressions anchored on the fixed templates), so a name inside another word cannot
match.
"""
from __future__ import annotations

import itertools
import re

FAIL = "Nothing happens."


def parse_rules(text: str) -> dict:
    m = re.search(r"Every box is either (\w+) or (\w+)\. \"(.+?)\" makes a box \1\. \"(.+?)\" makes a box \2\. "
                  r"\"(.+?)\" switches the box", text)
    if not m:
        raise ValueError("rule block not recognised")
    v0, v1, s0, s1, tg = m.groups()
    p = re.search(r"and the box is (\w+)\. A box that is (\w+) does not let you reach", text)
    if not p:
        raise ValueError("take rule not recognised")

    def pat(cmd: str) -> re.Pattern:
        return re.compile("^" + re.escape(cmd).replace(re.escape("<box>"), r"(?P<box>[A-H])") + "$")

    return {"values": (v0, v1), "permit": p.group(1), "nonpermit": p.group(2),
            "set": [(pat(s0), v0), (pat(s1), v1)], "switch": pat(tg), "shake": pat("shake box <box>")}


_DISPLAY = re.compile(r"^You (?:are at|arrive at) the (\w+)\. You see (.+)\.$")
_BOX = re.compile(r"^(?:and )?box ([A-H]) \((\w+)\), which (?:holds (.+)|is empty)$")
_TAKE = re.compile(r"^take the (\S+) from box ([A-H])$")
_GO = re.compile(r"^go to the (\w+)$")


def parse_display(line: str):
    m = _DISPLAY.match(line)
    if not m:
        return None
    place, body = m.groups()
    boxes = {}
    for part in body.split("; "):
        b = _BOX.match(part)
        if not b:
            raise ValueError(f"display part not recognised: {part!r}")
        letter, word, held = b.groups()
        objs = [] if held is None else [w[4:] for w in re.split(r", | and ", held)]
        if any(not o or " " in o for o in objs):
            raise ValueError(f"object list not recognised: {held!r}")
        boxes[letter] = (word, objs)
    return place, boxes


def parse_history(history: str) -> tuple[tuple, list[tuple[str, str]]]:
    """Returns (first display, [(action, reply), ...]); the task line is skipped."""
    blocks = history.split("\n> ")
    head = [l for l in blocks[0].splitlines() if not l.startswith("Your task is to:")]
    if len(head) != 1:
        raise ValueError("first observation not recognised")
    first = parse_display(head[0])
    if first is None:
        raise ValueError("first observation is not a display")
    steps = []
    for b in blocks[1:]:
        act, _, obs = b.partition("\n")
        steps.append((act.strip(), obs.strip()))
    return first, steps


def solve(rules_text: str, history: str, action: str) -> str:
    R = parse_rules(rules_text)
    first, steps = parse_history(history)
    permit = R["permit"]
    other = R["nonpermit"]
    # box -> place and contents are fixed by the displays (boxes are transparent); unknowns: flags of boxes acted on
    # before being shown, and shake results.
    box_place: dict[str, str] = {}
    for disp in [first] + [parse_display(o) for _, o in steps]:
        if disp:
            for L in disp[1]:
                box_place.setdefault(L, disp[0])
    n_shakes = sum(1 for a, _ in steps if R["shake"].match(a))
    letters = sorted(box_place)
    t = _TAKE.match(action)
    if not t:
        raise ValueError("test action not recognised")
    outcomes = set()
    # the initial flag of every box is a hidden variable; displays constrain it
    for init in itertools.product((permit, other), repeat=len(letters)):
        for shakes in itertools.product((permit, other), repeat=n_shakes):
            ok, res = _replay(R, first, steps, dict(zip(letters, init)), list(shakes), box_place, t.groups())
            if ok:
                outcomes.add(res)
            if len(outcomes) == 2:
                return "undetermined"
    if not outcomes:
        return "inconsistent"
    return "success" if outcomes == {True} else "failure"


def _replay(R, first, steps, flags, shakes, box_place, test) -> tuple[bool, bool]:
    place, boxes = first
    contents: dict[str, list[str]] = {}
    held: list[str] = []

    def check_display(disp) -> bool:
        p, bx = disp
        for L, (word, objs) in bx.items():
            if flags[L] != word:
                return False
            if L in contents and contents[L] != objs:
                return False
            contents[L] = list(objs)
        return True

    if not check_display(first):
        return False, False
    for act, obs in steps:
        g = _GO.match(act)
        if g:
            place = g.group(1)
            d = parse_display(obs)
            if d is None or d[0] != place or not check_display(d):
                return False, False
            continue
        if act == "wait":
            if obs != "Time passes.":
                return False, False
            continue
        tk = _TAKE.match(act)
        if tk:
            o, L = tk.groups()
            works = (box_place.get(L) == place and o in contents.get(L, []) and flags.get(L) == R["permit"])
            if works:
                contents[L].remove(o)
                held.append(o)
                if obs != f"You take the {o} from box {L}.":
                    return False, False
            elif obs != FAIL:
                return False, False
            continue
        matched = False
        for pat, val in R["set"]:
            mm = pat.match(act)
            if mm:
                matched = True
                L = mm.group("box")
                if box_place.get(L) == place:
                    flags[L] = val
                    if obs == FAIL:
                        return False, False
                elif obs != FAIL:
                    return False, False
        mm = R["switch"].match(act)
        if mm:
            matched = True
            L = mm.group("box")
            if box_place.get(L) == place:
                flags[L] = R["values"][1] if flags[L] == R["values"][0] else R["values"][0]
                if obs == FAIL:
                    return False, False
            elif obs != FAIL:
                return False, False
        mm = R["shake"].match(act)
        if mm:
            matched = True
            L = mm.group("box")
            if box_place.get(L) == place:
                flags[L] = shakes.pop(0)
                if obs == FAIL:
                    return False, False
            elif obs != FAIL:
                return False, False
        if not matched:
            raise ValueError(f"action not recognised: {act!r}")
    o, L = test
    return True, bool(box_place.get(L) == place and o in contents.get(L, []) and flags.get(L) == R["permit"])
