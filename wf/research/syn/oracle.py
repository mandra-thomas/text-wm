"""Second oracle for synthetic items: a solver that reads ONLY the rendered rules text and history text (version 2).

It does not import the generator. It parses the rule block (the two flag words, which permits, the set and switch
commands; the event sentences are fixed by the rules), and every display, action and reply of the history. It then
enumerates every hidden assignment the text leaves open (the flag of any box acted on before it was shown, and the
result of every "is shaken" event), replays the history under the printed rules, and keeps an assignment only if
EVERY reply matches its template exactly (review S7):

  set and switch, take and put:  "You <action>." when the action works, "Nothing happens." when it does not;
  go:                            "You arrive at the <place>. You see ..." with every shown flag word and content list
                                 consistent with the replay, every object in exactly one place;
  wait:                          "Time passes." followed only by "Box L switches." / "is shaken." / "rattles." sentences.

The label is "success"/"failure" if every kept assignment agrees, "undetermined" if they disagree, "inconsistent" if
none is kept (a generator bug).
"""
from __future__ import annotations

import itertools
import re

FAIL = "Nothing happens."


def parse_rules(text: str) -> dict:
    m = re.search(r'Every box is either (\w+) or (\w+)\. "(.+?)" makes a box \1\. "(.+?)" makes a box \2\. '
                  r'"(.+?)" switches the box between \1 and \2\.', text)
    if not m:
        raise ValueError("flag rule not recognised")
    v0, v1, s0, s1, sw = m.groups()
    p = re.search(r"the box is (\w+)\. \"put the <object> in box <box>\" works only if you hold the object, you are in "
                  r"the box's place, and the box is \1\. A box that is (\w+) does not let you reach inside it\.", text)
    if not p or {p.group(1), p.group(2)} != {v0, v1}:
        raise ValueError("take/put rule not recognised")
    if not re.search(r'"Box <box> switches\." means that the box switched between', text) or \
            not re.search(r'"Box <box> is shaken\." means that the box was left \w+ or \w+ at random', text):
        raise ValueError("event rule not recognised")
    if not re.search(r'"Box <box> rattles\." means that nothing about the box changed\.', text):
        raise ValueError("rattle rule not recognised")

    def pat(cmd: str) -> re.Pattern:
        return re.compile("^" + re.escape(cmd).replace(re.escape("<box>"), r"(?P<box>[A-H])") + "$")

    return {"values": (v0, v1), "permit": p.group(1), "nonpermit": p.group(2),
            "set": [(pat(s0), v0), (pat(s1), v1)], "switch": pat(sw)}


_DISPLAY = re.compile(r"^You (?:are at|arrive at) the (\w+)\. You see (.+)\.$")
_BOX = re.compile(r"^(?:and )?box ([A-H]) \((\w+)\), which (?:holds (.+)|is empty)$")
_TAKE = re.compile(r"^take the (.+) from box ([A-H])$")
_PUT = re.compile(r"^put the (.+) in box ([A-H])$")
_GO = re.compile(r"^go to the (\w+)$")
_EVENT = re.compile(r"Box ([A-H]) (switches|is shaken|rattles)\.")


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
        objs = [] if held is None else [w[4:] for w in re.split(r", (?=the )| and (?=the )", held)]
        if any(not o.strip() for o in objs) or letter in boxes:
            raise ValueError(f"display not recognised: {part!r}")
        boxes[letter] = (word, objs)
    return place, boxes


def parse_wait(reply: str):
    if not reply.startswith("Time passes."):
        return None
    rest = reply[len("Time passes."):].strip()
    if _EVENT.sub("", rest).strip():
        return None
    return [(L, {"switches": "switch", "is shaken": "shake", "rattles": "rattle"}[e]) for L, e in _EVENT.findall(rest)]


def parse_history(history: str):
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
    box_place: dict[str, str] = {}
    for a, o in [(None, None)] + steps:
        d = first if a is None else (parse_display(o) if _GO.match(a) else False)
        if d is False:
            continue
        if d is None:
            return "inconsistent"
        for L in d[1]:
            if box_place.setdefault(L, d[0]) != d[0]:
                return "inconsistent"
    # boxes touched (by an action or an event) before their first display have an unknown initial flag
    shown, pre, n_shakes = set(first[1]), set(), 0
    for a, o in steps:
        if _GO.match(a):
            shown |= set(parse_display(o)[1])
            continue
        for L, e in ((parse_wait(o) or []) if a == "wait" else []):
            if L not in shown:
                pre.add(L)
            n_shakes += e == "shake"
        m = re.search(r"box ([A-H])", a)
        if m and m.group(1) not in shown:
            pre.add(m.group(1))
    pre = sorted(pre)
    test = _TAKE.match(action)
    if not test:
        raise ValueError("test action not recognised")
    outcomes = set()
    for init in itertools.product(R["values"], repeat=len(pre)):
        for shakes in itertools.product(R["values"], repeat=n_shakes):
            ok, res = _replay(R, first, steps, dict(zip(pre, init)), list(shakes), box_place, test.groups())
            if ok:
                outcomes.add(res)
            if len(outcomes) == 2:
                return "undetermined"
    if not outcomes:
        return "inconsistent"
    return "success" if outcomes == {True} else "failure"


def _switch(R, v):
    return R["values"][1] if v == R["values"][0] else R["values"][0]


def _replay(R, first, steps, flags, shakes, box_place, test) -> tuple[bool, bool]:
    place = first[0]
    contents: dict[str, list[str]] = {}
    held: list[str] = []
    where: dict[str, str] = {}          # object -> box letter or "hand"

    def show(disp) -> bool:
        _, bx = disp
        seen = set()
        for L, (word, objs) in bx.items():
            if flags.setdefault(L, word) != word:
                return False
            if L in contents and sorted(contents[L]) != sorted(objs):
                return False
            for o in objs:
                if o in seen or where.get(o, L) != L:
                    return False             # an object in two boxes, or somewhere it was never put
                seen.add(o)
                where[o] = L
            contents[L] = list(objs)
        return True

    if not show(first):
        return False, False
    for act, obs in steps:
        g = _GO.match(act)
        if g:
            place = g.group(1)
            d = parse_display(obs)
            if d is None or d[0] != place or not show(d):
                return False, False
            continue
        if act == "wait":
            evs = parse_wait(obs)
            if evs is None:
                return False, False
            for L, e in evs:
                if L not in flags:
                    return False, False
                if e != "rattle":
                    flags[L] = _switch(R, flags[L]) if e == "switch" else shakes.pop(0)
            continue
        ok_reply = "You " + act + "."
        tk, pt = _TAKE.match(act), _PUT.match(act)
        if tk or pt:
            o, L = (tk or pt).groups()
            reach = box_place.get(L) == place and flags.get(L) == R["permit"]
            works = reach and (o in contents.get(L, []) if tk else o in held)
            if works:
                if tk:
                    contents[L].remove(o)
                    held.append(o)
                    where[o] = "hand"
                else:
                    held.remove(o)
                    contents[L].append(o)
                    where[o] = L
            if obs != (ok_reply if works else FAIL):
                return False, False
            continue
        target = None
        for pat, val in R["set"]:
            mm = pat.match(act)
            if mm:
                target = (mm.group("box"), val)
        mm = R["switch"].match(act)
        if mm:
            target = (mm.group("box"), None)
        if target is None:
            raise ValueError(f"action not recognised: {act!r}")
        L, v = target
        works = box_place.get(L) == place
        if works:
            if L not in flags:
                return False, False
            flags[L] = v if v is not None else _switch(R, flags[L])
        if obs != (ok_reply if works else FAIL):
            return False, False
    o, L = test
    return True, bool(box_place.get(L) == place and o in contents.get(L, []) and flags.get(L) == R["permit"])
