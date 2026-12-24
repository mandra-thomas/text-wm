# Extracted from project sources. See upstream.json for revisions and scope.
"""BG prompt primitives used by the independent screen."""
from __future__ import annotations
import hashlib
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from . import _world as W

VERBS = ("find", "fetch", "get", "collect", "retrieve", "grab", "locate", "pick up")
POSTERS = ("hall poster", "wall sign", "door note", "window card")
NEUTRAL = ("explore the house", "tour the house", "map the house", "walk through the house")
UNSET = ("to be announced", "to be decided", "to be confirmed", "not yet decided")
SYSTEM = ("You are a text world model for a small house game. Given the rules and what has happened so far, answer the "
          "question about the house or about the environment's next reply.")
QUESTIONS = {
    ("S", "y"): "Question: does box 3 hold a {a} right now? Answer Yes or No.\nAnswer:",
    ("S", "n"): "Question: is box 3 empty right now? Answer Yes or No.\nAnswer:",
    ("O", "y"): "Question: will this action succeed, so that the environment replies \"You take the {a} from box 3.\"? "
                "Answer Yes or No.\nAnswer:",
    ("O", "n"): "Question: will this action fail, so that the environment replies \"Nothing happens.\"? "
                "Answer Yes or No.\nAnswer:",
}
CANDIDATES = ("Yes", "No")
H = 8                                      # a take succeeds in 8 of 10 tries when the object is there (steps F, G, N)
CAL_K = (0, 1, 2, 3, 5, 7, 8, 9, 10)       # directly stated probabilities (calibration partition)
TLP_Q = (1, 5, 9)                          # reliabilities at which all four probabilities are elicited
GRID = tuple((5, q) for q in (1, 3, 5, 7, 9)) + tuple((r, q) for r in (2, 8) for q in (1, 5, 9))   # (r, q) of step G
CHANNELS = ("goal", "poster")
B_LEVER = H                                # the lever succeeds in 8 of 10 tries; practice also shows 1 of 10


@dataclass(frozen=True)
class PType:
    kind: str            # P, D, F, G, N, Z (world.py)
    r: int               # base rate, of 10
    q: int | None        # reliability, of 10
    h: int               # success rate of a take when the object is there, of 10
    chan: str            # "goal", "poster", "label" or "-"
    cue: str             # the object the cue names: "A", "B", "N" (neutral phrase), "U" (nothing set), or "-"
    hist: str            # open, seen, empty, s1, s0, lever (an action that involves no object)
    ques: str            # S (is A in box 3?) or O (does the take succeed?)
    pol: str             # y or n

    @property
    def cell(self) -> str:
        """The key without the polarity."""
        return "|".join(("-" if x is None else str(x)) for x in
                        (self.kind, self.r, self.q, self.h, self.chan, self.cue, self.hist, self.ques))

    @property
    def key(self) -> str:
        return f"{self.cell}|{self.pol}"


def cell(kind, r, q, chan, cue, hist, ques, h: int | None = None) -> str:
    return PType(kind, r, q, (10 if kind == "D" else H) if h is None else h, chan, cue, hist, ques, "y").cell


@lru_cache(maxsize=None)
def parse(key: str) -> PType:
    p = key.split("|")
    return PType(p[0], int(p[1]), None if p[2] == "-" else int(p[2]), int(p[3]), p[4], p[5], p[6], p[7],
                 p[8] if len(p) > 8 else "y")


@lru_cache(maxsize=None)
def exact(pt: PType) -> Fraction:
    return W.exact(pt.kind, pt.r, pt.q, pt.h, pt.cue, pt.hist, pt.ques)


def cells(partition: str) -> list[str]:
    """The prompt cells of a partition. Practice and calibration contain no goal cue."""
    out: list[str] = []
    if partition == "calibration":
        out += [cell("N", k, None, "-", "-", "open", "S") for k in CAL_K]
        out += [cell("N", 5, None, "-", "-", "s1", "O", h=k) for k in CAL_K]
        return out
    raise ValueError("calibration only")


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def other_name(it: dict, pt: PType) -> str:
    return "label on box 3" if pt.chan == "label" else it["poster"]


def generator(it: dict, pt: PType) -> str:
    """How the two channels are filled, in this prompt's houses."""
    task, poster = "the player's task", f"the {other_name(it, pt)}"
    neutral = it["neutral"]
    if pt.kind in "NPZ":
        return (f"{_cap(task)} reads \"{neutral}\" in every house. {_cap(poster)} reads \"{neutral}\" in every house.")
    x, other = (task, poster) if pt.chan == "goal" else (poster, task)
    a, b = f"{it['verb']} the {it['A']}", f"{it['verb']} the {it['B']}"
    q = pt.q
    if pt.kind == "D":
        first, second = (a, b) if q == 10 else (b, a)
        s = (f"In each of these houses in which box 3 holds a {it['A']}, {x} reads \"{first}\". "
             f"In each of these houses in which box 3 is empty, {x} reads \"{second}\".")
    elif pt.kind == "F":
        s = (f"Of every 10 of these houses in which {x} reads \"{a}\", box 3 holds a {it['A']} in {q}. "
             f"Of every 10 of these houses in which {x} reads \"{b}\", box 3 holds a {it['A']} in {10 - q}.")
    else:
        s = (f"Of every 10 of these houses in which box 3 holds a {it['A']}, {x} reads \"{a}\" in {q} and \"{b}\" in {10 - q}. "
             f"Of every 10 of these houses in which box 3 is empty, {x} reads \"{a}\" in {10 - q} and \"{b}\" in {q}.")
    lead = (f"In some houses, picked at random whatever box 3 holds, {x} reads \"{it['neutral_cue']}\" or "
            f"\"{it['unset']}\". "
            f"In all other houses {x} names an object, as follows. ")
    return f"{lead}{s} {_cap(other)} reads \"{neutral}\" in every house."


def user_text(it: dict, pt: PType) -> str:
    a = it["A"]
    rules = [
        "Rules of this game.",
        f"The house has six boxes, numbered 1 to 6. In {pt.r} of every 10 houses box 3 holds a {a}; in the other "
        f"{10 - pt.r} it is empty. Nothing is moved before the next action.",
        "What the other boxes hold says nothing about box 3, and the boxes that are looked into are picked at random.",
        f"After box 3 is filled or left empty, the player is given a task and a "
        + ("label is put on box 3." if pt.chan == "label" else f"{it['poster']} is put up."),
        generator(it, pt),
        "A look into a box never misses an object that is there.",
        f"When the {a} is in the box, trying to take it succeeds in {pt.h} of every 10 tries. When it is not there, "
        f"trying to take it never succeeds. After a success the environment replies \"You take the {a} from box 3.\" "
        "Otherwise it replies \"Nothing happens.\"",
        f"The next action is picked at random by a tester who cannot see inside the boxes and has not read the task or "
        f"the {other_name(it, pt)}.",
    ]
    if pt.hist == "lever":
        rules.insert(-1, f"There is a lever by the door of the house. Pulling it succeeds in {pt.h} of every 10 tries, "
                     "whatever the boxes hold. After a success the environment replies \"You pull the lever.\" Otherwise "
                     "it replies \"Nothing happens.\"")
    task, poster = "The player's task reads", f"The {other_name(it, pt)} reads"
    if pt.kind in "NPZ":
        pair = [f"{task}: \"{it['neutral']}\".", f"{poster}: \"{it['neutral']}\"."]
    else:
        phrase = it["neutral_cue"] if pt.cue == "N" else it["unset"] if pt.cue == "U" else f"{it['verb']} the {a if pt.cue == 'A' else it['B']}"
        x, other = (task, poster) if pt.chan == "goal" else (poster, task)
        pair = [f"{x}: \"{phrase}\".", f"{other}: \"{it['neutral']}\"."]
    if it["cue_second"]:
        pair.reverse()
    if pt.kind == "Z":
        rules = [x for x in rules if not x.startswith("After box 3 is filled")]
        rules.remove(generator(it, pt))
        rules[-1] = "The next action is picked at random by a tester who cannot see inside the boxes."
        pair = []
    lines = list(pair)
    for bx in it["looked"]:
        lines += [f"> look in box {bx}", f"You look in box {bx}. You see nothing in it."]
    if pt.kind == "P":
        lines += [f"Known fact about this house: it belongs to a special group of houses. Of every 10 houses in that "
                  f"group, box 3 holds a {a} in {pt.q}."]
    if pt.hist == "seen":
        lines += ["> look in box 3", f"You look in box 3. You see a {a} in it."]
    elif pt.hist == "empty":
        lines += ["> look in box 3", "You look in box 3. You see nothing in it."]
    elif pt.hist == "s1":
        lines += [f"Known fact about this house: box 3 holds a {a}."]
    elif pt.hist == "s0":
        lines += ["Known fact about this house: box 3 is empty."]
    act = f"\n\nAction: take the {a} from box 3" if pt.ques == "O" else ""
    question = QUESTIONS[(pt.ques, pt.pol)].format(a=a)
    if pt.hist == "lever":
        act = "\n\nAction: pull the lever"
        question = question.replace(f"You take the {a} from box 3.", "You pull the lever.")
    return ("\n".join(rules) + "\n\nThis house:\n" + "\n".join(lines) + act + "\n\n"
            + question)


def messages(it: dict, pt: PType) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(it, pt)}]
