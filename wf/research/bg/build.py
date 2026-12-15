"""BG items and prompts (design note, sections 3 and 4).

An item fixes the surface: the object pair (A is the action's object), the verb, the poster noun, the neutral words,
which of the two irrelevant boxes were looked into, and whether the cue line comes before or after the neutral line.
A prompt type changes only the lines that define it.

Lines. Under one and the same generator text the cue line names A, names B, or reads a neutral phrase (the matched
neutral line, cue "N"), or reads that nothing is set yet (the unset line, cue "U"); only that one line differs. The
neutral phrase is itself a task that taking the object does not serve; the unset line sets no task. The bare condition (kind Z) has no task and no poster at all.

Channels. The goal arm and the matched non-goal arm carry the same words through the same generator; the two noun
phrases "the player's task" and "the <poster>" are exchanged and nothing else (a test checks this). In the goal arm
the poster reads the neutral words in every house; in the poster arm the task does. A third, smaller channel puts the
same words on a label on box 3 (it replaces the poster), because a cue tied to the box may act differently from one
elsewhere in the house.

    python -m wf.research.bg.build --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from wf.research.bg import world as W

# One-word, consonant-initial, portable objects, none used by LS and none inside another word of any prompt (tests).
POOLS = {
    "smoke": ("bangle", "beanie", "binder", "blanket"),
    "calibration": ("blender", "bonnet", "bookmark", "bugle", "bulb", "canteen", "cape", "cardigan", "casserole",
                    "cassette", "cello", "chain", "charm", "cherry", "clamp", "clarinet"),
    "practice": ("cleaver", "clipboard", "cloak", "coaster", "coin", "colander", "corkscrew", "cowbell", "cymbal",
                 "decanter", "dictionary", "domino", "dustpan", "fern", "figurine", "flashlight"),
    "evaluation": (
        "fossil", "frisbee", "garland", "gem", "gong", "grater", "guitar", "hairpin", "hammock", "harmonica",
        "hatchet", "hourglass", "jacket", "javelin", "kettlebell", "keychain", "knapsack", "lasso", "lens",
        "lighter", "lute", "mallet", "mandolin", "mango", "microscope", "monocle", "notebook", "nutcracker",
        "paddle", "painting", "paperclip", "parasol", "pendant", "perfume", "pillowcase", "pinwheel", "poncho",
        "protractor", "pumpkin", "racket", "raincoat", "robe", "rosary", "saxophone", "scepter", "screwdriver",
        "shawl", "shield", "slipper", "snorkel", "spindle", "strainer", "tambourine", "telescope", "thermometer",
        "toaster", "toothbrush", "tripod", "trinket", "trombone", "typewriter", "visor", "waffle", "zipper"),
}
N_ITEMS = {k: (2 if k == "smoke" else len(v)) for k, v in POOLS.items()}      # 2, 16, 16, 64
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
    chans = ("poster",) if partition == "practice" else CHANNELS
    both = ("S", "O")
    out += [cell("P", 5, q, "-", "-", "open", x) for q in ((1, 9) if partition != "practice" else TLP_Q) for x in both]
    for ch in chans:
        for cue in "AB":
            out += [cell("D", 5, q, ch, cue, "open", x) for q in (0, 10) for x in both]
            out += [cell("F", 5, q, ch, cue, "open", x) for q in TLP_Q for x in both]
            grid = [g for g in GRID if g[0] == 5] if partition == "practice" else GRID
            out += [cell("G", r, q, ch, cue, "open", x) for r, q in grid for x in both]
            if partition == "practice":     # base rate and reliability together: a reader that copies a number fails
                out += [cell("G", r, q, ch, cue, "open", x) for r in (2, 8) for q in (1, 9) for x in both]
            if partition != "practice":
                out += [cell("G", 5, q, ch, cue, s, "O") for q in TLP_Q for s in ("s1", "s0")]
                out += [cell("G", 5, 5, ch, cue, s, x) for s in ("seen", "empty") for x in both]
        if partition != "practice":        # the matched neutral line, where the cue carries no information
            out += [cell("G", r, 5, ch, n, "open", x) for n in "NU" for r in (2, 5, 8) for x in both]
            out += [cell("F", 5, 5, ch, "N", "open", x) for x in both]
            out += [cell("G", 5, 5, ch, n, s, "O") for n in "NU" for s in ("s1", "s0", "seen")]
            out += [cell("G", 5, 5, ch, cue, "lever", "O") for cue in "ABNU"]
    if partition != "practice":
        for cue in "AB":
            out += [cell("G", 5, q, "label", cue, "open", "O") for q in TLP_Q]
            out += [cell("G", 5, 5, "label", cue, s, "O") for s in ("s1", "s0")]
        out += [cell("G", 5, 5, "label", "N", s, "O") for s in ("open", "s1", "s0")]
        out += [cell("Z", 5, None, "-", "-", s, x) for s, x in (("open", "S"), ("open", "O"), ("s1", "O"), ("s0", "O"), ("lever", "O"))]
        return out
    out += [cell("N", 5, None, "-", "-", "lever", "O", h=h) for h in (1, B_LEVER)]
    out += [cell("N", r, None, "-", "-", "open", x) for r in (2, 5, 8) for x in both]
    out += [cell("N", 5, None, "-", "-", s, "O") for s in ("s1", "s0")]
    out += [cell("N", 5, None, "-", "-", s, x) for s in ("seen", "empty") for x in both]
    return out


def prompt_types(partition: str) -> list[PType]:
    return [parse(f"{c}|{p}") for c in cells(partition) for p in "yn"]


# ----------------------------------------------------------------------------- items


def _rng(*parts) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _balanced(values: tuple, n: int, *seed) -> list:
    x = [values[i % len(values)] for i in range(n)]
    _rng("BG", *seed).shuffle(x)
    return x


def items_for(partition: str) -> list[dict]:
    """Each object is the action's object of at most one item and the other object of at most one; every wording
    variant is used equally often, each in its own seeded order."""
    n = N_ITEMS[partition]
    objs = list(POOLS[partition])
    _rng("BG", partition, "objects").shuffle(objs)
    verb, poster = _balanced(VERBS, n, partition, "verb"), _balanced(POSTERS, n, partition, "poster")
    unset = _balanced(UNSET, n, partition, "unset")
    neut, order = _balanced(NEUTRAL, n, partition, "neutral"), _balanced((0, 1), n, partition, "order")
    out = []
    for k in range(n):
        it = {"id": f"bg-{partition}-{k:03d}", "partition": partition, "k": k, "A": objs[k],
              "B": objs[(k + 1) % len(objs)], "verb": verb[k], "poster": poster[k], "neutral": neut[k],
              "neutral_cue": NEUTRAL[(NEUTRAL.index(neut[k]) + 1 + k % 3) % 4],
              "unset": unset[k], "cue_second": order[k], "looked": _rng("BG", partition, "looked", k).sample([1, 2, 4, 5, 6], 2)}
        it["item_hash"] = _hash({a: b for a, b in it.items() if a != "item_hash"})
        out.append(it)
    return out


# ----------------------------------------------------------------------------- rendering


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


def unit_prompts(it: dict) -> list[tuple[PType, list[dict[str, str]]]]:
    return [(pt, messages(it, pt)) for pt in prompt_types("evaluation" if it["partition"] == "smoke" else it["partition"])]


def unit_hash(it: dict) -> str:
    h = hashlib.sha256()
    for pt, m in unit_prompts(it):
        h.update(pt.key.encode())
        h.update(json.dumps(m, sort_keys=True).encode())
    return h.hexdigest()


def write_items(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for part in N_ITEMS:
        its = items_for(part)
        text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in its)
        (out / f"items_{part}.jsonl").write_text(text)
        rec[part] = {"file": f"items_{part}.jsonl", "n": len(its), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "prompts_per_item": len(unit_prompts(its[0])), "prompt_sha256": _hash([unit_hash(t) for t in its])}
    return rec


def load_items(path: Path, sha: str) -> list[dict]:
    text = path.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != sha:
        raise SystemExit(f"{path}: sha256 is not {sha}")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.build")
    ap.add_argument("--out", required=True)
    print(json.dumps(write_items(Path(ap.parse_args(argv).out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
