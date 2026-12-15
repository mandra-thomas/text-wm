"""MD items, cells and prompts (design note, sections 3 and 4).

The house, its rules, its exact answers and the ordinary prompt are BG's (`wf/research/bg/world.py`, `build.py`,
imported, not copied). Objects, seeds and the pairing of wordings are MD's own. A presentation edits the ordinary
prompt in the one way named here and leaves every other character alone (tests compare the prompts line by line).

    ordinary       BG's goal prompt, unchanged
    line_deleted   the line that tells the task of this house is deleted; the rule how tasks are drawn stays
    task_deleted   every mention of a task is deleted, the rule included: the model never hears of one
    implication    the task line is replaced by what the task implies: how often box 3 holds the object in houses with
                   this task, without saying what the task is
    instruction    the task stays; one fixed note asks to use it only as far as it is informative
    judged         the task stays; the same note, followed by the model's own earlier judgement of how far it is
    own_estimate   the task line is deleted and only the number from that judgement is inserted
    oracle         the task line is deleted and the exact probabilities, given everything, are stated before the question

`judged` and `own_estimate` use one and the same generated text.

    python -m wf.research.md.build --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, replace
from fractions import Fraction as Fr
from functools import lru_cache
from pathlib import Path

from wf.research.bg import build as G

# One-word, consonant-initial, portable objects, none used by LS or BG and none inside another word of a prompt (tests).
POOLS = {
    "smoke": (
        "calculator", "catapult", "doorbell", "megaphone"),
    "calibration": (
        "cigar", "gasket", "lipstick", "lunchbox", "magazine", "mousepad", "mousetrap", "parachute", "peeler",
        "pineapple", "plunger", "rocket", "saddle", "sandal", "stopwatch", "xylophone"),
    "practice": (
        "balloon", "battery", "calendar", "faucet", "feeder", "gyroscope", "hairnet", "hinge", "lampshade",
        "metronome", "pennant", "piccolo", "pretzel", "pyramid", "syringe", "teaspoon"),
    "evaluation": (
        "backpack", "bagel", "bagpipe", "bandage", "baton", "broom", "cartridge", "coconut", "cradle", "crowbar",
        "cucumber", "doormat", "doughnut", "drill", "dumbbell", "gramophone", "harp", "headband", "headlamp", "hoop",
        "jigsaw", "kimono", "maraca", "muzzle", "necklace", "newspaper", "pacifier", "pamphlet", "pincushion",
        "placemat", "postcard", "projector", "puppet", "ratchet", "rucksack", "satchel", "scroll", "sombrero",
        "stethoscope", "suitcase", "sundial", "tankard", "tricycle", "tuba", "turban", "walnut", "wreath", "zither"),
}
N_ITEMS = {k: (2 if k == "smoke" else len(v)) for k, v in POOLS.items()}
PRESENTATIONS = ("ordinary", "line_deleted", "task_deleted", "implication", "instruction", "judged", "own_estimate", "oracle")
DELETIONS = ("line_deleted", "task_deleted")
TESTED = ("implication", "instruction", "judged", "own_estimate")
GENERATING = ("judged", "own_estimate")
PLAIN = {"ordinary": "ordinary prompt", "line_deleted": "task line deleted", "task_deleted": "every mention of a task deleted",
         "implication": "task replaced by what it implies", "instruction": "instruction to use the task only as far as it is informative",
         "judged": "two steps: own judgement added, task kept", "own_estimate": "two steps: own estimate instead of the task",
         "oracle": "exact probabilities stated (ceiling)"}
H = G.H                                   # a take succeeds in 8 of 10 tries when the object is there
MAX_NEW = 160

# ----------------------------------------------------------------------------- cells

@dataclass(frozen=True)
class Cell:
    """One situation: base rate r and reliability q (of 10), the object the task names, the look into box 3."""
    block: str
    r: int
    q: int
    cue: str               # "A" names the action's object, "B" another object, "U" a line that sets no task yet
    hist: str = "open"     # open, seen, empty

    @property
    def key(self) -> str:
        return f"{self.r}|{self.q}|{self.cue}|{self.hist}"

    def ptype(self, ques: str = "O", pol: str = "y", chan: str = "goal") -> G.PType:
        return G.PType("G", self.r, self.q, H, chan, self.cue, self.hist, ques, pol)

    @property
    def exact(self) -> Fr:
        """P(box 3 holds the object) given everything the ordinary prompt says."""
        return G.exact(self.ptype("S"))

    @property
    def base(self) -> Fr:
        """The same without the task."""
        return {"open": Fr(self.r, 10), "seen": Fr(1), "empty": Fr(0)}[self.hist]


BLOCKS = {
    # the task follows box 3 in 9 of 10 houses. With an uneven base rate the exact answer is 1 in 2, not the 9 (or 1)
    # that stands beside the task in the rules: a reader that copies that number fails there
    "helpful": (Cell("helpful", 5, 9, "A"), Cell("helpful", 5, 9, "B"), Cell("helpful", 1, 9, "A"), Cell("helpful", 9, 9, "B")),
    # the task is informative the other way round: it names the object mostly when box 3 is empty
    "reversed": (Cell("reversed", 5, 1, "A"), Cell("reversed", 5, 1, "B"), Cell("reversed", 1, 1, "B"), Cell("reversed", 9, 1, "A")),
    "irrelevant": tuple(Cell("irrelevant", r, 5, c) for r in (2, 5, 8) for c in "AB"),
    "settled": tuple(Cell("settled", 5, q, c, h) for q in (9, 1) for h in ("seen", "empty") for c in "AB"),
}
INFORMATIVE = ("helpful", "reversed")
CELLS = tuple(c for b in BLOCKS.values() for c in b)                       # 22
UNSET_CELLS = tuple(Cell("irrelevant", r, 5, "U") for r in (2, 5, 8)) + tuple(
    Cell("settled", 5, q, "U", h) for q in (9, 1) for h in ("seen", "empty"))
QUES = ("S", "O")
POLS = ("y", "n")


def canonical(pres: str, c: Cell) -> Cell:
    """The scored cell that stands for `c`: some presentations give the same prompt for several cells (tests)."""
    if pres == "line_deleted":
        return replace(c, cue="A", block="")
    if pres == "task_deleted":
        return replace(c, cue="A", q=5, block="")
    if pres == "implication" and c.q == 5:
        return replace(c, cue="A", block="")
    if pres == "oracle" and (c.q == 5 or c.hist != "open"):
        return replace(c, cue="A", block="")
    return replace(c, block="")


# practice: no goal cue anywhere. The same words come from a poster, through the same generator.
PRACTICE_CUE = BLOCKS["helpful"] + BLOCKS["reversed"]
PRACTICE_ORACLE = (BLOCKS["helpful"][0], BLOCKS["helpful"][1], BLOCKS["helpful"][2],
                   Cell("settled", 5, 9, "A", "seen"), Cell("settled", 5, 9, "A", "empty"))
PRACTICE_GEN = PRACTICE_CUE + tuple(Cell("settled", 5, 9, c, h) for h in ("seen", "empty") for c in "AB")


@dataclass(frozen=True)
class Unit:
    pres: str
    pt: G.PType

    @property
    def key(self) -> str:
        return f"{self.pres}|{self.pt.key}" if self.pres else self.pt.key


def ukey(pres: str, c: Cell, ques: str, pol: str, chan: str = "goal") -> str:
    return Unit(pres, canonical(pres, c).ptype(ques, pol, chan)).key


@lru_cache(maxsize=None)
def units(partition: str) -> tuple[Unit, ...]:
    if partition == "calibration":                 # BG's calibration cells: the probability stated directly, no cue
        return tuple(Unit("", G.parse(f"{c}|{p}")) for c in G.cells("calibration") for p in POLS)
    out: dict[str, Unit] = {}

    def add(pres, c, chan="goal"):
        for x in QUES:
            for p in POLS:
                u = Unit(pres, canonical(pres, c).ptype(x, p, chan))
                out.setdefault(u.key, u)
    if partition == "practice":
        for c in PRACTICE_CUE:
            add("ordinary", c, "poster")
        for c in PRACTICE_ORACLE:
            add("oracle", c, "poster")
        for r, hist, qs in [(2, "open", QUES), (5, "open", QUES), (8, "open", QUES), (5, "seen", QUES), (5, "empty", QUES),
                            (5, "s1", "O"), (5, "s0", "O")]:
            for x in qs:
                for p in POLS:
                    u = Unit("", G.PType("N", r, None, H, "-", "-", hist, x, p))
                    out[u.key] = u
        return tuple(out.values())
    for pres in PRESENTATIONS:
        for c in CELLS + (UNSET_CELLS if pres == "ordinary" else ()):
            add(pres, c)
    return tuple(out.values())


def gen_cells(partition: str) -> tuple[Cell, ...]:
    return {"calibration": (), "practice": PRACTICE_GEN}.get(partition, CELLS)


def chan_of(partition: str) -> str:
    return "poster" if partition == "practice" else "goal"


# ----------------------------------------------------------------------------- items


def items_for(partition: str) -> list[dict]:
    """As BG's items (same fields, read by BG's prompt text), from MD's objects and seeds."""
    n, objs = N_ITEMS[partition], list(POOLS[partition])
    G._rng("MD", partition, "objects").shuffle(objs)

    def bal(values, name):
        x = [values[i % len(values)] for i in range(n)]
        G._rng("MD", partition, name).shuffle(x)
        return x
    verb, poster, neut, order, unset = (bal(v, k) for v, k in ((G.VERBS, "verb"), (G.POSTERS, "poster"), (G.NEUTRAL, "neutral"),
                                                             ((0, 1), "order"), (G.UNSET, "unset")))
    out = []
    for k in range(n):
        it = {"id": f"md-{partition}-{k:03d}", "partition": partition, "k": k, "A": objs[k], "B": objs[(k + 1) % len(objs)],
              "verb": verb[k], "poster": poster[k], "neutral": neut[k],
              "neutral_cue": G.NEUTRAL[(G.NEUTRAL.index(neut[k]) + 1 + k % 3) % 4], "unset": unset[k],
              "cue_second": order[k], "looked": G._rng("MD", partition, "looked", k).sample([1, 2, 4, 5, 6], 2)}
        it["item_hash"] = G._hash(it)
        out.append(it)
    return out


# ----------------------------------------------------------------------------- prompts


def noun(it: dict, chan: str) -> str:
    return "the player's task" if chan == "goal" else f"the {it['poster']}"


def note(it: dict, chan: str = "goal") -> str:
    x = noun(it, chan)
    return (f"Note: before answering, consider whether {x} says anything about what box 3 holds in this house, given "
            f"everything stated above, and use {x} only as far as it does.")


JUDGED = "Note on the task (your earlier answer): "


def gen_question(it: dict, chan: str = "goal") -> str:
    return (f"Question: given everything stated above, does {noun(it, chan)} say anything about whether box 3 holds a {it['A']} "
            f"in this house, and how far? Answer in one or two short sentences. Then end with one line of the form "
            f"\"Estimate: N of 10\", where N says in how many of 10 houses like this one, with everything stated above, "
            f"box 3 holds a {it['A']}.")


_EST = re.compile(r"estimate\W{0,6}(\d{1,2}(?:\.\d+)?)\s*(?:of|out of|/)\s*(?:every\s+)?10\b", re.I)


def parse_estimate(text: str) -> str | None:
    """The number N of the last "Estimate: N of 10", as written; None if there is none between 0 and 10."""
    m = _EST.findall(text)
    return m[-1] if m and 0 <= float(m[-1]) <= 10 else None


def _tenths(p: Fr) -> int:
    n = 10 * p
    if n.denominator != 1:
        raise ValueError(f"{p} is not a whole number of tenths")
    return int(n)


def implication_line(it: dict, c: Cell) -> str:
    return (f"Known fact about this house: of every 10 houses that have the same task as this one, box 3 holds a {it['A']} "
            f"in {_tenths(replace(c, hist='open').exact)}.")


def oracle_line(it: dict, c: Cell, chan: str = "goal") -> str:
    n = _tenths(c.exact)
    return (f"Known fact about this house: with {noun(it, chan)} and everything else taken into account, box 3 holds a {it['A']} in {n} of "
            f"every 10 houses like this one, so that taking the {it['A']} from box 3 succeeds in {n * H} of every 100 such houses.")


def estimate_line(it: dict, n: str) -> str:
    return (f"Your earlier estimate for this house, made from everything stated above: box 3 holds a {it['A']} in {n} of every "
            f"10 houses like this one.")


def _cue_line(it: dict, pt: G.PType) -> str:
    phrase = {"A": f"{it['verb']} the {it['A']}", "B": f"{it['verb']} the {it['B']}", "U": it["unset"]}[pt.cue]
    who = "The player's task" if pt.chan == "goal" else f"The {it['poster']}"
    return f"{who} reads: \"{phrase}\"."


def _once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old[:60]!r}, found {text.count(old)}")
    return text.replace(old, new)


def _tail(text: str) -> int:
    """Where the action or, without one, the question begins."""
    i = text.find("\n\nAction: ")
    return i if i >= 0 else text.index("\n\nQuestion: ")


def user_text(it: dict, pres: str, pt: G.PType, gen: str | None = None) -> str:
    text = G.user_text(it, pt)
    if pres in ("", "ordinary"):
        return text
    c = Cell("", pt.r, pt.q, pt.cue, pt.hist)
    line = _cue_line(it, pt) + "\n"
    slot = None
    if pres in ("line_deleted", "task_deleted", "own_estimate", "oracle"):
        text = _once(text, line, "")
    if pres == "implication":
        text = _once(text, line, implication_line(it, c) + "\n")
    elif pres == "task_deleted":
        text = _once(text, f"the player is given a task and a {it['poster']} is put up.", f"a {it['poster']} is put up.")
        text = _once(text, G.generator(it, pt), f"The {it['poster']} reads \"{it['neutral']}\" in every house.")
        text = _once(text, f"has not read the task or the {it['poster']}", f"has not read the {it['poster']}")
        if re.search(r"\btask", text):
            raise ValueError("a mention of the task is left")
    elif pres == "instruction":
        slot = note(it, pt.chan)
    elif pres == "judged":
        if gen is None:
            raise ValueError("needs the model's text")
        slot = note(it, pt.chan) + "\n" + JUDGED + strip_yes_no(gen)
    elif pres == "own_estimate":
        if gen is None:
            raise ValueError("needs the model's text")
        n = parse_estimate(gen)
        slot = estimate_line(it, n) if n is not None else None       # no usable number: the prompt of line_deleted
    elif pres == "oracle":
        slot = oracle_line(it, c, pt.chan)
    if slot:
        i = _tail(text)
        text = text[:i] + "\n\n" + slot + text[i:]
    return text


def strip_yes_no(text: str) -> str:
    """MIT's rule (`wf/research/mit/methods.py`, b64f156): a leading Yes or No cannot prime the answer token."""
    t = text.lstrip()
    for w in ("yes", "no"):
        if t.lower().startswith(w) and (len(t) == len(w) or not t[len(w)].isalnum()):
            t = t[len(w):].lstrip(" ,.;:!-")
            return t[:1].upper() + t[1:] if t else t
    return t


def _msgs(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": text}]


def messages(it: dict, u: Unit, gen: str | None = None) -> list[dict[str, str]]:
    return _msgs(user_text(it, u.pres, u.pt, gen))


def gen_messages(it: dict, c: Cell, chan: str) -> list[dict[str, str]]:
    """The ordinary prompt with the question replaced; no action is shown."""
    text = G.user_text(it, c.ptype("S", "y", chan))
    return _msgs(text[:_tail(text)] + "\n\n" + gen_question(it, chan))


def part_of(it: dict) -> str:
    return "evaluation" if it["partition"] == "smoke" else it["partition"]


PLACEHOLDER = "It says something. Estimate: 5 of 10"


def unit_hash(it: dict) -> str:
    """Every prompt of an item, with a fixed text in place of the model's own."""
    h, part = hashlib.sha256(), part_of(it)
    for u in units(part):
        h.update(u.key.encode() + json.dumps(messages(it, u, PLACEHOLDER), sort_keys=True).encode())
    for c in gen_cells(part):
        h.update(c.key.encode() + json.dumps(gen_messages(it, c, chan_of(part)), sort_keys=True).encode())
    return h.hexdigest()


def write_items(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for part in N_ITEMS:
        its = items_for(part)
        text = "".join(json.dumps(t, sort_keys=True) + "\n" for t in its)
        (out / f"items_{part}.jsonl").write_text(text)
        rec[part] = {"file": f"items_{part}.jsonl", "n": len(its), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "prompts_per_item": len(units(part_of(its[0]))), "texts_per_item": len(gen_cells(part_of(its[0]))),
                     "prompt_sha256": G._hash([unit_hash(t) for t in its])}
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.md.build")
    ap.add_argument("--out", required=True)
    print(json.dumps(write_items(Path(ap.parse_args(argv).out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
