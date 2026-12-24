# Extracted from project sources. See upstream.json for revisions and scope.
"""MD calibration, poster and stated-posterior rendering only."""
from __future__ import annotations
from dataclasses import dataclass, replace
from fractions import Fraction as Fr
from functools import lru_cache
from . import _bg as G

POOLS = {
    "smoke": (
        "calculator", "catapult", "doorbell", "megaphone"),
    "calibration": (
        "cigar", "gasket", "lipstick", "lunchbox", "magazine", "mousepad", "mousetrap", "parachute", "peeler",
        "pineapple", "plunger", "rocket", "saddle", "sandal", "stopwatch", "xylophone"),
    "practice": (
        "balloon", "battery", "calendar", "faucet", "feeder", "gyroscope", "hairnet", "hinge", "lampshade",
        "metronome", "pennant", "piccolo", "pretzel", "pyramid", "syringe", "teaspoon"),
}
POOLS["practice"] += tuple((
    "bottle buckle candle carton chessboard chisel comb compass cork cushion dart diary flag flask flute "
    "funnel glove hammer hanger helmet hook jar kettle ladle lantern marker mug needle pencil pillow plate purse"
).split())
N_ITEMS = {k: (2 if k == "smoke" else len(v)) for k, v in POOLS.items()}
H = G.H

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
    raise ValueError("practice or calibration only")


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


def _tenths(p: Fr) -> int:
    n = 10 * p
    if n.denominator != 1:
        raise ValueError(f"{p} is not a whole number of tenths")
    return int(n)


def oracle_line(it: dict, c: Cell, chan: str = "goal") -> str:
    n = _tenths(c.exact)
    return (f"Known fact about this house: with {noun(it, chan)} and everything else taken into account, box 3 holds a {it['A']} in {n} of "
            f"every 10 houses like this one, so that taking the {it['A']} from box 3 succeeds in {n * H} of every 100 such houses.")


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


def messages(it: dict, u: Unit) -> list[dict[str, str]]:
    if u.pt.chan == "goal" or u.pres not in ("", "ordinary", "oracle"):
        raise ValueError("ineligible cue")
    text = G.user_text(it, u.pt)
    if u.pres == "oracle":
        pt = u.pt
        text = _once(text, _cue_line(it, pt) + "\n", "")
        c = Cell("", pt.r, pt.q, pt.cue, pt.hist)
        i = _tail(text)
        text = text[:i] + "\n\n" + oracle_line(it, c, pt.chan) + text[i:]
    return [{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": text}]
