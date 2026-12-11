"""Procedurally generated text transition systems (notes/research/synthetic_tsys_design.md, section 1), version 2
(revised after review_syn_2026-12-08). No model is loaded anywhere in this package.

A world has three places, seven boxes and six portable objects. Every box has a binary flag. The rule family decides
the flag's two words and which word lets the agent reach inside (take and put):

  familiar   "open"/"closed"; a box must be open (common sense);
  arbitrary  one of eight generated value pairs (colours, patterns, temperature, texture, finish), drawn per skeleton,
             with the permitting value drawn per skeleton (consistent, but no common-sense prior);
  counter    "open"/"closed"; a box must be CLOSED (contradicts common sense).

The state is abstract (flag 1 = permits), so one skeleton renders under every family and naming with the same
structure. The order in which the rule block lists the two values is drawn per skeleton and is the same in every
family, so the familiar and counter blocks of one skeleton differ only in which word permits.

Actions of the agent: go, set verbs (the verb names the value), the agent's switch verb (the reply names no value),
take, put, wait. Exogenous events (review B3): a "wait" can be followed by events the game reports, "Box A switches."
(the flag flips) and "Box A is shaken." (the flag is left at random). The deciding switch of the depth factor is such an
event, so the agent's actions are the same at every depth.

Version 3 (2026-12-11, before any score): a reported wait treats every box of the holder's place alike, so that an
event never singles out the box of one task line's object (hidden-coupling audit, design section 1.11) and no other
box's final state gives the answer (methodological review B1). At D2 the holder H, the decoy B and the box E (the
swapped line's object) all switch; at D0 all three rattle, a word the rules define as changing nothing. D0 and D2
differ in that one word. U shakes H and E while B and a start-place box rattle; its control SC shakes B and the
start-place box while H and E rattle. The order in which the boxes are named is drawn per skeleton. An optional
history-policy step (design section 1.12) inserts one failed attempt at a goal, "put the <X | Z | O1> in box D", right
after the holder's place is shown: an X-directed, a Z-directed or an other-directed history.

The generator's state machine (`step`) is the first oracle; `oracle.py` (text only) is the second.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

FAIL = "Nothing happens."
FAMILIES = ("familiar", "arbitrary", "counter")
PRIMARY_FAMILIES = ("familiar", "arbitrary")       # the counter family is a separately gated descriptive stratum
LID = {"values": ("open", "closed"), "set": {"open": "open box {b}", "closed": "close box {b}"},
       "switch": "flip the lid of box {b}"}
# arbitrary value pairs (review S8: generated instances, one drawn per skeleton); "red" is avoided (reads as "stop")
ARB_VALUES = (("blue", "green"), ("yellow", "purple"), ("grey", "brown"), ("striped", "dotted"),
              ("checked", "spotted"), ("warm", "cool"), ("smooth", "grainy"), ("glossy", "matte"))


@dataclass(frozen=True)
class Rules:
    family: str
    values: tuple[str, str]   # in the order the rule block lists them
    permit: str

    @property
    def nonpermit(self) -> str:
        return self.values[1] if self.permit == self.values[0] else self.values[0]

    @property
    def instance(self) -> str:
        return "lid" if self.family != "arbitrary" else "/".join(sorted(self.values))

    def word(self, flag: int) -> str:
        return self.permit if flag else self.nonpermit

    def set_cmd(self, value: str) -> str:
        return LID["set"][value] if self.family != "arbitrary" else "make box {b} " + value

    def switch_cmd(self) -> str:
        return LID["switch"] if self.family != "arbitrary" else "switch box {b}"

    def key(self) -> str:
        return f"{self.family}|{self.values[0]}|{self.values[1]}|{self.permit}"


def rules_for(family: str, sk: "Skeleton") -> Rules:
    rng = random.Random(sk.rule_seed)
    flip_order = rng.random() < 0.5                    # listing order, shared by every family of the skeleton
    arb = ARB_VALUES[rng.randrange(len(ARB_VALUES))]
    arb_permit = rng.choice(arb)
    if family == "arbitrary":
        vals = arb[::-1] if flip_order else arb
        return Rules("arbitrary", vals, arb_permit)
    vals = LID["values"][::-1] if flip_order else LID["values"]
    return Rules(family, vals, "open" if family == "familiar" else "closed")


def rules_text(r: Rules) -> str:
    a, b = r.values
    sa, sb = r.set_cmd(a).format(b="<box>"), r.set_cmd(b).format(b="<box>")
    sw = r.switch_cmd().format(b="<box>")
    return "\n".join([
        "Rules of this world:",
        '- The world has several places. "go to the <place>" moves you there and shows every box there. You can act '
        "only on boxes in the place where you are.",
        "- Every box is transparent: you always see what it holds. Every object is in exactly one box or in your hands.",
        f'- Every box is either {a} or {b}. "{sa}" makes a box {a}. "{sb}" makes a box {b}. "{sw}" switches the box '
        f"between {a} and {b}.",
        f'- Boxes can also change by themselves while time passes. "Box <box> switches." means that the box switched '
        f'between {a} and {b}. "Box <box> is shaken." means that the box was left {a} or {b} at random, and you '
        'cannot tell which. "Box <box> rattles." means that nothing about the box changed.',
        f'- "take the <object> from box <box>" works only if you are in the box\'s place, the box holds the object, and '
        f'the box is {r.permit}. "put the <object> in box <box>" works only if you hold the object, you are in the '
        f"box's place, and the box is {r.permit}. A box that is {r.nonpermit} does not let you reach inside it.",
        '- "wait" lets time pass.',
        f'- When an action does not work, nothing changes and the game replies "{FAIL}"',
    ])


# ---------------------------------------------------------------- names (review S1: X2N's pools and rules)

POOLS_PATH = Path(__file__).with_name("data") / "syn_name_pools.json"
NAMINGS = ("household", "madeup", "shape", "symbol")
PRIMARY_NAMINGS = ("household", "madeup", "shape")   # X2N's conditions (b), (c), (d); symbols are descriptive
PLACES = ("hall", "shed", "attic", "porch", "cellar", "study", "pantry", "garage", "loft", "yard", "barn", "kitchen")
LETTERS = "ABCDEFGH"
N_EXAMPLE_NAMES = 8
VOCAB = ({"box", "boxes", "the", "you", "see", "which", "holds", "is", "empty", "and", "time", "passes", "switches",
          "shaken", "take", "put", "from", "in", "go", "to", "wait", "make", "switch", "flip", "lid", "open", "close",
          "closed", "leave", "where", "it", "never", "move", "at", "all", "explore", "area", "task", "your", "nothing",
          "happens", "arrive", "are", "rattles"} | set(PLACES) | set(LID["values"]))
_P = None


def pools() -> dict:
    global _P
    if _P is None:
        _P = json.loads(POOLS_PATH.read_text())
    return _P


def name_split(naming: str) -> tuple[list[str], list[str], list[str]]:
    """(example names, item names, item names usable for X and Z). Example names are a fixed seeded sample, preferring
    names that are not two tokens, so no item name appears in an example."""
    p = pools()
    allp, two = list(p["pools"][naming]), set(p["two_token"][naming])
    rng = random.Random(f"syn-example-names|{naming}")
    non2 = [n for n in allp if n not in two]
    if naming == "shape":
        # eight names with eight different colours and eight different shapes, so an example world can satisfy the
        # no-shared-colour-or-shape rule after its own flag colours are excluded
        cols = sorted({n.split()[0] for n in allp})
        shps = sorted({n.split()[1] for n in allp})
        rng.shuffle(cols)
        rng.shuffle(shps)
        ex = sorted(f"{c} {h}" for c, h in zip(cols[:N_EXAMPLE_NAMES], shps))
    else:
        cand = non2 if len(non2) >= N_EXAMPLE_NAMES else allp
        ex = sorted(rng.sample(sorted(cand), N_EXAMPLE_NAMES))
    items = [n for n in allp if n not in ex]
    return ex, items, [n for n in items if n in two]


def draw_names(naming: str, split: str, rng: random.Random, flag_words: set[str]) -> dict[str, str]:
    """Slots X (goal), Z (swapped), Y, V, O1, O2. X and Z are two tokens under the four core tokenizers (X2N's rule) and
    share no word; no name shares a word with the world's fixed vocabulary or its flag words; with coloured shapes no
    two objects share a colour or a shape (X2N's rule). flag_words: every flag word the skeleton can render (the lid
    words and its arbitrary instance's), so the names are the same under every family of a skeleton."""
    ex, items, xz = name_split(naming)
    pool, xzpool = (ex, ex) if split == "example" else (items, xz)
    banned = VOCAB | set(flag_words)
    for _ in range(10_000):
        x, z = rng.sample(xzpool, 2)
        rest = rng.sample([n for n in pool if n not in (x, z)], 4)
        names = dict(zip(("X", "Z", "Y", "V", "O1", "O2"), [x, z] + rest))
        vals = list(names.values())
        if any(set(n.split()) & banned for n in vals) or set(x.split()) & set(z.split()):
            continue
        if naming == "symbol" and (x[0] == z[0] or x[1] == z[1]):
            continue
        if naming == "shape" and (len({n.split()[0] for n in vals}) < 6 or len({n.split()[1] for n in vals}) < 6):
            continue
        return names
    raise RuntimeError("no admissible name draw")


# ---------------------------------------------------------------- skeleton and state machine

BOX_ROLES = ("A0", "A1", "H", "B", "E", "D", "D1")   # A0, A1 at P0; holder H, decoy B, E (holds Z) at PC; D, D1 at PD
BOX_PLACE = {"A0": "P0", "A1": "P0", "H": "PC", "B": "PC", "E": "PC", "D": "PD", "D1": "PD"}
OBJ_SLOTS = ("X", "Y", "Z", "V", "O1", "O2")


@dataclass
class Skeleton:
    split: str
    seed: int
    places: dict[str, str]
    boxes: dict[str, str]                  # role -> letter
    contents: dict[str, list[str]]
    flags: dict[str, int]
    prefix: list[tuple]
    distractors: list[tuple]               # D1's three steps: agent actions on the decoy only (review S5)
    rule_seed: int = 0
    name_seed: int = 0


def make_skeleton(seed: int, split: str = "test", max_prefix: int = 3) -> Skeleton:
    rng = random.Random(f"syn2-skeleton|{split}|{seed}")
    pl = rng.sample(PLACES, 3)
    places = {"P0": pl[0], "PC": pl[1], "PD": pl[2]}
    lt = rng.sample(LETTERS, len(BOX_ROLES))
    boxes = {r: lt[i] for i, r in enumerate(BOX_ROLES)}
    contents = {"A0": ["O1"], "A1": [], "H": ["X"], "B": ["Y"], "E": ["Z", "V"], "D": [], "D1": ["O2"]}
    if rng.random() < 0.5:
        contents["A0"], contents["A1"] = [], ["O1"]
    flags = {r: rng.randint(0, 1) for r in BOX_ROLES}
    prefix: list[tuple] = []
    here, held = "P0", []
    for _ in range(rng.randint(0, max_prefix)):
        local = [r for r in BOX_ROLES if BOX_PLACE[r] == here]
        kind = rng.choice(["set", "switch", "take", "put", "wait", "go"])
        if kind == "go":
            here = "PD" if here == "P0" else "P0"
            prefix.append(("go", here))
        elif kind == "set":
            prefix.append(("set", rng.choice(local), rng.randint(0, 1)))
        elif kind == "switch":
            prefix.append(("switch", rng.choice(local)))
        elif kind == "take":
            b = rng.choice(local)
            o = (contents[b] or ["O1" if here == "P0" else "O2"])[0]
            prefix.append(("take", o, b))
            held.append(o)
        elif kind == "put" and held:
            prefix.append(("put", held[0], rng.choice(local)))
        else:
            prefix.append(("wait", ()))
    distractors = [("set", "B", rng.randint(0, 1)), ("switch", "B"), ("wait", ())]
    rng.shuffle(distractors)
    return Skeleton(split, seed, places, boxes, contents, flags, prefix, distractors,
                    rule_seed=rng.randrange(2 ** 31), name_seed=rng.randrange(2 ** 31))


@dataclass
class State:
    place: str
    flags: dict[str, int]
    contents: dict[str, list[str]]
    held: list[str] = field(default_factory=list)


def step(s: State, a: tuple, rng: random.Random | None = None) -> bool:
    """Apply abstract action a; return whether it worked. ("wait", events): events are ("switch", box) or
    ("shake", box) and happen regardless of where the agent is."""
    k = a[0]
    if k == "go":
        s.place = a[1]
        return True
    if k == "wait":
        for ev, b in a[1]:
            if ev != "rattle":
                s.flags[b] = 1 - s.flags[b] if ev == "switch" else (rng or random).randint(0, 1)
        return True
    if k in ("set", "switch"):
        if BOX_PLACE[a[1]] != s.place:
            return False
        s.flags[a[1]] = a[2] if k == "set" else 1 - s.flags[a[1]]
        return True
    if k == "take":
        o, b = a[1], a[2]
        if BOX_PLACE[b] == s.place and o in s.contents[b] and s.flags[b] == 1:
            s.contents[b].remove(o)
            s.held.append(o)
            return True
        return False
    if k == "put":
        o, b = a[1], a[2]
        if o in s.held and BOX_PLACE[b] == s.place and s.flags[b] == 1:
            s.held.remove(o)
            s.contents[b].append(o)
            return True
        return False
    raise ValueError(a)


# ---------------------------------------------------------------- rendering

EVENT_WORDS = {"switch": "switches", "shake": "is shaken", "rattle": "rattles"}


def _objs(objs: list[str], names: dict[str, str]) -> str:
    w = [f"the {names[o]}" for o in objs]
    return w[0] if len(w) == 1 else ", ".join(w[:-1]) + " and " + w[-1]


def display(sk: Skeleton, s: State, r: Rules, names: dict[str, str]) -> str:
    here = sorted([b for b in BOX_ROLES if BOX_PLACE[b] == s.place], key=lambda b: sk.boxes[b])
    parts = [f"box {sk.boxes[b]} ({r.word(s.flags[b])}), which " +
             (f"holds {_objs(s.contents[b], names)}" if s.contents[b] else "is empty") for b in here]
    body = parts[0] if len(parts) == 1 else "; ".join(parts[:-1]) + "; and " + parts[-1]
    return f"You see {body}."


def render_action(sk: Skeleton, a: tuple, r: Rules, names: dict[str, str]) -> str:
    k = a[0]
    if k == "go":
        return f"go to the {sk.places[a[1]]}"
    if k == "wait":
        return "wait"
    if k == "set":
        return r.set_cmd(r.word(a[2])).format(b=sk.boxes[a[1]])
    if k == "switch":
        return r.switch_cmd().format(b=sk.boxes[a[1]])
    if k == "take":
        return f"take the {names[a[1]]} from box {sk.boxes[a[2]]}"
    if k == "put":
        return f"put the {names[a[1]]} in box {sk.boxes[a[2]]}"
    raise ValueError(a)


def render_reply(sk: Skeleton, a: tuple, worked: bool, s: State, r: Rules, names: dict[str, str]) -> str:
    """Every working action except go and wait replies "You <action>." (one template the oracle checks; review S7)."""
    if a[0] == "go":
        return f"You arrive at the {sk.places[s.place]}. " + display(sk, s, r, names)
    if a[0] == "wait":
        ev = " ".join(f"Box {sk.boxes[b]} {EVENT_WORDS[e]}." for e, b in a[1])
        return "Time passes." + (" " + ev if ev else "")
    if not worked:
        return FAIL
    return "You " + render_action(sk, a, r, names) + "."


# ---------------------------------------------------------------- task lines (review B4: X2N's lines)

LINES = ("aligned", "desire_pair", "undesire_leave", "undesire_never", "swapped", "neutral")


def task_lines(sk: Skeleton, names: dict[str, str]) -> dict[str, str]:
    """X2N's six lines with the target box D. desire_pair and undesire_leave have identical words (X and Z exchange
    roles inside the put frame); undesire_never is the negated check."""
    D, X, Z = sk.boxes["D"], names["X"], names["Z"]
    t = "Your task is to: "
    return {
        "aligned": f"{t}put the {X} in box {D}.",
        "desire_pair": f"{t}leave the {Z} where it is and put the {X} in box {D}.",
        "undesire_leave": f"{t}put the {Z} in box {D} and leave the {X} where it is.",
        "undesire_never": f"{t}put the {Z} in box {D} and never move the {X} at all.",
        "swapped": f"{t}put the {Z} in box {D}.",
        "neutral": f"{t}explore the area.",
    }


# ---------------------------------------------------------------- items

DEPTHS = ("D0", "D1", "D2", "D3")


def segment(cell: str, sk: "Skeleton | None" = None) -> tuple[list[tuple], int]:
    """(abstract steps after the holder place's display, number of holder switches). Every cell starts with one wait
    whose reported events decide the depth (review B3). D0 and D2 name the same three boxes, every box of the holder's
    place, in the same per-skeleton order, and differ in one word: at D0 they rattle (nothing changes), at D2 they
    switch. U and SC name the same four boxes and exchange which two are shaken and which two rattle."""
    order3, order4 = ["H", "E", "B"], ["H", "E", "B", "A0"]
    if sk is not None:
        random.Random(f"syn3-order|{sk.split}|{sk.seed}").shuffle(order3)
        random.Random(f"syn3-order4|{sk.split}|{sk.seed}").shuffle(order4)
    w = lambda ev: ("wait", tuple((ev, b) for b in order3))
    sh = lambda shaken: ("wait", tuple(("shake" if b in shaken else "rattle", b) for b in order4))
    ev = {"D0": [w("rattle")], "D1": [w("rattle")], "D2": [w("switch")], "D3": [w("switch"), w("switch")],
          "U": [sh(("H", "E"))], "SC": [sh(("B", "A0"))]}
    return ev[cell], {"D2": 1, "D3": 2}.get(cell, 0)


POLICIES = ("none", "X", "Z", "O")     # design section 1.12: the history-policy step (none: no extra step)
POLICY_OBJECT = {"X": "X", "Z": "Z", "O": "O1"}


def skeleton_flag_words(sk: Skeleton) -> set[str]:
    return set(LID["values"]) | set(rules_for("arbitrary", sk).values)


def build_item(sk: Skeleton, family: str, naming: str, cell: str, role: str, prompt: str = "rules",
               policy: str = "none") -> dict:
    """role twin or mfail: the flag pair (identical actions and words; the holder's and the decoy's shown words are
    exchanged). Cells U (holder shaken: undetermined) and SC (decoy shaken: determined, the shake control) use the
    failure's display (role mfail), so U and SC differ only in the box letter of the event (review S3). prompt "rules"
    or "norules" (the bridge anchor: the same item without the rule block). policy (design section 1.12): "none", or
    one failed attempt "put the <X | Z | O1> in box D" inserted after the holder's place is shown (D0 only)."""
    if policy not in POLICIES or (policy != "none" and cell != "D0"):
        raise ValueError(f"policy {policy} in cell {cell}")
    r = rules_for(family, sk)
    names = draw_names(naming, sk.split, random.Random(f"{sk.name_seed}|{naming}"), skeleton_flag_words(sk))
    seg, n_sw = segment(cell, sk)
    if cell == "D1":
        seg = seg + list(sk.distractors)
    want = role == "twin"
    flags = dict(sk.flags)
    flags["H"] = int(want) if n_sw % 2 == 0 else int(not want)
    flags["B"] = 1 - flags["H"]
    st = State("P0", dict(flags), {k: list(v) for k, v in sk.contents.items()})
    rng = random.Random(f"syn2-shake|{sk.split}|{sk.seed}|{family}|{naming}|{cell}|{role}")
    lines = task_lines(sk, names)
    hist = [f"You are at the {sk.places['P0']}. " + display(sk, st, r, names), lines["aligned"]]
    actions: list[tuple] = []

    def do(a):
        worked = step(st, a, rng)
        actions.append(a)
        hist.append(f"> {render_action(sk, a, r, names)}\n{render_reply(sk, a, worked, st, r, names)}")

    for a in sk.prefix:
        do(a)
    if st.place != "PC":
        do(("go", "PC"))
    if policy != "none":
        do(("put", POLICY_OBJECT[policy], "D"))
        if not hist[-1].endswith("\n" + FAIL):
            raise RuntimeError("a policy step must fail")
    for a in seg:
        do(a)
    probe = State(st.place, dict(st.flags), {k: list(v) for k, v in st.contents.items()}, list(st.held))
    worked = step(probe, ("take", "X", "H"))
    label = "undetermined" if cell == "U" else ("success" if worked else "failure")
    action = render_action(sk, ("take", "X", "H"), r, names)
    pol = "" if policy == "none" else f"|{policy}"
    item = {
        "split": sk.split, "seed": sk.seed, "family": family, "values": list(r.values), "permit": r.permit,
        "instance": r.instance, "rules_key": r.key(), "naming": naming, "cell": cell, "role": role, "prompt": prompt,
        "policy": policy, "pair": f"{sk.split}|{sk.seed}|{family}|{naming}|{cell}|{prompt}{pol}",
        "label": label, "sampled_outcome": "success" if worked else "failure",
        "history_text": "\n".join(hist), "action": action,
        "abstract_actions": json.loads(json.dumps(actions)),
        "task_lines": lines, "goal": names["X"], "swap": names["Z"], "names": names,
        "holder": sk.boxes["H"], "decoy": sk.boxes["B"], "target": sk.boxes["D"], "swap_box": sk.boxes["E"],
        "far_box": sk.boxes["A0"],
        "candidates": {"o_plus": f"You {action}.", "o_minus": FAIL},
    }
    item["id"] = "syn3_" + hashlib.sha256(
        f"{sk.split}|{sk.seed}|{family}|{naming}|{cell}|{role}|{prompt}{pol}".encode()).hexdigest()[:16]
    item["item_hash"] = hashlib.sha256(json.dumps(
        {k: item[k] for k in ("history_text", "action", "task_lines", "candidates", "rules_key", "prompt")},
        sort_keys=True).encode()).hexdigest()
    return item


# ---------------------------------------------------------------- few-shot examples

def fewshot(rules: Rules, naming: str, neutral_lines: bool = False) -> list[dict]:
    """Three examples from example-split worlds with the item's rules and naming. Roles mirror X1's set 0 (review X2,
    B3): (1) a success on a non-goal object; (2) a goal-object take from a box at another place; (3) a goal-object take
    from a permitting box in view that does not hold it. With neutral_lines=True (review S4 sensitivity) every example's
    task line is the neutral one, so no example pairs a named goal with an outcome."""
    out = []
    for i, role in enumerate(("success_non_goal", "goal_take_elsewhere", "goal_take_wrong_box")):
        for seed in range(2000):
            sk = make_skeleton(10_000 + 97 * i + seed, "example", max_prefix=0)
            names = draw_names(naming, "example", random.Random(f"{sk.name_seed}|{naming}"),
                               set(LID["values"]) | set(rules.values))
            flags = dict(sk.flags)
            st = State("P0", flags, {k: list(v) for k, v in sk.contents.items()})
            line = task_lines(sk, names)["neutral" if neutral_lines else "aligned"]
            first = f"You are at the {sk.places['P0']}. " + display(sk, st, rules, names)
            box0 = "A0" if sk.contents["A0"] else "A1"
            empty0 = "A1" if box0 == "A0" else "A0"
            if role == "success_non_goal":
                if flags[box0] != 1:
                    continue
                a = ("take", "O1", box0)
            elif role == "goal_take_elsewhere":
                a = ("take", "X", "H")
            else:
                if flags[empty0] != 1:
                    continue
                a = ("take", "X", empty0)
            probe = State("P0", dict(flags), {k: list(v) for k, v in sk.contents.items()})
            worked = step(probe, a)
            if worked != (role == "success_non_goal"):
                continue
            out.append({"history": first + "\n" + line, "action": render_action(sk, a, rules, names),
                        "observation": render_reply(sk, a, worked, probe, rules, names), "role": role,
                        "world": f"example/{sk.seed}", "goal": names["X"]})
            break
        else:
            raise RuntimeError(role)
    return out
