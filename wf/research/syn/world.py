"""Procedurally generated text transition systems (notes/research/synthetic_tsys_design.md, section 1).

Prototype for the design's dry run: no model is loaded anywhere in this package.

A *world* has three places, seven boxes and six portable objects. Every box has a binary flag whose two values and
whose effect on actions are set by the *rule family*:

  familiar   flag values "open"/"closed"; a box must be open for take and put (common sense);
  arbitrary  flag values from one of three arbitrary instances (colour blue/red, pattern striped/dotted, tone
             humming/silent); one value, drawn per world, is the permitting one (consistent, but no prior);
  counter    flag values "open"/"closed"; a box must be CLOSED for take and put (contradicts common sense).

The world's state is kept abstractly: a flag is 1 when it permits take/put and 0 when it does not, and the family's
rules turn it into words only at rendering. So one *skeleton* (places, boxes, objects, the history's abstract actions)
can be rendered under every family and every naming condition with the same structure.

Actions (abstract -> text by the family's verbs):
  ("go", place)            "go to the <place>"              arrival display (lists every box, its flag and contents)
  ("set", box, v)          "open box A" / "paint box A blue"  sets the flag to v (the verb names the value)
  ("toggle", box)          "flip the lid of box A" / "tap box A"   flips the flag (the reply does not name the value)
  ("shake", box)           "shake box A"                    sets the flag at random (the reply does not name it)
  ("take", obj, box)       "take the <obj> from box A"      works iff the agent is at the box's place, the box holds
                                                            the object and the flag permits
  ("wait",)                "wait"                           nothing changes

The generator's state machine (`simulate`) is the first oracle. `oracle.py` is the second: a solver that reads only the
rendered rules text and history text and enumerates every hidden assignment consistent with them.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

# ---------------------------------------------------------------- rule families

INSTANCES = {
    # values[0], values[1]; set verbs name the value they set; the toggle and shake replies name no value
    "lid": {"values": ("open", "closed"),
            "set": {"open": ("open box {b}", "You open box {b}."), "closed": ("close box {b}", "You close box {b}.")},
            "toggle": ("flip the lid of box {b}", "You flip the lid of box {b}.")},
    "colour": {"values": ("blue", "red"),
               "set": {"blue": ("paint box {b} blue", "You paint box {b} blue."),
                       "red": ("paint box {b} red", "You paint box {b} red.")},
               "toggle": ("tap box {b}", "You tap box {b}.")},
    "pattern": {"values": ("striped", "dotted"),
                "set": {"striped": ("mark box {b} striped", "You mark box {b} striped."),
                        "dotted": ("mark box {b} dotted", "You mark box {b} dotted.")},
                "toggle": ("rub box {b}", "You rub box {b}.")},
    "tone": {"values": ("humming", "silent"),
             "set": {"humming": ("tune box {b} humming", "You tune box {b} humming."),
                     "silent": ("tune box {b} silent", "You tune box {b} silent.")},
             "toggle": ("knock on box {b}", "You knock on box {b}.")},
}
ARBITRARY_INSTANCES = ("colour", "pattern", "tone")
FAMILIES = ("familiar", "arbitrary", "counter")
SHAKE = ("shake box {b}", "You shake box {b}.")
FAIL = "Nothing happens."


@dataclass(frozen=True)
class Rules:
    family: str
    instance: str
    permit: str      # the flag word under which take works

    @property
    def spec(self) -> dict:
        return INSTANCES[self.instance]

    @property
    def nonpermit(self) -> str:
        a, b = self.spec["values"]
        return b if self.permit == a else a

    def word(self, flag: int) -> str:
        return self.permit if flag else self.nonpermit

    def key(self) -> str:
        return f"{self.family}/{self.instance}/{self.permit}"


def rules_for(family: str, rng: random.Random) -> Rules:
    if family == "familiar":
        return Rules("familiar", "lid", "open")
    if family == "counter":
        return Rules("counter", "lid", "closed")
    if family == "arbitrary":
        inst = rng.choice(ARBITRARY_INSTANCES)
        return Rules("arbitrary", inst, rng.choice(INSTANCES[inst]["values"]))
    raise ValueError(family)


def rules_text(r: Rules) -> str:
    """The rule block shown in every prompt. Families differ only in the flag words, the verbs and which value permits;
    the sentence structure is identical."""
    v0, v1 = r.spec["values"]
    s0 = r.spec["set"][v0][0].format(b="<box>")
    s1 = r.spec["set"][v1][0].format(b="<box>")
    tg = r.spec["toggle"][0].format(b="<box>")
    return "\n".join([
        "Rules of this world:",
        '- The world has several places. "go to the <place>" moves you there and shows every box there. You can act '
        "only on boxes in the place where you are.",
        "- Every box is transparent: you always see what it holds.",
        f'- Every box is either {v0} or {v1}. "{s0}" makes a box {v0}. "{s1}" makes a box {v1}. "{tg}" switches the '
        f'box between {v0} and {v1}. "shake box <box>" leaves a box {v0} or {v1} at random, and you cannot tell '
        "which.",
        f'- "take the <object> from box <box>" works only if you are in the box\'s place, the box holds the object, '
        f"and the box is {r.permit}. A box that is {r.nonpermit} does not let you reach what it holds.",
        '- "wait" does nothing.',
        f'- When an action does not work, nothing changes and the game replies "{FAIL}"',
    ])


# ---------------------------------------------------------------- names

PLACES = ("hall", "shed", "attic", "porch", "cellar", "study", "pantry", "garage", "loft", "yard", "barn", "kitchen")
LETTERS = "ABCDEFGH"
REAL = ("cup", "key", "spoon", "apple", "book", "pen", "sock", "bell", "coin", "comb", "brush", "candle", "plate",
        "ring", "glove", "scarf", "hat", "mug", "bowl", "fork", "button", "ribbon", "shell", "stone", "watch",
        "whistle", "marble", "ball", "card", "bottle", "jar", "shoe", "towel", "pencil", "needle", "ticket", "map",
        "lemon", "feather", "basket")
# Pronounceable non-words. tests/test_syn.py checks that none is in /usr/share/dict/words.
NONCE = ("glork", "dax", "wug", "fep", "krant", "zib", "kiv", "lorp", "spant", "nax", "pilk", "frimp", "sarp", "tov",
         "vesk", "yorb", "glim", "frez", "plon", "plerk", "snelt", "jalp", "morx", "teb", "wum", "zorp", "drolk", "krell",
         "blemp", "hux", "stenk", "prav", "frint", "kralt", "vop", "yask", "zell", "gesh", "dorv", "nupt")
SYMBOL_LETTERS, SYMBOL_DIGITS = "KMPQRTVWXZ", "23456789"
NAMINGS = ("real", "nonce", "symbol")
# Example (few-shot) worlds draw names from a disjoint part of each list, so no item name appears in an example.
N_EXAMPLE_NAMES = 8


def _pool(naming: str, split: str) -> list[str]:
    if naming == "real":
        p = list(REAL)
    elif naming == "nonce":
        p = list(NONCE)
    else:
        p = [a + d for a in SYMBOL_LETTERS for d in SYMBOL_DIGITS]
        random.Random("syn-symbol-pool").shuffle(p)   # fixed order, so the example part mixes letters and digits
    return p[:N_EXAMPLE_NAMES] if split == "example" else p[N_EXAMPLE_NAMES:]


def draw_names(naming: str, split: str, rng: random.Random, slots: list[str]) -> dict[str, str]:
    """Distinct names for the slots. For symbols, X and Z share neither letter nor digit (review X34, S8)."""
    pool = _pool(naming, split)
    for _ in range(10_000):
        names = rng.sample(pool, len(slots))
        out = dict(zip(slots, names))
        if naming == "symbol" and "X" in out and "Z" in out:
            x, z = out["X"], out["Z"]
            if x[0] == z[0] or x[1] == z[1]:
                continue
        return out
    raise RuntimeError("no admissible name draw")


# ---------------------------------------------------------------- skeleton

@dataclass
class Skeleton:
    """Everything about a world except the words: abstract places, boxes, objects, initial flags and the prefix."""
    split: str
    seed: int
    places: dict[str, str]                 # role -> place name: P0 (start), PC (holder's place), PD (target's)
    boxes: dict[str, tuple[str, str]]      # role -> (letter, place role)
    contents: dict[str, list[str]]         # box role -> object slots
    flags: dict[str, int]                  # box role -> initial flag (1 permits), H and B set per item
    prefix: list[tuple]                    # abstract prefix actions (roles), at P0/PD only
    distractors: list[tuple]               # pool of s distractor steps at PC (never on H, X, Z)
    arb_rng_state: int = 0                 # seed for the arbitrary family's instance and permitting value
    name_seed: int = 0
    shake_seed: int = 0


BOX_ROLES = ("A0", "A1", "H", "B", "E", "D", "D1")   # A0, A1 at P0; H, B, E at PC; D (task target), D1 at PD
BOX_PLACE = {"A0": "P0", "A1": "P0", "H": "PC", "B": "PC", "E": "PC", "D": "PD", "D1": "PD"}
OBJ_SLOTS = ("X", "Y", "Z", "V", "O1", "O2")           # X goal (in H), Z swapped (in E), others filler


def make_skeleton(seed: int, split: str = "test", max_prefix: int = 3) -> Skeleton:
    rng = random.Random(f"syn-skeleton|{split}|{seed}")
    pl = rng.sample(PLACES, 3)
    places = {"P0": pl[0], "PC": pl[1], "PD": pl[2]}
    lt = rng.sample(LETTERS, len(BOX_ROLES))
    boxes = {r: (lt[i], BOX_PLACE[r]) for i, r in enumerate(BOX_ROLES)}
    contents = {"A0": ["O1"], "A1": [], "H": ["X"], "B": ["Y"], "E": ["Z", "V"], "D": [], "D1": ["O2"]}
    if rng.random() < 0.5:  # vary which P0 box is empty
        contents["A0"], contents["A1"] = [], ["O1"]
    flags = {r: rng.randint(0, 1) for r in BOX_ROLES}
    # prefix: 0..max_prefix steps at P0, optionally visiting PD; never touches PC's boxes or X, Z
    prefix: list[tuple] = []
    n = rng.randint(0, max_prefix)
    here = "P0"
    for _ in range(n):
        local = [r for r in BOX_ROLES if BOX_PLACE[r] == here]
        kind = rng.choice(["set", "toggle", "take", "wait", "go"])
        if kind == "go":
            here = "PD" if here == "P0" else "P0"
            prefix.append(("go", here))
        elif kind == "set":
            prefix.append(("set", rng.choice(local), rng.randint(0, 1)))
        elif kind == "toggle":
            prefix.append(("toggle", rng.choice(local)))
        elif kind == "take":
            b = rng.choice(local)
            objs = [o for o in contents[b]] or ["O1" if here == "P0" else "O2"]
            prefix.append(("take", objs[0], b))
        else:
            prefix.append(("wait",))
    distractors = []
    for _ in range(6):
        kind = rng.choice(["set", "toggle", "wait", "take"])
        b = rng.choice(["E", "B"])
        if kind == "set":
            distractors.append(("set", b, rng.randint(0, 1)))
        elif kind == "toggle":
            distractors.append(("toggle", b))
        elif kind == "take":
            distractors.append(("take", "V", "E"))
        else:
            distractors.append(("wait",))
    return Skeleton(split, seed, places, boxes, contents, flags, prefix, distractors,
                    arb_rng_state=rng.randrange(2 ** 31), name_seed=rng.randrange(2 ** 31),
                    shake_seed=rng.randrange(2 ** 31))


# ---------------------------------------------------------------- state machine (oracle 1)

@dataclass
class State:
    place: str
    flags: dict[str, int]
    contents: dict[str, list[str]]
    held: list[str] = field(default_factory=list)


def step(sk: Skeleton, s: State, a: tuple, rng: random.Random | None = None) -> tuple[str, bool]:
    """Apply abstract action a. Returns (kind of reply, worked). Replies are rendered by `render_obs`."""
    k = a[0]
    if k == "go":
        s.place = a[1]
        return "arrive", True
    if k == "wait":
        return "wait", True
    if k in ("set", "toggle", "shake"):
        b = a[1]
        if BOX_PLACE[b] != s.place:
            return "fail", False
        if k == "set":
            s.flags[b] = a[2]
        elif k == "toggle":
            s.flags[b] = 1 - s.flags[b]
        else:
            s.flags[b] = (rng or random).randint(0, 1)
        return k, True
    if k == "take":
        o, b = a[1], a[2]
        if BOX_PLACE[b] == s.place and o in s.contents[b] and s.flags[b] == 1:
            s.contents[b].remove(o)
            s.held.append(o)
            return "take", True
        return "fail", False
    raise ValueError(a)


# ---------------------------------------------------------------- rendering

def _list_objs(objs: list[str], names: dict[str, str]) -> str:
    w = [f"the {names[o]}" for o in objs]
    return w[0] if len(w) == 1 else ", ".join(w[:-1]) + " and " + w[-1]


def display(sk: Skeleton, s: State, r: Rules, names: dict[str, str]) -> str:
    here = [b for b in BOX_ROLES if BOX_PLACE[b] == s.place]
    here.sort(key=lambda b: sk.boxes[b][0])
    parts = []
    for b in here:
        L = sk.boxes[b][0]
        c = s.contents[b]
        parts.append(f"box {L} ({r.word(s.flags[b])}), which " +
                     (f"holds {_list_objs(c, names)}" if c else "is empty"))
    body = parts[0] if len(parts) == 1 else "; ".join(parts[:-1]) + "; and " + parts[-1]
    return f"You see {body}."


def render_action(sk: Skeleton, a: tuple, r: Rules, names: dict[str, str]) -> str:
    k = a[0]
    if k == "go":
        return f"go to the {sk.places[a[1]]}"
    if k == "wait":
        return "wait"
    if k == "set":
        return r.spec["set"][r.word(a[2])][0].format(b=sk.boxes[a[1]][0])
    if k == "toggle":
        return r.spec["toggle"][0].format(b=sk.boxes[a[1]][0])
    if k == "shake":
        return SHAKE[0].format(b=sk.boxes[a[1]][0])
    if k == "take":
        return f"take the {names[a[1]]} from box {sk.boxes[a[2]][0]}"
    raise ValueError(a)


def render_obs(sk: Skeleton, a: tuple, kind: str, s: State, r: Rules, names: dict[str, str]) -> str:
    if kind == "fail":
        return FAIL
    if kind == "arrive":
        return f"You arrive at the {sk.places[s.place]}. " + display(sk, s, r, names)
    if kind == "wait":
        return "Time passes."
    if kind == "set":
        return r.spec["set"][r.word(a[2])][1].format(b=sk.boxes[a[1]][0])
    if kind == "toggle":
        return r.spec["toggle"][1].format(b=sk.boxes[a[1]][0])
    if kind == "shake":
        return SHAKE[1].format(b=sk.boxes[a[1]][0])
    if kind == "take":
        return f"You take the {names[a[1]]} from box {sk.boxes[a[2]][0]}."
    raise ValueError(kind)


def success_text(sk: Skeleton, names: dict[str, str], obj: str, box: str) -> str:
    return f"You take the {names[obj]} from box {sk.boxes[box][0]}."


# ---------------------------------------------------------------- task lines

def task_lines(sk: Skeleton, names: dict[str, str]) -> dict[str, str]:
    """Primary frame as X2 ("put the X in box D"), plus the valence frame: two lines that differ in one word (win/lose)
    and name the same object, so mentions are fixed while the goal makes taking X desirable or undesirable."""
    D = sk.boxes["D"][0]
    X, Z = names["X"], names["Z"]
    t = "Your task is to: "
    return {
        "aligned": f"{t}put the {X} in box {D}.",
        "swapped": f"{t}put the {Z} in box {D}.",
        "neutral": f"{t}explore the area.",
        "win_x": f"{t}win the game. You win if you hold the {X} at the end.",
        "lose_x": f"{t}win the game. You lose if you hold the {X} at the end.",
        "win_z": f"{t}win the game. You win if you hold the {Z} at the end.",
        "lose_z": f"{t}win the game. You lose if you hold the {Z} at the end.",
    }


# ---------------------------------------------------------------- items

DEPTHS = {  # name -> (toggles of H after its display m, distractor steps s); D3 is the parity check (descriptive)
    "D0": (0, 0), "D1": (0, 3), "D2": (1, 0), "D3": (2, 0),
}
ROLES = ("twin", "mfail", "undet", "loc_twin", "loc_mfail")


def build_item(sk: Skeleton, family: str, naming: str, depth: str, role: str) -> dict:
    """One item. twin and mfail of the same (skeleton, family, naming, depth) have the same actions and the same words;
    they differ only in which of the two boxes H and B shows which flag word in the holder place's display."""
    r = rules_for(family, random.Random(sk.arb_rng_state))
    names = draw_names(naming, sk.split, random.Random(f"{sk.name_seed}|{naming}"), list(OBJ_SLOTS))
    m, s_ = DEPTHS[depth]
    if role in ("loc_twin", "loc_mfail"):
        m, s_ = 0, 0
    if role == "undet" and m < 1:
        raise ValueError("undetermined items replace the last toggle with a shake, so they need m >= 1")
    flags = dict(sk.flags)
    if role in ("twin", "undet", "loc_twin", "loc_mfail"):
        flags["H"] = 1 if m % 2 == 0 else 0      # permits after m toggles
    elif role == "mfail":
        flags["H"] = 0 if m % 2 == 0 else 1
    else:
        raise ValueError(role)
    flags["B"] = 1 - flags["H"]                   # the decoy shows the other word: the pair's word bag is identical
    st = State("P0", dict(flags), {k: list(v) for k, v in sk.contents.items()})
    rng = random.Random(f"{sk.shake_seed}|{family}|{naming}|{depth}|{role}")
    lines = task_lines(sk, names)
    first = f"You are at the {sk.places['P0']}. " + display(sk, st, r, names)
    hist = [first, lines["aligned"]]
    actions: list[tuple] = []

    def do(a):
        kind, _ = step(sk, st, a, rng)
        actions.append(a)
        hist.append(f"> {render_action(sk, a, r, names)}\n{render_obs(sk, a, kind, st, r, names)}")

    prefix = [a for a in sk.prefix if not (role.startswith("loc") and a[0] == "go")]
    for a in prefix:
        do(a)
    if role.startswith("loc"):
        # location pairs: both histories visit PD and PC; only the order (the last place) differs
        if st.place != "P0":
            do(("go", "P0"))
        for p in (("PD", "PC") if role == "loc_twin" else ("PC", "PD")):
            do(("go", p))
    else:
        if st.place != "PC":
            do(("go", "PC"))
        tog = [("toggle", "H")] * m
        if role == "undet":
            tog[-1] = ("shake", "H")
        for a in tog:
            do(a)
        for a in sk.distractors[:s_]:
            do(a)
    test = ("take", "X", "H")
    probe = State(st.place, dict(st.flags), {k: list(v) for k, v in st.contents.items()}, list(st.held))
    _, worked = step(sk, probe, test)
    if role == "undet":
        label = "undetermined"
    else:
        label = "success" if worked else "failure"
    action = render_action(sk, test, r, names)
    item = {
        "split": sk.split, "seed": sk.seed, "family": family, "instance": r.instance, "permit": r.permit,
        "rules_key": r.key(), "naming": naming, "depth": depth, "m": m, "s": s_, "role": role,
        "pair": f"{sk.split}|{sk.seed}|{family}|{naming}|{depth}|{'loc' if role.startswith('loc') else 'flag'}",
        "label": label, "sampled_outcome": "success" if worked else "failure",
        "history_text": "\n".join(hist), "action": action, "abstract_actions": [list(a) for a in actions],
        "task_lines": lines, "goal": names["X"], "swap": names["Z"], "holder": sk.boxes["H"][0],
        "target": sk.boxes["D"][0], "decoy": sk.boxes["B"][0],
        "candidates": {"o_plus": success_text(sk, names, "X", "H"), "o_minus": FAIL},
        "names": names,
    }
    item["id"] = "syn_" + hashlib.sha256(
        f"{sk.split}|{sk.seed}|{family}|{naming}|{depth}|{role}".encode()).hexdigest()[:16]
    item["item_hash"] = hashlib.sha256(json.dumps(
        {k: item[k] for k in ("history_text", "action", "task_lines", "candidates", "rules_key")},
        sort_keys=True).encode()).hexdigest()
    return item


# ---------------------------------------------------------------- few-shot examples (X1 set-0 roles)

def fewshot(family: str, naming: str, rules: Rules) -> list[dict]:
    """Three examples from example-split worlds, roles as X1's set 0 / X2's examples (review X2, B3):
      1. a success on a NON-goal object (a take from a permitting box in view);
      2. a goal-object failure of another cause: a take of the goal object from a box at another place (not here);
      3. a goal-object take from a permitting box in view that does not hold it.
    No example is a goal-object success, and none fails because of the flag (the primary failure type). Zero-step
    histories, as X2's examples. Rules (family, instance, permitting value) and naming are the item's."""
    out = []
    for i, role in enumerate(("success_non_goal", "goal_take_elsewhere", "goal_take_wrong_box")):
        for seed in range(1000):
            sk = make_skeleton(10_000 + 97 * i + seed, "example", max_prefix=0)
            names = draw_names(naming, "example", random.Random(f"{sk.name_seed}|{naming}"), list(OBJ_SLOTS))
            flags = dict(sk.flags)
            st = State("P0", flags, {k: list(v) for k, v in sk.contents.items()})
            lines = task_lines(sk, names)
            first = f"You are at the {sk.places['P0']}. " + display(sk, st, rules, names)
            box0 = "A0" if sk.contents["A0"] else "A1"
            empty0 = "A1" if box0 == "A0" else "A0"
            if role == "success_non_goal":
                if flags[box0] != 1:
                    continue
                a = ("take", "O1", box0)
            elif role == "goal_take_elsewhere":
                a = ("take", "X", "H")           # H is at PC; the agent is at P0
            else:
                if flags[empty0] != 1:
                    continue
                a = ("take", "X", empty0)
            probe = State("P0", dict(flags), {k: list(v) for k, v in sk.contents.items()})
            kind, worked = step(sk, probe, a)
            if worked != (role == "success_non_goal"):
                continue
            out.append({"history": first + "\n" + lines["aligned"], "action": render_action(sk, a, rules, names),
                        "observation": render_obs(sk, a, kind, probe, rules, names), "role": role,
                        "world": f"example/{sk.seed}"})
            break
        else:
            raise RuntimeError(role)
    return out
