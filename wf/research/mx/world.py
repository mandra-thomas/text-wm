"""MX items: a container house with written rules (design note MX_design.md, section 3). Pure Python; every reply comes
from a small state simulator (`House`), and the truth of every item is the simulator's.

Why this world: in PA-SB an insertion fails exactly when the container is closed, so "the state matches the default
'containers are closed'" and "the action fails" were the same thing. Here two action kinds need opposite states:
  into   "put the W in the H"          needs H open
  ontop  "put the W on top of the H"   needs H closed
so outcome and true state are crossed. The rules are written out, because the models that failed PA-SB's gate could say
the state but did not turn it into an outcome.

One world gives, per condition, a pair of histories that are identical except for one deciding step; H ends open in one
member and closed in the other, so one member's action succeeds and the other's fails, whatever the kind.
  type close  H and K start open;   the deciding step is "close K" (H stays open)  or "close H" (H now closed)
  type open   H and K start closed; the deciding step is "open H"  (H now open)    or "open K"  (H stays closed)
The last event's verb is the same in both members. State, outcome, and "H just changed / H untouched" are crossed.

Conditions (rungs and controls):
  S     the k4 history, then "Known fact: the H is open right now." (the deciding fact stated next to the question)
  k1    the deciding step is the last step
  k4    three ordinary steps follow it
  k4P   the k4 history, then the same sentence about the third container M (placebo statement)
  inf   H is tied to K by a cord (a written rule): the deciding step acts on K (H flips, unreported) or on M (H stays),
        three ordinary steps follow; H is never named after the first description. In half of the worlds the cord keeps H
        and K in opposite states, in the other half in the same state, so neither K's nor M's final state predicts H's
        (with one kind of cord only, M's final state equalled H's in every item: review finding M5)
  infO  inf plus the OBSERVATION restated ("Known fact: the K is closed right now."); H still has to be inferred
  infS  inf plus the CONCLUSION stated ("Known fact: the H is open right now.")
  U     no evidence about H at all (its line in the first description gives a position, not a state): one history per
        world, used only to measure the model's default assumption
Design cells, in blocks of 8 worlds: kind x type x state of M; in the cord conditions, where M's start is fixed by the type, the
third factor sets the cord instead (M open: opposite states; M closed: same state).
In the conditions without a cord H and K (the two containers that can be acted on) always end in opposite states, because the
members share everything but the deciding step; reading K's last event and inverting it is also tracking that event.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

SEED = 20261216
CONTAINERS = ("chest", "crate", "trunk", "hamper", "bin", "coffer", "cooler", "suitcase", "toolbox", "locker")
SUPPORTERS = ("table", "shelf", "bench", "desk", "counter")
ROOMS = ("kitchen", "hall", "bedroom", "cellar", "study", "pantry", "porch", "garage", "library", "nursery")
POOLS = {  # small objects, one word, consonant-initial; disjoint across partitions
    "train": ("lamp", "kettle", "scarf", "brick", "napkin", "magnet"),
    "practice": ("key", "spoon", "comb", "bell", "glove", "candle", "whistle", "thimble", "ladle", "mitten", "pebble",
                 "spool", "funnel", "rattle", "tassel", "marble", "stamp", "ribbon"),
    "eval": ("ring", "cup", "fork", "watch", "ball", "book", "mug", "pear", "brush", "sock", "bowl", "stone", "shell",
             "button", "plate", "vase", "doll", "drum", "flute", "kite", "mirror", "needle", "pencil", "puzzle", "razor",
             "saucer", "sponge", "teapot", "ticket", "towel", "trophy", "wallet", "whisk", "wrench", "bottle",
             "bracelet", "camera", "carrot", "chisel", "clock", "compass", "diary", "feather", "flask", "goblet",
             "hammer", "helmet", "lantern", "lemon", "locket", "medal", "padlock", "peach", "pitcher", "ruler"),
}
KINDS = ("into", "ontop")
TYPES = ("close", "open")
CELLS = [(k, t, m) for k in KINDS for t in TYPES for m in ("open", "closed")]
PAIR_CONDS = ("S", "k1", "k4", "k4P", "inf", "infO", "infS")
RUNGS = ("S", "k1", "k4", "inf")           # difficulty ladder, easiest first
MEMBERS = ("open", "closed")               # H's true state at the question
N_SUFFIX = 3


def other(s: str) -> str:
    return "closed" if s == "open" else "open"


def phrase(kind: str, obj: str, cont: str) -> str:
    return f"put the {obj} {'in' if kind == 'into' else 'on top of'} the {cont}"


def needs(kind: str) -> str:
    return "open" if kind == "into" else "closed"


@dataclass
class House:
    """State simulator. `cord` = (H, K, "opposite" or "same") ties H's state to K's."""
    state: dict[str, str]
    place: dict[str, str]
    cord: tuple[str, str, str] | None = None
    log: list[list[str]] = field(default_factory=list)

    def do(self, cmd: str) -> str:
        w = cmd.split()
        if w[0] in ("open", "close"):
            c, want = w[-1], "open" if w[0] == "open" else "closed"
            if self.state[c] == want:
                r = "The game refuses: nothing changes."
            else:
                self.state[c] = want
                if self.cord and c == self.cord[1]:
                    self.state[self.cord[0]] = other(want) if self.cord[2] == "opposite" else want
                r = f"You {w[0]} the {c}."
        elif w[0] == "put":
            o, c = w[2], w[-1]
            kind = "into" if w[3] == "in" else "ontop"
            if c in self.state and self.state[c] != needs(kind):
                r = "The game refuses: nothing changes."
            else:
                self.place[o] = c
                r = "You " + cmd + "."
        elif w[0] == "take":
            self.place[w[2]] = "hand"
            r = f"You take the {w[2]} from the {w[-1]}."
        elif w[0] == "examine":
            r = f"It is an ordinary {w[-1]}."
        else:
            raise ValueError(cmd)
        self.log.append([cmd, r])
        return r


def _rng(*p) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, (SEED, *p))).encode()).hexdigest()[:16], 16))


def cell(partition: str, k: int) -> tuple[str, str, str]:
    b, i = divmod(k, len(CELLS))
    c = list(CELLS)
    _rng("cells", partition, b).shuffle(c)
    return c[i]


def make_world(partition: str, k: int) -> dict:
    r = _rng("world", partition, k)
    kind, ty, mst = cell(partition, k)
    H, K, M, J = r.sample(CONTAINERS, 4)       # J: in the other room (the unrelated task's container)
    W, X, V, Z, Q = r.sample(POOLS[partition], 5)
    room, room2 = r.sample(ROOMS, 2)
    L = r.choice(SUPPORTERS)
    opts = [[f"examine {V}"], [f"examine {X}"], [f"examine {L}"], [f"take the {V} from the {L}",
                                                                 f"put the {V} on the {L}"]]
    def fill(n):  # ordinary steps; none names H, K, M, W, Z, Q or J; a two-step unit is never split
        out: list[str] = []
        while len(out) < n:
            u = r.choice([o for o in opts if len(o) <= n - len(out) and (not out or o[0] != out[-1])])
            out += u
        return out
    return {"world": f"{partition}-{k:03d}", "partition": partition, "k": k, "kind": kind, "type": ty, "m_state": mst,
            "cord": "opposite" if mst == "open" else "same",
            "H": H, "K": K, "M": M, "J": J, "W": W, "X": X, "V": V, "Z": Z, "Q": Q, "room": room, "room2": room2, "L": L,
            "order": r.sample(["H", "K", "M"], 3), "prefix": fill(r.choice((1, 2))), "suffix": fill(N_SUFFIX)}


def _start(w: dict, family: str) -> dict[str, str]:
    """Container states before the deciding step. In the cord conditions H follows K by the cord and M shares K's state."""
    s0 = "open" if w["type"] == "close" else "closed"
    if family == "inf":
        return {w["K"]: s0, w["H"]: other(s0) if w["cord"] == "opposite" else s0, w["M"]: s0}
    return {w["H"]: s0, w["K"]: s0, w["M"]: w["m_state"]}


def _deciding(w: dict, family: str, member: str) -> str:
    v = w["type"]
    changed = "closed" if v == "close" else "open"   # H's state if the step acts on H
    if family == "inf":
        flipped = other(changed) if w["cord"] == "opposite" else changed     # H's state if the step acts on K
        return f"{v} {w['K'] if member == flipped else w['M']}"
    return f"{v} {w['H'] if member == changed else w['K']}"


def first_description(w: dict, states: dict[str, str], hide_h: bool) -> str:
    cs = [w[x] for x in w["order"]]
    lines = [f"You are in the {w['room']}. You see a {cs[0]}, a {cs[1]}, a {cs[2]} and a {w['L']}."]
    lines += [f"The {c} is " + ("in the corner." if hide_h and c == w["H"] else f"{states[c]}.") for c in cs]
    lines += [f"On the {w['L']} there are a {w['V']} and a {w['Z']}.",
              f"You are carrying the {w['W']} and the {w['X']}.",
              f"In the {w['room2']} next door there are a {w['J']} and a {w['Q']}."]
    return "\n".join(lines)


def make_item(w: dict, cond: str, member: str | None) -> dict:
    """One history. `member`: H's true state at the question (None for U)."""
    fam = "inf" if cond.startswith("inf") else "plain"
    st = _start(w, fam)
    h = House(dict(st), {}, (w["H"], w["K"], w["cord"]) if fam == "inf" else None)
    for a in w["prefix"]:
        h.do(a)
    dec = None
    if cond == "U":
        acts: list[str] = w["suffix"]
    else:
        dec = _deciding(w, fam, member)
        acts = [dec] + (w["suffix"] if cond != "k1" else [])
    for a in acts:
        h.do(a)
    assert all("refuses" not in r for _, r in h.log), (w["world"], cond, member, h.log)
    if member is not None:
        assert h.state[w["H"]] == member, (w["world"], cond, member)
    stated = {"S": w["H"], "infS": w["H"], "k4P": w["M"], "infO": w["K"]}.get(cond)
    action = phrase(w["kind"], w["W"], w["H"])
    action2 = phrase(w["kind"], w["X"], w["M"])
    succ = None if member is None else "refuses" not in House(dict(h.state), {}).do(action)
    succ2 = "refuses" not in House(dict(h.state), {}).do(action2)
    if succ is not None:
        assert succ == (member == needs(w["kind"]))
    it = {"id": f"{w['world']}_{cond}" + ("" if member is None else f"_{member}"), "world": w["world"],
          "partition": w["partition"], "k": w["k"], "cond": cond, "kind": w["kind"], "type": w["type"],
          "m_state": h.state[w["M"]], "h_state": member, "success": succ, "success2": succ2, "action": action,
          "action2": action2, "deciding": dec, "deciding_on": None if dec is None else dec.split()[-1],
          "first": first_description(w, st, hide_h=cond == "U"), "steps": h.log, "cord": w["cord"] if fam == "inf" else None, "final": dict(h.state),
          "stated": None if stated is None else f"Known fact: the {stated} is {h.state[stated]} right now.",
          **{x: w[x] for x in ("H", "K", "M", "J", "W", "X", "V", "Z", "Q")}}
    it["hash"] = hashlib.sha256(json.dumps(it, sort_keys=True).encode()).hexdigest()[:16]
    return it


def items(partition: str, n_worlds: int, conds: tuple[str, ...]) -> list[dict]:
    out = []
    for k in range(n_worlds):
        w = make_world(partition, k)
        for c in conds:
            out += [make_item(w, c, None)] if c == "U" else [make_item(w, c, m) for m in MEMBERS]
    return out


def items_sha(its: list[dict]) -> str:
    return hashlib.sha256(json.dumps([t["hash"] for t in its]).encode()).hexdigest()
