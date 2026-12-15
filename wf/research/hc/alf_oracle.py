"""A full-information shortest-path oracle for ALFWorld natural states (CPU; read-only inputs).

Inputs
------
* ``a1prime_games.jsonl`` (archive: ``ice_scratch_mirror/bridge_cpu``): one record per ALFWorld game, extracted on ICE
  from each game's ``game.tw-pddl``/``receps.json`` by ``scripts/a1prime_check.py extract``: receptacles (type,
  openable, ``receps.json`` name) and every object's initial receptacle. The text game names every receptacle of the
  PDDL problem; ``Game.from_record`` reconstructs those names (``receps.json``'s numbers do not match the text game's).
* the Stage 1b with-list agent's states and labels (history text, task line, candidates with the engine's reply).

What it computes
----------------
* ``match_games``: which ALFWorld game each ``valid_unseen/N`` id is, from the room's receptacle names and the task line,
  disambiguated by the contents the history reports (every reported content of a receptacle must equal the simulated
  hidden contents at that moment). No outcome of any model enters.
* ``HiddenState``: the full world state after a history (agent location, held object, opened receptacles, goal-type
  objects per receptacle, transformations, lamp), obtained by replaying the history's own replies on the initial state.
* ``cost_to_go``: the minimum number of actions that completes the task from a state, with full knowledge of where
  every object is (the full-information oracle). Every ``go to`` costs one action wherever the agent is; ``open`` is
  needed before taking from or putting into a closed openable receptacle; a held non-goal object must be put down
  first; transformations happen at an appliance of the right type; ``use`` of the lamp at the lamp's receptacle
  while holding the goal object completes a look task.
* ``action_regret``: for a candidate with its real reply, ``c(s') + 1 - c(s)`` in actions; 0 means the action lies on a
  shortest full-information plan ("oracle-useful"); a failing action leaves the state unchanged (regret 1).

The oracle's rules were checked against the engine by ``scripts/research/hc_oracle_validate.py``: its feasibility
verdicts against the engine's ``failed`` labels, and ``c(s') = 0`` against the engine's ``won`` labels. Discrepancies
are counted, never patched. The minimality of ``cost_to_go`` is not validated against an independent planner.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

NOTHING = "Nothing happens."
TRANSFORM_APPLIANCE = {"heat": "microwave", "cool": "fridge", "clean": "sinkbasin"}
_INST = re.compile(r"\ban? ([a-z]+) (\d+)")
_INF = 10 ** 6


def task_kind(task_line: str) -> str:
    t = task_line.split("Your task is to:", 1)[-1].strip().lower()
    if re.match(r"^(look at|examine the)\b", t):
        return "look"
    if re.search(r"\btwo\b", t):
        return "two"
    for verb, words in (("heat", r"\b(?:heat|hot)\b"), ("cool", r"\bcool\b"), ("clean", r"\bclean\b")):
        if re.search(words, t):
            return verb
    return "simple"


def parse_task(task_line: str) -> tuple[str, str]:
    from wf.data.goals import parse_task_line

    s = parse_task_line(task_line)
    return s.goal_object, s.receptacle


KIND_OF_TASK_TYPE = {"pick_and_place_simple": "simple", "look_at_obj_in_light": "look", "pick_two_obj_and_place": "two",
                     "pick_heat_then_place_in_recep": "heat", "pick_cool_then_place_in_recep": "cool",
                     "pick_clean_then_place_in_recep": "clean"}


@dataclass
class Game:
    """The parts of one ALFWorld game the oracle needs (text names, lower-case types)."""

    key: str
    kind: str
    goal: str
    target: str  # receptacle type to place in; the lamp type for look tasks
    rtype: dict[str, str]  # text name -> type
    openable: dict[str, bool]
    objs: list[tuple[str, frozenset]]  # (type, receptacles it can be seen and taken at), initial
    lamp_at: set[str]  # receptacles at which a lamp of the target type stands (look tasks)
    coloc: dict[str, set[str]] = field(default_factory=dict)  # receptacles at the same spot (inferred, see below)

    def same_spot(self, x: str | None, y: str) -> bool:
        return x == y or (x is not None and y in self.coloc.get(x, set()))

    @classmethod
    def from_record(cls, g: dict, numbering: str = "desc_id") -> "Game":
        """``numbering``: how text names are assigned to receptacles. "desc_id" (default) names every receptacle of the
        PDDL problem by its lower-case type and a number 1, 2, ... in descending order of the PDDL id string within the
        type; "receps" uses ``receps.json``'s numbers (incomplete: some receptacles have none). The default was chosen
        because it reproduces the room listings and the content reports of the agent's histories
        (scripts/research/hc_oracle_validate.py).
        An object listed in several receptacles (a shared spot, e.g. a desk and the shelf on it) is seen and can be
        taken at each of them."""
        rt, op, names = {}, {}, {}
        if numbering == "desc_id":
            by_type: dict[str, list[str]] = defaultdict(list)
            for rid, r in g["receptacles"].items():
                by_type[r["type"].lower()].append(rid)
            named = []
            for t, ids in by_type.items():
                for i, rid in enumerate(sorted(ids, reverse=True)):
                    named.append((rid, {**g["receptacles"][rid], "num_id": f"{t} {i + 1}"}))
        else:
            named = [(rid, r) for rid, r in g["receptacles"].items() if r.get("num_id")]
        for rid, r in named:
            names[rid] = r["num_id"]
            rt[r["num_id"]] = r["num_id"].rsplit(" ", 1)[0]
            op[r["num_id"]] = bool(r["openable"])
        kind = KIND_OF_TASK_TYPE[g["task_type"]]
        target = (g["toggle_target"] if kind == "look" else g["parent_target"]).lower()
        objs, lamp_at = [], set()
        for o in g["objects"]:
            recs = frozenset(names[r] for r in o["in"] if r in names)
            if not recs:
                continue
            objs.append((o["type"].lower(), recs))
            if kind == "look" and o["type"].lower() == target:
                lamp_at |= recs
        return cls(key=f"{g['task_dir']}/{g['trial']}", kind=kind, goal=g["object_target"].lower(), target=target,
                   rtype=rt, openable=op, objs=objs, lamp_at=lamp_at)


@dataclass
class Obj:
    type: str
    places: frozenset
    name: str | None = None  # "type n" once the text has named it by a pick-up
    transformed: bool = False


@dataclass
class HiddenState:
    loc: str | None = None
    held: int | None = None  # index into objs
    held_name: str | None = None
    opened: set[str] = field(default_factory=set)
    objs: list[Obj] = field(default_factory=list)
    lamp_on: bool = False
    inconsistencies: int = 0
    observed: list = field(default_factory=list)  # (receptacle, Counter reported, Counter simulated)

    def copy(self) -> "HiddenState":
        return HiddenState(self.loc, self.held, self.held_name, set(self.opened),
                           [Obj(o.type, o.places, o.name, o.transformed) for o in self.objs], self.lamp_on,
                           self.inconsistencies, list(self.observed))

    def at(self, r: str) -> list[int]:
        return [i for i, o in enumerate(self.objs) if i != self.held and r in o.places]

    def contents(self, r: str) -> Counter:
        return Counter(self.objs[i].type for i in self.at(r))


def new_state(game: Game) -> HiddenState:
    return HiddenState(objs=[Obj(t, p) for t, p in game.objs])


def _types(listing: str) -> Counter:
    return Counter(m[0] for m in _INST.findall(listing))


def apply_reply(st: HiddenState, game: Game, action: str | None, reply: str, verb: str | None) -> None:
    """Update the hidden state with one real reply (the engine's text). Records content reports for consistency."""
    for line in reply.splitlines():
        line = line.strip()
        m = re.match(r"You arrive at (.+?)\.", line)
        if m:
            st.loc = m[1]
        m = re.match(r"You open the (.+?)\.", line)
        if m:
            st.opened.add(m[1])
        m = re.match(r"You close the (.+?)\.", line)
        if m:
            st.opened.discard(m[1])
        m = re.search(r"(?:In it|On the (.+?)), you see (.+)", line)
        if m and not line.startswith("This is"):  # "This is a normal plate 1. In it, ..." describes an object
            op_m = re.search(r"(?:You open the|The) (.+?)(?:\.| is open\.)", line)
            place = m[1] or (op_m[1] if op_m else st.loc)
            if place in game.rtype:
                rep = Counter() if m[2].startswith("nothing") else _types(m[2])
                st.observed.append((place, rep, st.contents(place)))
        m = re.match(r"You pick up the ([a-z]+) (\d+) from the (.+?)\.", line)
        if m:
            t, name, r = m[1], f"{m[1]} {m[2]}", m[3]
            cand = [i for i in st.at(r) if st.objs[i].type == t]
            named = [i for i in cand if st.objs[i].name == name]
            unnamed = [i for i in cand if st.objs[i].name is None]
            pick = (named or sorted(unnamed, key=lambda i: len(st.objs[i].places)) or cand or [None])[0]
            if pick is None:
                st.inconsistencies += 1
                st.objs.append(Obj(t, frozenset(), name))
                pick = len(st.objs) - 1
            st.objs[pick].name = name
            st.held, st.held_name = pick, name
        m = re.match(r"You move the ([a-z]+) (\d+) to the (.+?)\.", line)
        if m:
            if st.held is not None:
                st.objs[st.held].places = frozenset([m[3]])
            else:
                st.inconsistencies += 1
            st.held, st.held_name = None, None
        m = re.match(r"You (heat|cool|clean) the ([a-z]+ \d+) using", line)
        if m and m[1] == verb and st.held is not None:
            st.objs[st.held].transformed = True
        if re.match(r"You turn on the ", line):
            st.lamp_on = True
        if re.match(r"You turn off the ", line):
            st.lamp_on = False


def replay_history(game: Game, history_text: str, verb: str | None) -> HiddenState:
    st = new_state(game)
    # the opening observation and the task line carry no state change; then "> action" / reply blocks
    action, buf = None, []
    for line in history_text.splitlines():
        if line.startswith("> "):
            if action is not None:
                apply_reply(st, game, action, "\n".join(buf), verb)
            action, buf = line[2:].strip(), []
        elif action is not None:
            buf.append(line)
    if action is not None:
        apply_reply(st, game, action, "\n".join(buf), verb)
    return st


def content_mismatches(st: HiddenState) -> int:
    return sum(1 for _r, rep, sim in st.observed if rep != sim)


# ------------------------------------------------------------------------------------------------ feasibility


def accessible(game: Game, st: HiddenState, r: str) -> bool:
    return (not game.openable.get(r, False)) or r in st.opened


def oracle_feasible(game: Game, st: HiddenState, action: str) -> bool | None:
    """The oracle's verdict on whether the engine accepts the action (None: not modelled: look, examine of an
    object, slice and unparsed text)."""
    a = action.strip().lower()
    if a in ("inventory", "help"):
        return True
    m = re.fullmatch(r"examine (.+)", a)
    if m:
        return game.same_spot(st.loc, m[1]) if m[1] in game.rtype else None
    m = re.fullmatch(r"go to (.+)", a)
    if m:
        return m[1] in game.rtype and not game.same_spot(st.loc, m[1])
    m = re.fullmatch(r"(open|close) (.+)", a)
    if m:
        r = m[2]
        if r not in game.rtype or not game.same_spot(st.loc, r) or not game.openable.get(r):
            return False
        return (r not in st.opened) if m[1] == "open" else (r in st.opened)
    m = re.fullmatch(r"take ([a-z]+) (\d+) from (.+)", a)
    if m:
        r = m[3]
        return (st.held is None and game.same_spot(st.loc, r) and accessible(game, st, r)
                and any(st.objs[i].type == m[1] for i in st.at(r))) if r in game.rtype else False
    m = re.fullmatch(r"move ([a-z]+ \d+) to (.+)", a)
    if m:
        return (st.held_name == m[1] and game.same_spot(st.loc, m[2]) and m[2] in game.rtype
                and accessible(game, st, m[2]))
    m = re.fullmatch(r"(heat|cool|clean) ([a-z]+ \d+) with (.+)", a)
    if m:
        return (st.held_name == m[2] and game.same_spot(st.loc, m[3]) and m[3] in game.rtype
                and game.rtype[m[3]] == TRANSFORM_APPLIANCE[m[1]])
    m = re.fullmatch(r"use ([a-z]+) (\d+)", a)
    if m:
        return st.loc is not None and any(st.objs[i].type == m[1] for i in st.at(st.loc))
    return None


# ------------------------------------------------------------------------------------------------ cost to go


def _go(x: str | None, y: str, game: "Game | None" = None) -> int:
    if game is not None:
        return 0 if game.same_spot(x, y) else 1
    return 0 if x == y else 1


def infer_colocation(game: Game, records: list[dict], verb: str | None) -> dict[str, set[str]]:
    """Receptacles at one spot, from the engine's replies only: at receptacle A, "go to B" fails although B exists,
    or "open B"/"close B"/"examine B" works, or an object is taken from or moved to B. Symmetric, not transitive."""
    co: dict[str, set[str]] = defaultdict(set)
    for r in records:
        st = replay_history(game, r["history_text"], verb)
        a0 = st.loc
        if a0 is None:
            continue
        for c in r["candidates"]:
            a, ok = c["action"].strip().lower(), not c["failed"]
            b = None
            m = re.fullmatch(r"go to (.+)", a)
            if m and not ok and m[1] in game.rtype and m[1] != a0:
                b = m[1]
            m2 = (re.fullmatch(r"(?:open|close|examine) (.+)", a) or re.fullmatch(r"take .+ from (.+)", a)
                  or re.fullmatch(r"move .+ to (.+)", a))
            if m2 and ok and m2[1] in game.rtype and m2[1] != a0:
                b = m2[1]
            if b:
                co[a0].add(b)
                co[b].add(a0)
    return dict(co)


def _op(game: Game, st: HiddenState, r: str) -> int:
    return 0 if accessible(game, st, r) else 1


def satisfied(game: Game, st: HiddenState) -> bool:
    if game.kind == "look":
        return (st.lamp_on and st.held is not None and st.objs[st.held].type == game.goal
                and any(game.same_spot(st.loc, r) for r in game.lamp_at))
    tgt = {r for r, t in game.rtype.items() if t == game.target}
    goal_objs = [o for i, o in enumerate(st.objs) if i != st.held and o.type == game.goal]
    if game.kind == "two":
        return any(sum(1 for o in goal_objs if r in o.places) >= 2 for r in tgt)
    need_tr = game.kind in TRANSFORM_APPLIANCE
    return any(o.places & tgt and (o.transformed or not need_tr) for o in goal_objs)


def cost_to_go(game: Game, st: HiddenState) -> int:
    """Minimum number of actions to complete the task with full knowledge (>= 0; _INF if impossible).

    A receptacle opened earlier in the plan stays open; a held non-goal object costs one ``move`` (it is put down at
    the next receptacle the plan visits)."""
    if satisfied(game, st):
        return 0
    held_goal = st.held is not None and st.objs[st.held].type == game.goal
    drop = 1 if (st.held is not None and not held_goal) else 0
    targets = [r for r, t in game.rtype.items() if t == game.target]
    apps = ([r for r, t in game.rtype.items() if t == TRANSFORM_APPLIANCE[game.kind]]
            if game.kind in TRANSFORM_APPLIANCE else [])
    goal_ix = [i for i, o in enumerate(st.objs) if i != st.held and o.type == game.goal]

    def op(r, extra):
        return 0 if (accessible(game, st, r) or r in extra) else 1

    def fetch_opts(loc, extra=frozenset(), exclude_ix=()):
        """(cost, place taken from, object index) of getting one goal object into the hand from loc."""
        out = []
        for i in goal_ix:
            if i in exclude_ix:
                continue
            for r in st.objs[i].places:
                out.append((_go(loc, r, game) + op(r, extra) + 1, r, i))
        return out

    def finish_one(loc, transformed, extra):
        """From holding a goal object at loc: cost to complete a single-object task."""
        best = _INF
        if game.kind == "look":
            for r in game.lamp_at:
                best = min(best, _go(loc, r, game) + (0 if st.lamp_on else 1))
            return best
        locs = [(0, loc)]
        if game.kind in TRANSFORM_APPLIANCE and not transformed:
            locs = [(_go(loc, a, game) + 1, a) for a in apps]
        for c0, l0 in locs:
            for t in targets:
                best = min(best, c0 + _go(l0, t, game) + op(t, extra) + 1)
        return best

    if game.kind != "two":
        best = _INF
        if held_goal:
            best = finish_one(st.loc, st.objs[st.held].transformed, frozenset())
        for c, r, i in fetch_opts(st.loc):
            best = min(best, drop + c + finish_one(r, st.objs[i].transformed, frozenset([r])))
        return best

    # two objects into the same receptacle of the target type
    best = _INF
    for t in targets:
        placed = [i for i in goal_ix if t in st.objs[i].places]
        need = 2 - len(placed)
        if need <= 0:
            return 0
        place_t = lambda loc, extra: _go(loc, t, game) + op(t, extra) + 1
        if need == 1:
            if held_goal:
                best = min(best, place_t(st.loc, frozenset()))
            for c, r, _i in fetch_opts(st.loc, exclude_ix=placed):
                best = min(best, drop + c + place_t(r, frozenset([r])))
            continue
        firsts = [(0, st.loc, None, frozenset())] if held_goal else []
        firsts += [(drop + c, r, i, frozenset([r])) for c, r, i in fetch_opts(st.loc, exclude_ix=placed)]
        for c1, l1, i1, ex1 in firsts:
            c1 += place_t(l1, ex1)
            ex1 = ex1 | {t}
            ex = tuple(placed) + ((i1,) if i1 is not None else ())
            for c2, r2, _i2 in fetch_opts(t, ex1, exclude_ix=ex):
                best = min(best, c1 + c2 + place_t(r2, ex1 | {r2}))
    return best


def state_after(game: Game, st: HiddenState, action: str, reply: str, verb: str | None) -> HiddenState:
    s2 = st.copy()
    if reply.strip() != NOTHING:
        apply_reply(s2, game, action, reply, verb)
    return s2


def action_regret(game: Game, st: HiddenState, action: str, reply: str, won: bool, verb: str | None) -> dict:
    """Regret of one action with its real reply: c(s') + 1 - c(s) actions (0: on a shortest full-information plan)."""
    c0 = cost_to_go(game, st)
    if won:
        c1 = 0
    elif reply.strip() == NOTHING:
        c1 = c0
    else:
        c1 = cost_to_go(game, state_after(game, st, action, reply, verb))
    reg = None if c0 >= _INF or c1 >= _INF else c1 + 1 - c0
    return {"c0": c0, "c1": c1, "regret": reg}


# ------------------------------------------------------------------------------------------------ matching


def room_set(history_text: str) -> set[str]:
    first = history_text.splitlines()[0] if history_text else ""
    return {f"{m[0]} {m[1]}" for m in _INST.findall(first)}


def match_games(games: list[dict], s1b_states: dict[str, list[dict]]) -> dict[str, Any]:
    """Map each Stage 1b game id to one ALFWorld game record.

    ``s1b_states[g]`` are that game's label records (history text, task line, candidate replies). Candidates: games of
    the split whose named receptacles equal the room listing and whose task (kind, goal, target) equals the task line's.
    Among them, the one whose simulated hidden contents agree with every content report in the longest history and in
    every candidate's reply. Returns the mapping, the number of candidates per id and the mismatch counts."""
    by_sig: dict[tuple, list[Game]] = defaultdict(list)
    for g in games:
        G = Game.from_record(g)
        by_sig[(frozenset(G.rtype), G.kind, G.goal, G.target)].append(G)
    out, diag = {}, {}
    for gid, recs in s1b_states.items():
        recs = sorted(recs, key=lambda r: int(r["state_idx"]))
        hist0 = recs[0]["history_text"]
        kind = task_kind(recs[0]["task_line"])
        goal, tgt = parse_task(recs[0]["task_line"])
        cands = by_sig.get((frozenset(room_set(hist0)), kind, goal, tgt), [])
        verb = kind if kind in TRANSFORM_APPLIANCE else None
        scores = []
        for G in cands:
            mm = 0
            for r in recs:
                st = replay_history(G, r["history_text"], verb)
                mm += content_mismatches(st) + st.inconsistencies
                for c in r["candidates"]:
                    if c.get("true_obs") and c["true_obs"].strip() != NOTHING:
                        s2 = state_after(G, st, c["action"], c["true_obs"], verb)
                        mm += content_mismatches(s2) - content_mismatches(st)
            scores.append((mm, G.key, G))
        scores.sort(key=lambda x: (x[0], x[1]))
        diag[gid] = {"n_candidates": len(cands), "mismatches": [s[0] for s in scores][:4]}
        ok = scores and (len(scores) == 1 or scores[1][0] > scores[0][0] or _same_world(scores[0][2], scores[1][2]))
        exact = bool(ok and scores[0][0] == 0)
        approx = bool(ok and not exact and scores[0][0] <= 2 and (len(scores) == 1 or scores[1][0] >= 10))
        if exact or approx:
            G = scores[0][2]
            G.coloc = infer_colocation(G, recs, verb)
            out[gid] = G
            diag[gid]["matched"] = scores[0][1]
            diag[gid]["exact"] = exact
        else:
            diag[gid]["matched"] = None
    return {"games": out, "diag": diag}


def _same_world(a: Game, b: Game) -> bool:
    """Two trials with identical initial contents are the same world for the oracle."""
    return sorted(a.objs, key=repr) == sorted(b.objs, key=repr) and a.lamp_at == b.lamp_at


def read_games(path: str, split: str = "valid_unseen") -> list[dict]:
    with open(path) as f:
        return [g for g in (json.loads(l) for l in f) if g["split"] == split and g.get("solvable")]


def iter_label_records(files: Iterable[str]) -> Iterable[dict]:
    for f in files:
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
