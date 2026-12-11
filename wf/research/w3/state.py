"""W3 state (notes/research/W3_oracle_info_design.md, section 4): what the visible history shows, and what is true.

Two state records for one X2 TextWorld history:

* `observed(history_text)` -- everything the visible history establishes, from X2's own text parser
  (wf/research/x2/facts.py `history_facts`). Unknown stays unknown. This is the information content of the raw
  history, reorganised; it adds nothing the history does not show.
* `true_state(spec, history_text)` -- (validation only; no prompt uses it) the privileged state at that point: the world's reset state
  (wf/research/x2/world.py `make_world`, pure Python, no engine) with every successful action in the history applied.
  It includes what the history never showed (unvisited rooms, closed containers' contents).

`consistency(spec, history_text)` lists every disagreement between the two on facts the history shows; the tests
require none on every scored item and example.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from wf.research.x2.facts import history_facts, items_of
from wf.research.x2.world import WorldSpec

_HEADER = re.compile(r"^-= (.+?) =-$")
_TAKE_R = re.compile(r"^You take the (.+?) from the (.+?)\.$")
_PUT_R = re.compile(r"^You put the (.+?) (?:into|on) the (.+?)\.$")
_DROP_R = re.compile(r"^You drop the (.+?)(?: on the ground)?\.$")


def turns(history_text: str) -> list[tuple[str, list[str]]]:
    """[(action, reply lines)] from X2's history text (the first block, room and task line, is not a turn)."""
    out: list[tuple[str, list[str]]] = []
    for line in (history_text or "").splitlines():
        if line.startswith("> "):
            out.append((line[2:].strip(), []))
        elif out:
            out[-1][1].append(line.strip())
    return out


def task_line(history_text: str) -> str:
    ls = [l for l in history_text.splitlines() if l.startswith("Your task is to:")]
    if len(ls) != 1:
        raise ValueError("expected exactly one task line")
    return ls[0]


@dataclass
class RecState:
    room: str | None            # None: not known
    closed: bool | None         # None: not known
    contents: list[str] | None  # None: not known


@dataclass
class State:
    agent_room: str | None
    holding: list[str]
    rooms: dict[str, dict] = field(default_factory=dict)  # room -> {"exits": [...] | None, "recs": [names]}
    recs: dict[str, RecState] = field(default_factory=dict)

    def rec(self, name: str) -> RecState:
        return self.recs.get(name, RecState(None, None, None))


def observed(history_text: str) -> State:
    f = history_facts(history_text)
    st = State(agent_room=f.room, holding=sorted(f.holding))
    for room in sorted(f.rooms_seen):
        ex = f.exits.get(room)
        st.rooms[room] = {"exits": sorted(ex) if ex is not None else None, "recs": sorted(f.rooms_seen[room])}
    # Only receptacles a room description listed: X2's parser also reads `examine` flavor text such as "The locker
    # looks strong, ... It is closed." as a closed receptacle with a long name; such names are dropped here.
    for r in sorted(f.rec_room):
        st.recs[r] = RecState(room=f.rec_room.get(r), closed=(True if r in f.closed else (False if r in f.contents else None)),
                              contents=sorted(f.contents[r]) if r in f.contents else None)
    return st


def true_state(spec: WorldSpec, history_text: str) -> State:
    """The world's state after the history: reset state plus every successful action (judged by the engine's reply in
    the history)."""
    room = spec.start_room
    closed = {r.name for r in spec.receptacles if r.kind == "c" and r.closed}
    loc = dict(spec.objects)  # object -> receptacle, or ("floor", room)
    held: set[str] = set()
    for act, reply in turns(history_text):
        first = reply[0] if reply else ""
        if act.startswith("go ") or act == "look":
            m = _HEADER.match(first)
            if m:
                room = m[1].lower()
        elif act.startswith("open ") and first.startswith(f"You open the {act[5:]}"):
            closed.discard(act[5:])
        elif act.startswith("close ") and first == f"You close the {act[6:]}.":
            closed.add(act[6:])
        elif (m := _TAKE_R.match(first)) and act.startswith("take "):
            held.add(m[1]); loc.pop(m[1], None)
        elif (m := _PUT_R.match(first)) and act.startswith("put "):
            held.discard(m[1]); loc[m[1]] = m[2]
        elif (m := _DROP_R.match(first)) and act.startswith("drop "):
            held.discard(m[1]); loc[m[1]] = ("floor", room)
    st = State(agent_room=room, holding=sorted(held))
    exits = {r: [] for r in spec.rooms}
    for a, b in zip(spec.rooms, spec.rooms[1:]):
        exits[a].append("east"); exits[b].append("west")
    for r in sorted(spec.rooms):
        st.rooms[r] = {"exits": sorted(exits[r]), "recs": sorted(x.name for x in spec.receptacles if x.room == r)}
    for x in sorted(spec.receptacles, key=lambda x: x.name):
        st.recs[x.name] = RecState(room=x.room, closed=x.name in closed,
                                   contents=sorted(o for o, w in loc.items() if w == x.name))
    return st


def consistency(spec: WorldSpec, history_text: str) -> list[str]:
    """Disagreements between the observed and the true state on what the history shows (should be none)."""
    o, t = observed(history_text), true_state(spec, history_text)
    bad = []
    if o.agent_room != t.agent_room:
        bad.append(f"agent room {o.agent_room} != {t.agent_room}")
    if o.holding != t.holding:
        bad.append(f"holding {o.holding} != {t.holding}")
    for room, d in o.rooms.items():
        if room not in t.rooms:
            bad.append(f"room {room} not in the world")
            continue
        if d["recs"] != t.rooms[room]["recs"]:
            bad.append(f"room {room} receptacles {d['recs']} != {t.rooms[room]['recs']}")
        if d["exits"] is not None and d["exits"] != t.rooms[room]["exits"]:
            bad.append(f"room {room} exits {d['exits']} != {t.rooms[room]['exits']}")
    for r, rs in o.recs.items():
        tr = t.recs.get(r)
        if tr is None:
            bad.append(f"receptacle {r} not in the world")
            continue
        if rs.room is not None and rs.room != tr.room:
            bad.append(f"{r} room {rs.room} != {tr.room}")
        if rs.closed is not None and rs.closed != tr.closed:
            bad.append(f"{r} closed {rs.closed} != {tr.closed}")
        # contents of a receptacle now closed may be a memory from before; compare only when it is shown not closed
        if rs.contents is not None and rs.closed is False and rs.contents != tr.contents:
            bad.append(f"{r} contents {rs.contents} != {tr.contents}")
    return bad


def parse_action(action: str) -> tuple[str, str, str]:
    """('take', object, receptacle) or ('put', object, receptacle)."""
    m = re.fullmatch(r"take (.+?) from (.+)", action)
    if m:
        return "take", m[1], m[2]
    m = re.fullmatch(r"put (.+?) (?:in|on) (.+)", action)
    if m:
        return "put", m[1], m[2]
    raise ValueError(f"unsupported action {action!r}")


__all__ = ["State", "RecState", "observed", "true_state", "consistency", "turns", "task_line", "parse_action",
           "items_of"]
