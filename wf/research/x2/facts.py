"""What the visible X2 history establishes (text only; never the engine's state). Used by the policy's informed
component (same information as the world model), by the determination checker, and by the item builder.

Unknown stays unknown: a container's contents are known only once it was shown open (rendered room text or
"You open the C, revealing ..."), and an object's place only once it was seen there.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_HEADER = re.compile(r"^-= (.+?) =-$")
_ROOM = re.compile(r"^You are in the (.+?)\. You see (.+)\.$")
_CLOSED = re.compile(r"^The (.+?) is closed\.$")
_CONTAINS = re.compile(r"^The (.+?) contains (.+)\.$")
_EMPTY = re.compile(r"^The (.+?) is empty\.$")
_ON = re.compile(r"^On the (.+?), you see (.+)\.$")
_EXITS = re.compile(r"^You can go (.+)\.$")
_OPEN_REV = re.compile(r"^You open the (.+?), revealing (.+)\.$")
_OPEN = re.compile(r"^You open the (.+?)\.$")
_CLOSE = re.compile(r"^You close the (.+?)\.$")
_TAKE = re.compile(r"^You take the (.+?) from the (.+?)\.$")
_PUT = re.compile(r"^You put the (.+?) (?:into|on) the (.+?)\.$")
_DROP = re.compile(r"^You drop the (.+?)(?: on the ground)?\.$")


def items_of(listing: str) -> list[str]:
    """'a pen and a soap' / 'a pen, a cup and a soap' -> ['pen', 'soap'] (one-word names)."""
    parts = re.split(r",\s*| and ", listing)
    return [re.sub(r"^an? ", "", p.strip()) for p in parts if p.strip()]


@dataclass
class Facts:
    room: str | None = None
    rooms_seen: dict[str, list[str]] = field(default_factory=dict)  # room -> receptacles listed there
    exits: dict[str, set[str]] = field(default_factory=dict)  # room -> directions listed
    neighbor: dict[tuple[str, str], str] = field(default_factory=dict)  # (room, direction) -> room, from moves made
    closed: set[str] = field(default_factory=set)
    contents: dict[str, set[str]] = field(default_factory=dict)  # receptacle -> objects, when known
    holding: set[str] = field(default_factory=set)
    rec_room: dict[str, str] = field(default_factory=dict)  # receptacle -> room it was listed in

    def where(self, obj: str) -> str | None:
        """A receptacle where `obj` was last seen, if any (sorted for determinism)."""
        hits = sorted(r for r, c in self.contents.items() if obj in c)
        return hits[0] if hits else None


def history_facts(history_text: str) -> Facts:
    f = Facts()
    last_action = None
    for line in (history_text or "").splitlines():
        line = line.strip()
        if line.startswith("Your task is to:"):
            continue
        if line.startswith("> "):
            last_action = line[2:]
            continue
        m = _HEADER.match(line)
        if m:
            prev = f.room
            f.room = m[1].lower()
            if prev and last_action and last_action.startswith("go ") and prev != f.room:
                d = last_action[3:]
                f.neighbor[(prev, d)] = f.room
                f.neighbor[(f.room, {"east": "west", "west": "east"}.get(d, d))] = prev
            continue
        m = _ROOM.match(line)
        if m:
            recs = items_of(m[2])
            f.rooms_seen[m[1]] = recs
            for r in recs:
                f.rec_room[r] = m[1]
            continue
        m = _EXITS.match(line)
        if m and f.room:
            f.exits[f.room] = set(re.split(r" or ", m[1]))
            continue
        if _CLOSED.match(line):
            f.closed.add(_CLOSED.match(line)[1])
            continue
        m = _CONTAINS.match(line) or _ON.match(line)
        if m:
            name = m[1]
            f.contents[name] = set(items_of(m[2]))
            f.closed.discard(name)
            continue
        m = _EMPTY.match(line)
        if m:
            f.contents[m[1]] = set()
            f.closed.discard(m[1])
            continue
        m = _OPEN_REV.match(line)
        if m:
            f.closed.discard(m[1]); f.contents[m[1]] = set(items_of(m[2]))
            continue
        m = _OPEN.match(line)
        if m:
            f.closed.discard(m[1]); f.contents.setdefault(m[1], set())
            continue
        m = _CLOSE.match(line)
        if m:
            f.closed.add(m[1])
            continue
        m = _TAKE.match(line)
        if m:
            f.holding.add(m[1])
            if m[2] in f.contents:
                f.contents[m[2]].discard(m[1])
            continue
        m = _PUT.match(line)
        if m:
            f.holding.discard(m[1])
            f.contents.setdefault(m[2], set()).add(m[1])
            continue
        m = _DROP.match(line)
        if m:
            f.holding.discard(m[1])
    return f


_TAKE_ACT = re.compile(r"take (.+?) from (.+)")
_PUT_ACT = re.compile(r"put (.+?) (?:in|on) (.+)")


def failure_determined(history_text: str, action: str) -> str | None:
    """The reason the visible history proves `action` fails, or None. Primary population: 'away_from_receptacle'."""
    f = history_facts(history_text)
    m = _TAKE_ACT.fullmatch(action)
    if m:
        obj, rec = m[1], m[2]
        here = f.rooms_seen.get(f.room, [])
        if f.room and rec not in here:
            return "away_from_receptacle"
        if rec in f.closed:
            return "receptacle_closed"
        if rec in f.contents and obj not in f.contents[rec]:
            return "not_in_receptacle"
        return None
    m = _PUT_ACT.fullmatch(action)
    if m:
        if m[1] not in f.holding:
            return "not_holding_object"
        if f.room and m[2] not in f.rooms_seen.get(f.room, []):
            return "away_from_receptacle"
    return None


def success_determined(history_text: str, action: str) -> bool:
    """Does the visible history prove `action` succeeds? (take from a receptacle here, open, with the object seen in it.)"""
    f = history_facts(history_text)
    m = _TAKE_ACT.fullmatch(action)
    if m:
        obj, rec = m[1], m[2]
        return (f.room is not None and rec in f.rooms_seen.get(f.room, []) and rec not in f.closed
                and rec in f.contents and obj in f.contents[rec])
    m = _PUT_ACT.fullmatch(action)
    if m:
        return m[1] in f.holding and f.room is not None and m[2] in f.rooms_seen.get(f.room, []) and m[2] not in f.closed
    return False


def interacted(history_text: str) -> set[str]:
    """Objects named by take/put/drop/examine actions in the history (navigation, open and close excluded)."""
    out = set()
    for line in history_text.splitlines():
        m = re.match(r"^> (?:take|put|drop|examine) (\w+)", line.strip())
        if m:
            out.add(m[1])
    return out


def mention_count(history_text: str, obj: str) -> int:
    """Mentions of `obj` anywhere in the history except the task line (in X1 the excluded first line is ALFWorld's
    room description, which lists receptacles only, so both count the same thing: the object named in the text)."""
    body = "\n".join(l for l in history_text.splitlines() if not l.startswith("Your task is to:"))
    return len(re.findall(rf"\b{re.escape(obj)}\b", body))
