"""FM renderings (notes/research/FM_design.md): one X2 TextWorld history, rendered in several formats that carry the
same information.

A history is parsed once into a structure (`History`): the initial room block, the task line, and the turns
(action, observation). A room block (the initial observation, and the reply to a successful `go` or to `look`) is
parsed into a `Room` (name, receptacles in order with their state and visible contents, exits). Every other
observation is the engine's own reply and is never changed.

A format (`Fmt`) fixes:
  wrapper  "chat"  the model's chat template (X2's messages: system, three examples, the query), or
           "plain" the same strings as one plain-text document after the document-start token;
  rooms    "full"  X2's sentence template for room blocks, or
           "terse" one line per room block ("[kitchen] box: empty; chest: contains pen; ...; exits: east");
  chrome   "none"  X2's layout (lines joined by single newlines), or
           "tw"    TextWorld's console look: the banner "-= Welcome to TextWorld! =-" and a blank line between the
                   blocks (initial observation, task line, each turn);
  task     "top"   the task line right after the initial observation (X2), "end" right after the last turn, or
           "both"  in both places;
  layout   "transcript"  "> action" then the observation (X2), or
           "numbered"    "Turn k" / "Action: ..." / "Observation: ..." blocks;
  think    Qwen chat only: True keeps the empty think block that Qwen's template writes with thinking off (X2), False
           renders with the thinking-on template (no block);
  examples True keeps X2's three examples; False drops them (system text and query only).
X2's own format is Fmt("chat", "full", "none", "top", "transcript", True, True); for it, `chat_messages` returns exactly
X2's messages (wf/research/x2/prompts.py arm_messages); a test checks this for every item and line.

The independent parser for the information check is wf/research/fm/parse.py; it does not import this module.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

TASK_PREFIX = "Your task is to:"
BANNER = "-= Welcome to TextWorld! =-"
_NAME = r"[a-z]+"
_HEADER = re.compile(r"^-= (.+?) =-$")
_ROOM = re.compile(rf"^You are in the ({_NAME})\. You see (.+)\.$")
_CLOSED = re.compile(rf"^The ({_NAME}) is closed\.$")
_EMPTY = re.compile(rf"^The ({_NAME}) is empty\.$")
_CONTAINS = re.compile(rf"^The ({_NAME}) contains (.+)\.$")
_ON = re.compile(rf"^On the ({_NAME}), you see (.+)\.$")
_EXITS = re.compile(r"^You can go (.+)\.$")
_NO_EXIT = "There is no exit."


@dataclass(frozen=True)
class Fmt:
    wrapper: str = "chat"
    rooms: str = "full"
    chrome: str = "none"
    task: str = "top"
    layout: str = "transcript"
    think: bool = True
    examples: bool = True

    def __post_init__(self):
        ok = (self.wrapper in ("chat", "plain") and self.rooms in ("full", "terse") and self.chrome in ("none", "tw")
              and self.task in ("top", "end", "both") and self.layout in ("transcript", "numbered")
              and isinstance(self.think, bool) and isinstance(self.examples, bool))
        if not ok or (self.wrapper == "plain" and not self.think):
            raise ValueError(f"bad format {self}")

    def key(self) -> str:
        return "|".join(f"{k}={v}" for k, v in asdict(self).items())


X2_FMT = Fmt()


# ---------------- parsing X2's text into structures ----------------

@dataclass
class Rec:
    name: str
    state: str  # "closed" | "empty" | "contains" | "on"
    objects: list[str] = field(default_factory=list)


@dataclass
class Room:
    name: str
    recs: list[Rec]
    exits: list[str]


@dataclass
class History:
    first: Room
    task: str
    turns: list[tuple[str, object]]  # (action, Room | str)


def _names(listing: str) -> list[str]:
    """'a pen and a soap' / 'a pen, a cup and a soap' -> ['pen', 'cup', 'soap'], refusing anything else."""
    parts = re.split(r", | and ", listing)
    out = []
    for p in parts:
        m = re.fullmatch(rf"(an?) ({_NAME})", p)
        if not m or m[1] != _article(m[2]):
            raise ValueError(f"cannot read listing {listing!r}")
        out.append(m[2])
    return out


def _article(name: str) -> str:
    return "an" if name[0] in "aeiou" else "a"


def _listing(names: list[str]) -> str:
    """X2's _list (wf/research/x2/world.py) for names already in its order (sorted)."""
    names = [f"{_article(n)} {n}" for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def parse_room(lines: list[str]) -> Room:
    """X2's room block (world.render_room) -> Room; refuses any line it does not recognise."""
    if len(lines) < 3:
        raise ValueError(f"short room block {lines!r}")
    h, r = _HEADER.match(lines[0]), _ROOM.match(lines[1])
    if not h or not r or h[1] != r[1].title():
        raise ValueError(f"bad room header {lines[:2]!r}")
    listed = _names(r[2])
    body, last = lines[2:-1], lines[-1]
    recs = []
    for ln in body:
        for pat, state in ((_CLOSED, "closed"), (_EMPTY, "empty"), (_CONTAINS, "contains"), (_ON, "on")):
            m = pat.match(ln)
            if m:
                recs.append(Rec(m[1], state, _names(m[2]) if state in ("contains", "on") else []))
                break
        else:
            raise ValueError(f"unknown room line {ln!r}")
    if [x.name for x in recs] != listed:
        raise ValueError(f"receptacle lines {[x.name for x in recs]} differ from the listing {listed}")
    if last == _NO_EXIT:
        exits = []
    else:
        m = _EXITS.match(last)
        if not m:
            raise ValueError(f"bad exits line {last!r}")
        exits = m[1].split(" or ")
    return Room(r[1], recs, exits)


def full_room(room: Room) -> str:
    """Room -> X2's text (inverse of parse_room)."""
    lines = [f"-= {room.name.title()} =-", f"You are in the {room.name}. You see {_listing([x.name for x in room.recs])}."]
    for x in room.recs:
        if x.state == "closed":
            lines.append(f"The {x.name} is closed.")
        elif x.state == "empty":
            lines.append(f"The {x.name} is empty.")
        elif x.state == "contains":
            lines.append(f"The {x.name} contains {_listing(x.objects)}.")
        else:
            lines.append(f"On the {x.name}, you see {_listing(x.objects)}.")
    lines.append(f"You can go {' or '.join(room.exits)}." if room.exits else _NO_EXIT)
    return "\n".join(lines)


def terse_room(room: Room) -> str:
    """Room -> one line: '[kitchen] box: empty; cabinet: closed; chest: contains pen, soap; table: on it apple;
    exits: east, west' (exits: none when there is none). Every fact of the full block is kept: the room, every
    receptacle in the same order, closed or empty, the contents with 'contains' for a container and 'on it' for a
    supporter (the full block's 'The X contains' and 'On the X, you see'), and the exits."""
    parts = []
    for x in room.recs:
        if x.state in ("closed", "empty"):
            parts.append(f"{x.name}: {x.state}")
        else:
            parts.append(f"{x.name}: {'contains' if x.state == 'contains' else 'on it'} {', '.join(x.objects)}")
    parts.append(f"exits: {', '.join(room.exits) if room.exits else 'none'}")
    return f"[{room.name}] " + "; ".join(parts)


def parse_history(text: str) -> History:
    """X2's history text -> History. The initial block runs to the task line; each turn is a '> action' line and the
    observation lines up to the next '> ' line; an observation whose first line is a room header is a room block."""
    lines = text.split("\n")
    ti = [i for i, ln in enumerate(lines) if ln.startswith(TASK_PREFIX)]
    if len(ti) != 1:
        raise ValueError("expected exactly one task line")
    first = parse_room(lines[: ti[0]])
    turns: list[tuple[str, object]] = []
    cur: list[str] | None = None
    act = None
    for ln in lines[ti[0] + 1:] + ["> __end__"]:
        if ln.startswith("> "):
            if act is not None:
                if not cur:
                    raise ValueError(f"turn {act!r} has no observation")
                turns.append((act, parse_room(cur) if _HEADER.match(cur[0]) else "\n".join(cur)))
            act, cur = ln[2:], []
        else:
            if act is None:
                raise ValueError(f"text between the task line and the first action: {ln!r}")
            cur.append(ln)
    return History(first, lines[ti[0]], turns)


def x2_history_text(h: History) -> str:
    """History -> X2's text (inverse of parse_history)."""
    out = [full_room(h.first), h.task]
    for a, o in h.turns:
        out += [f"> {a}", full_room(o) if isinstance(o, Room) else o]
    return "\n".join(out)


# ---------------- rendering in a format ----------------

def _obs(o, fmt: Fmt) -> str:
    if isinstance(o, Room):
        return full_room(o) if fmt.rooms == "full" else terse_room(o)
    return o


def render_history(h: History, task_line: str, fmt: Fmt) -> str:
    """The history block of one prompt, with `task_line` in place of the item's own."""
    if not task_line.startswith(TASK_PREFIX) or "\n" in task_line:
        raise ValueError(f"bad task line {task_line!r}")
    first = _obs(h.first, fmt)
    if fmt.layout == "numbered":
        first = "Turn 0\nObservation: " + first
        turns = [f"Turn {k}\nAction: {a}\nObservation: {_obs(o, fmt)}" for k, (a, o) in enumerate(h.turns, 1)]
    else:
        turns = [f"> {a}\n{_obs(o, fmt)}" for a, o in h.turns]
    blocks = [first] + ([task_line] if fmt.task in ("top", "both") else []) + turns + \
        ([task_line] if fmt.task in ("end", "both") else [])
    if fmt.chrome == "tw":
        return "\n\n".join([BANNER] + blocks)
    return "\n".join(blocks)


# ---------------- prompts ----------------

def _turn(h: str, act: str) -> str:
    return f"History:\n{h}\n\nAction: {act}\n\nNext observation:"


def line_for(t: dict, line: str) -> str:
    from wf.research.x2.prompts import NEUTRAL_LINE

    return {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "neutral": NEUTRAL_LINE}[line]


def query_text(t: dict, line: str, fmt: Fmt) -> str:
    """The query turn: the item's history in the format, the action, and X2's yes/no question."""
    from wf.research.x2.prompts import yn_question

    q = _turn(render_history(parse_history(t["history_text"]), line_for(t, line), fmt), t["action"])
    return q[: -len("Next observation:")] + yn_question(t["candidates"]["o_minus"])


def examples(fmt: Fmt) -> list[tuple[str, str]]:
    """X2's three examples (x2_fewshot.json), their histories rendered in the format: (user text, observation)."""
    from wf.research.x2.prompts import fewshot

    if not fmt.examples:
        return []
    out = []
    for ex in fewshot():
        h = parse_history(ex["history"])
        out.append((_turn(render_history(h, h.task, fmt), ex["action"]), ex["observation"]))
    return out


def chat_messages(t: dict, line: str, fmt: Fmt, system_mode: str = "native") -> list[dict[str, str]]:
    """X2's message layout (system, three example turns, the query) with every history in the format."""
    from wf.families import fold_system
    from wf.research.x2.prompts import SYSTEM

    if fmt.wrapper != "chat":
        raise ValueError("chat_messages needs a chat format")
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, o in examples(fmt):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": o}]
    msgs.append({"role": "user", "content": query_text(t, line, fmt)})
    return fold_system(msgs) if system_mode == "fold" else msgs


PLAIN_SEP = "\n\n"


def plain_text(t: dict, line: str, fmt: Fmt) -> str:
    """The same strings as one document: the system text, each example as its user text, a space and its observation,
    then the query, separated by blank lines. The answer is read as the next token after 'Answer:'."""
    from wf.research.x2.prompts import SYSTEM

    if fmt.wrapper != "plain":
        raise ValueError("plain_text needs a plain format")
    parts = [SYSTEM] + [f"{u} {o}" for u, o in examples(fmt)] + [query_text(t, line, fmt)]
    return PLAIN_SEP.join(parts)
