"""FM information check (notes/research/FM_design.md section 5): an independent reader that recovers X2's canonical
history text from a rendered prompt, written without importing the renderer (wf/research/fm/render.py).

`recover(prompt_text)` takes the query text of a prompt (the user turn in a chat format, or the whole document in the
plain format), finds the history block (between the last 'History:' and the last 'Action:'), detects the banner, the
layout, the room-block style and where the task line stands, and rewrites the history in X2's own text: the room
block in X2's sentences, the task line after it, then '> action' and the observation for each turn. The check is that
this text equals the item's history text with the same task line, and that X2's text-only state reader
(wf/research/x2/facts.history_facts) returns the same state from both.
"""
from __future__ import annotations

import re

BANNER_LINE = "-= Welcome to TextWorld! =-"
TASK = "Your task is to:"
_TERSE = re.compile(r"^\[([a-z]+)\] (.+)$")
_TURN = re.compile(r"^Turn (\d+)$")


def _art(w: str) -> str:
    return ("an " if w[0] in "aeiou" else "a ") + w


def _join(ws: list[str]) -> str:
    ws = [_art(w) for w in ws]
    return ws[0] if len(ws) == 1 else ", ".join(ws[:-1]) + " and " + ws[-1]


def terse_to_full(line: str) -> str:
    """'[kitchen] box: empty; chest: contains pen, soap; table: on it apple; exits: east, west' -> X2's sentences."""
    m = _TERSE.match(line)
    if not m:
        raise ValueError(f"not a terse room line: {line!r}")
    room, fields = m[1], m[2].split("; ")
    if not fields[-1].startswith("exits: "):
        raise ValueError(f"terse line without exits: {line!r}")
    exits = fields[-1][len("exits: "):]
    out_recs, names = [], []
    for f in fields[:-1]:
        name, _, rest = f.partition(": ")
        names.append(name)
        if rest == "closed":
            out_recs.append(f"The {name} is closed.")
        elif rest == "empty":
            out_recs.append(f"The {name} is empty.")
        elif rest.startswith("contains "):
            out_recs.append(f"The {name} contains {_join(rest[len('contains '):].split(', '))}.")
        elif rest.startswith("on it "):
            out_recs.append(f"On the {name}, you see {_join(rest[len('on it '):].split(', '))}.")
        else:
            raise ValueError(f"unknown terse field {f!r}")
    ex = "There is no exit." if exits == "none" else f"You can go {' or '.join(exits.split(', '))}."
    return "\n".join([f"-= {room.capitalize()} =-", f"You are in the {room}. You see {_join(names)}."] + out_recs + [ex])


def _obs_to_x2(lines: list[str]) -> str:
    if len(lines) == 1 and _TERSE.match(lines[0]):
        return terse_to_full(lines[0])
    return "\n".join(lines)


def history_block(query: str) -> tuple[str, str]:
    """(history block, queried action) from a query text."""
    head, sep, rest = query.rpartition("\nHistory:\n")
    if not sep:
        if not query.startswith("History:\n"):
            raise ValueError("no history block")
        rest = query[len("History:\n"):]
    hist, sep2, tail = rest.rpartition("\n\nAction: ")
    if not sep2:
        raise ValueError("no queried action")
    return hist, tail.split("\n", 1)[0]


def recover(query: str) -> dict:
    """The canonical X2 history text, the task line(s) as found, and what was detected."""
    hist, action = history_block(query)
    lines = hist.split("\n")
    banner = bool(lines) and lines[0] == BANNER_LINE
    if banner:
        lines = lines[1:]
    lines = [ln for ln in lines if ln != ""] if banner else lines  # the console look separates blocks by blank lines
    task_idx = [i for i, ln in enumerate(lines) if ln.startswith(TASK)]
    tasks = [lines[i] for i in task_idx]
    if not tasks or len(set(tasks)) != 1:
        raise ValueError("task line missing or differing between its copies")
    body = [ln for ln in lines if not ln.startswith(TASK)]
    numbered = bool(body) and _TURN.match(body[0]) is not None
    turns: list[tuple[str | None, list[str]]] = []
    if numbered:
        cur_a, cur_o, k = None, None, -1
        for ln in body:
            m = _TURN.match(ln)
            if m:
                if cur_o is not None:
                    turns.append((cur_a, cur_o))
                k += 1
                if int(m[1]) != k:
                    raise ValueError("turn numbers out of order")
                cur_a, cur_o = None, None
            elif ln.startswith("Action: ") and cur_o is None and cur_a is None and k > 0:
                cur_a = ln[len("Action: "):]
            elif ln.startswith("Observation: ") and cur_o is None:
                cur_o = [ln[len("Observation: "):]]
            elif cur_o is not None:
                cur_o.append(ln)
            else:
                raise ValueError(f"unexpected line in a numbered turn: {ln!r}")
        turns.append((cur_a, cur_o))
    else:
        cur_a, cur_o = None, []
        for ln in body:
            if ln.startswith("> "):
                turns.append((cur_a, cur_o))
                cur_a, cur_o = ln[2:], []
            else:
                cur_o.append(ln)
        turns.append((cur_a, cur_o))
    if turns[0][0] is not None or any(a is None for a, _ in turns[1:]):
        raise ValueError("turn structure not recovered")
    # where the task line stood: after the initial observation, after the last turn, or both
    n_first = len(turns[0][1]) + (1 if numbered else 0)  # the initial observation's lines (and 'Turn 0')
    pos = set()
    for i in task_idx:
        before = [ln for ln in lines[:i] if not ln.startswith(TASK)]
        pos.add("top" if len(before) == n_first else "end" if len(before) == len(body) else "middle")
    out = [_obs_to_x2(turns[0][1]), tasks[0]]
    for a, o in turns[1:]:
        out += [f"> {a}", _obs_to_x2(o)]
    terse = any(len(o) == 1 and _TERSE.match(o[0]) for _, o in turns)
    return {"history_text": "\n".join(out), "task_line": tasks[0], "n_task_copies": len(tasks), "action": action,
            "banner": banner, "numbered": numbered, "terse": terse, "task_positions": sorted(pos)}


def state_equal(a: str, b: str) -> bool:
    """X2's text-only state reader returns the same state from both texts."""
    from wf.research.x2.facts import history_facts

    fa, fb = history_facts(a), history_facts(b)
    return vars(fa) == vars(fb)
