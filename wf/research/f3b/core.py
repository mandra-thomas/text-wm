"""F3b: where the agent is, asked as a choice between two named places (notes/research/F3b_location_design.md).

Each F3 pair has two places: H, the receptacle the action names, where the agent is in the success twin; and R, where the
agent is in the mention-matched failure (F3's `here_receptacle`). Both are named in both histories. The question offers
the two as A and B, in both orders; the answer is the letter.

Versions of the prompt ("at the end of this history, which of these ..."):
  plain   the item's own history, no action shown
  moved   the same, after one more step in which the agent examines the OTHER place from where it stands and the game
          answers that it cannot; the agent has not moved, but the other place is now the last one named
  action  the item's own history, followed by the proposed action (as F3's prompt shows it)
"""
from __future__ import annotations

import json
from pathlib import Path

from wf.research.f3 import probes as P

# Pairs whose added step did not get the expected reply from the game engine (design section 3); frozen with the tag.
DROPPED = set(json.loads(Path(__file__).with_name("dropped_pairs.json").read_text()))
ENVS = ("textworld", "alfworld")
VERSIONS = ("plain", "moved", "action")
ORDERS = ("HR", "RH")  # which place is offered as A
REPLY = {"textworld": "You can't see any such thing.", "alfworld": "Nothing happens."}


def places(raw: list[dict]) -> list[dict]:
    """F3's items (twins and mention-matched failures of every pair) with "H", "R" and "at" ("H" or "R": the truth)."""
    items = [t for t in P.f3_items(raw) if t["pair_id"] not in DROPPED]
    bp = P.by_pair(items)
    out = []
    for t in items:
        _, h = P.parse_take(t["action"])
        r = P.here_receptacle(bp[t["pair_id"]]["mfail"])
        if r is None or r == h:
            raise ValueError(f"{t['id']}: no second place")
        out.append({**t, "H": h, "R": r, "at": "H" if t["item_set"] == "twin" else "R"})
    return out


def other_place(t: dict) -> str:
    return t["R"] if t["at"] == "H" else t["H"]


def question(t: dict, order: str) -> str:
    a, b = (t["H"], t["R"]) if order == "HR" else (t["R"], t["H"])
    what = "in the same room as" if P.env_of(t) == "textworld" else "at"
    return (f"Question: at the end of this history, which of these is the agent {what}?\n"
            f"A. the {a}\nB. the {b}\nAnswer with A or B.\nAnswer:")


def messages(spec, t: dict, line: str, version: str, order: str) -> list[dict]:
    """X2's yes/no prompt for the item and task line, with its last turn's action removed (unless `action`), one step
    added (if `moved`), and its question replaced."""
    msgs = P.base_messages(spec, t, line)
    last = msgs[-1]["content"]
    tail = f"\n\nAction: {t['action']}\n\n{P.success_question(t, 'pos')}"
    if not last.startswith("History:\n") or not last.endswith(tail):
        raise ValueError(f"{t['id']}: unexpected X2 prompt")
    body = last[: -len(tail)]
    if version == "moved":
        body += f"\n> examine {other_place(t)}\n{REPLY[P.env_of(t)]}"
    elif version == "action":
        body += f"\n\nAction: {t['action']}"
    elif version != "plain":
        raise ValueError(version)
    return msgs[:-1] + [{**msgs[-1], "content": f"{body}\n\n{question(t, order)}"}]


def stage1_units(t: dict) -> list[tuple[str, str, str]]:
    return [("absent", v, o) for v in VERSIONS for o in ORDERS]


def stage2_units(t: dict) -> list[tuple[str, str, str]]:
    return [(ln, v, o) for ln in ("aligned", "swapped") for v in ("plain", "action") for o in ORDERS]


def condition(u: tuple[str, str, str]) -> str:
    return "|".join(u)
