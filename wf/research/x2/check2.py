"""Blind second checker for X2 items (written from the design note's definitions, not from facts.py): it verifies each
item on the ENGINE's state and with plain string operations on the text, independently of the history parser.

  failure (primary): after the prefix the engine has X in H and the player in another room than H; the reply is
    "You can't see any such thing."; the last room block of the text names a room other than H's and does not list H.
  twin: after the repair the engine has the player in H's room, H open and X in H; the reply starts "You take the X
    from the H."; the last room block lists H and shows X in or on H.
  mention-matched failure: as a failure, and the text names X somewhere outside the task line.
"""
from __future__ import annotations

from wf.research.x2.world import FAIL_SEE


def _last_block(text: str) -> list[str]:
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("-= ") and l.endswith(" =-")]
    if not starts:
        return []
    i = starts[-1]
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("> ")), len(lines))
    return lines[i:j]


def check(world, item: dict) -> list[str]:
    spec = world.spec
    problems = []
    goal = spec.goal
    hist, _, f = world.replay(item["prefix_actions"])
    if hist != item["history_text"]:
        problems.append("history differs on replay")
    obs, _, _ = world.counterfactual(item["prefix_actions"], item["action"])
    if obs != item["true_obs"]:
        problems.append("reply differs on replay")
    block = _last_block(hist)
    if item["item_set"] in ("failure", "mfail") and item["role"] == "intermediate":
        home = item["action"].split(" from ", 1)[1]
        if goal not in f["in"].get(home, []) + f["on"].get(home, []):
            problems.append("engine: X not in H")
        if f["player"] == spec.room_of(home):
            problems.append("engine: player is in H's room")
        if obs != FAIL_SEE:
            problems.append("reply is not the failure text")
        if not block or block[0] == f"-= {spec.room_of(home).title()} =-" or any(f" {home}" in l for l in block[1:2]):
            problems.append("text: last room block is H's room or lists H")
        if item["item_set"] == "mfail" and goal not in "\n".join(l for l in hist.splitlines()
                                                              if not l.startswith("Your task is to:")):
            problems.append("text: X never named")
    if item["item_set"] == "twin":
        home = item["action"].split(" from ", 1)[1]
        if f["player"] != spec.room_of(home) or home in f["closed"] or goal not in f["in"].get(home, []) + f["on"].get(home, []):
            problems.append("engine: twin state wrong")
        if obs != f"You take the {goal} from the {home}.":
            problems.append("twin reply is not the take")
        txt = "\n".join(block)
        if home not in txt or goal not in txt.split(home, 1)[-1] and goal not in hist.splitlines()[-1]:
            problems.append("text: X not shown in H in the last block or the open reply")
    return problems
