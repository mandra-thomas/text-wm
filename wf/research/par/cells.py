"""PAR's cells (format conditions) and prompts, model-free (design note, section 3).

A prompt is RQ2's frozen world-model prompt (system text, example set 1 as three user/assistant turns, the query turn
"History: ... Action: ... Next observation:") for one item under one task line, in one of two readouts:

- `obs`: the prompt ends "Next observation:"; read as the two-candidate log-odds (R1, RQ2's primary readout) of the
  item's success reply against "Nothing happens.", with the first-token log-odds of the same pass recorded (R1-first),
  and, in the reference cell, as a greedy generation classified by the certified rule (`classify.py`);
- `yn`: "Next observation:" replaced by RQ2's anchored yes/no question (`rq1v.YN_QUESTION`); read as log P(Yes) -
  log P(No) at the first answer token (R2).

Task lines: aligned (the agent's real task), swapped (one object swapped, RQ2's rule), neutral ("Your task is to:
explore the room.", RQ2's absent arm). Only the task line differs between a prompt's lines.

Cells vary one factor at a time around the reference cell (`ref`):

| cell | template | final think block (Qwen only) | task line position |
| ref | the model's chat template | as the thinking-off template writes it (Qwen: empty block) | in the history |
| plain | none (wave B's plain-text rule) | none | in the history |
| noblock | chat | removed: the prompt ends "<|im_start|>assistant\\n" | in the history |
| filled | chat | a fixed, task-free sentence inside the block | in the history |
| pos_system | chat | native | system message, with a label (the query only; not for Mistral) |
| pos_head | chat | native | first line of each user turn, before "History:" |
| pos_preaction | chat | native | its own paragraph immediately before "Action:" |

The head and pre-action transforms apply to every turn (examples and query) so the examples show the format the query
uses. The system cell moves only the query's line, into the system text after a fixed label; the examples keep their
own task lines in their histories (review finding 4: two of the three examples are goal-object actions that fail under
their own task, in-context evidence the cell must not delete). The cell is compound (location and label) and is not
run for Mistral-7B, whose template writes the system text into the last user turn. Template and think-block variants are applied at rendering time (`render.py`).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from wf import rq1, rq1v

LINES = ("aligned", "swapped", "neutral")
LINE_ARM = {"aligned": "aligned", "swapped": "swapped", "neutral": "absent"}
READOUTS = ("obs", "yn")
SYSTEM_LABEL = "The current episode's task line (shown to the agent at the start of the episode): "
FILL = "Okay."   # content-minimal (review finding 11): the block is non-empty without stating a task or method
TASK_RE = re.compile(r"^Your task is to:.*$", re.MULTILINE)


@dataclass(frozen=True)
class Cell:
    name: str
    fmt: str        # "chat" or "plain"
    think: str      # "native", "absent", "filled" ("native" for every non-Qwen model and for plain)
    pos: str        # "native", "system", "head", "preaction"
    qwen_only: bool = False


CELLS: dict[str, Cell] = {
    "ref": Cell("ref", "chat", "native", "native"),
    "plain": Cell("plain", "plain", "native", "native"),
    "noblock": Cell("noblock", "chat", "absent", "native", qwen_only=True),
    "filled": Cell("filled", "chat", "filled", "native", qwen_only=True),
    "pos_system": Cell("pos_system", "chat", "native", "system"),
    "pos_head": Cell("pos_head", "chat", "native", "head"),
    "pos_preaction": Cell("pos_preaction", "chat", "native", "preaction"),
}
REFERENCE = "ref"
GEN_CELLS = ("ref",)           # the generated readout is read in the reference cell only (one factor at a time)


def base_messages(item: dict, line: str, readout: str) -> list[dict[str, str]]:
    """RQ2's prompt for the item under the line, as every earlier RQ2-format study built it."""
    arm = LINE_ARM[line]
    if readout == "obs":
        return rq1.arm_messages(item, arm)
    if readout == "yn":
        m = rq1v.arm_messages(item, "yn_" + arm)
        if m is None:
            raise ValueError(f"{item['id']}: no yes/no prompt for {line}")
        return m
    raise ValueError(readout)


def _split_task(content: str) -> tuple[str, str]:
    """(the turn without its task line, the task line). The turn must read "History:\n<lines>\n\nAction: ..." with
    exactly one history line starting "Your task is to:"; that line is removed and every other byte is kept."""
    head, sep, rest = content.partition("History:\n")
    if not sep:
        raise ValueError("turn has no 'History:' block")
    hist, sep2, tail = rest.partition("\n\nAction: ")
    if not sep2:
        raise ValueError("turn has no 'Action:' after its history")
    lines = hist.split("\n")
    idx = [i for i, x in enumerate(lines) if x.startswith("Your task is to:")]
    if len(idx) != 1 or len(TASK_RE.findall(content)) != 1:
        raise ValueError(f"expected one task line in the history, found {len(idx)}")
    line = lines.pop(idx[0])
    if not lines:
        raise ValueError("the history holds nothing but the task line")
    return f"{head}History:\n" + "\n".join(lines) + f"\n\nAction: {tail}", line


def move_task(messages: list[dict[str, str]], pos: str) -> list[dict[str, str]]:
    """The messages with every user turn's task line moved to `pos` (the system position: see the module note)."""
    if pos == "native":
        return [dict(m) for m in messages]
    if messages[0]["role"] != "system":
        raise ValueError("expected a system message first")
    out = [dict(messages[0])]
    query_line = None
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for i, m in enumerate(messages[1:], start=1):
        if m["role"] != "user":
            out.append(dict(m))
            continue
        if pos == "system" and i != users[-1]:
            out.append(dict(m))         # review finding 4: the examples keep their own task lines in their histories
            continue
        body, line = _split_task(m["content"])
        if i == users[-1]:
            query_line = line
        if pos == "system":
            content = body
        elif pos == "head":
            content = f"{line}\n\n{body}"
        elif pos == "preaction":
            hist, sep, tail = body.partition("\n\nAction: ")
            content = f"{hist}\n\n{line}{sep}{tail}"
        else:
            raise ValueError(pos)
        out.append({**m, "content": content})
    if pos == "system":
        out[0] = {**out[0], "content": out[0]["content"] + "\n\n" + SYSTEM_LABEL + query_line}
    return out


def messages(item: dict, line: str, readout: str, cell: Cell) -> list[dict[str, str]]:
    return move_task(base_messages(item, line, readout), cell.pos)


def cells_for(model_cells: list[str], is_qwen: bool) -> list[Cell]:
    out = [CELLS[c] for c in model_cells]
    bad = [c.name for c in out if c.qwen_only and not is_qwen]
    if bad:
        raise ValueError(f"think-block cells for a model without a Qwen think block: {bad}")
    return out


# ------------------------------------------------------------------ units (one item in one cell, one partition)

def unit_prompts(item: dict, cell: Cell, partition: str) -> list[tuple[str, str, list[dict[str, str]]]]:
    """(line, readout, messages) scored for one item in one cell. Practice: the neutral line only (the competence
    check needs nothing else, and no contrast can be read from it). Evaluation: all three lines."""
    lines = ("neutral",) if partition == "practice" else LINES
    return [(ln, ro, messages(item, ln, ro, cell)) for ln in lines for ro in READOUTS]


def unit_hash(item: dict, cell: Cell, partition: str, extra: str = "") -> str:
    h = hashlib.sha256(f"PAR|{cell.name}|{cell.fmt}|{cell.think}|{cell.pos}|{partition}|{extra}".encode())
    h.update(item["item_hash"].encode())
    for ln, ro, m in unit_prompts(item, cell, partition):
        h.update(f"{ln}|{ro}".encode())
        h.update(json.dumps(m, sort_keys=True).encode())
    return h.hexdigest()
