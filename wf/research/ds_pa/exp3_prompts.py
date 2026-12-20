"""EXP3 prompts (design Sections 4.1 and 5): the committed yes/no prompt with the question removed.

`build_messages(state, action, cond)` returns the eight-message next-observation prompt of `wm.messages(..., "obs")`
for blind, aware, neutral and swapped; `note` is the aware prompt with the true task line replaced once, in the final
user turn, by `_note_line(task_line)` (the committed `note_goal` construction). Every prompt passes `guard`.
"""
from __future__ import annotations

from typing import Any

from wf.agent_harm import wm as W
from wf.research.ds_pa.build_semrole import _note_line

PROMPT_TAG = "llama3.1-8b"   # the committed DS-PA prompt tag (the chat template is the scored model's own)
OBS_END = "Next observation:"
TASK_PREFIX = "Your task is to:"
ALL_CONDS = ("blind", "aware", "neutral", "note", "swapped")


class LeakageError(RuntimeError):
    pass


def make_item(state: dict[str, Any], action: str) -> dict:
    return W.item(str(state["game_id"]), int(state["t"]), str(state["task_line"]), str(state["history_text"]),
                  action, state.get("swap"))


def guard(msgs: list[dict[str, str]], cond: str, task_line: str, swapped_line: str | None) -> None:
    """Design Section 5 leakage guards on the final user turn; a violation raises (the job stops)."""
    last = msgs[-1]["content"]
    if cond in ("blind", "neutral", "note", "swapped") and task_line in last:
        raise LeakageError(f"true task line in the {cond} prompt")
    if swapped_line and cond in ("blind", "neutral", "note") and swapped_line in last:
        raise LeakageError(f"swapped task line in the {cond} prompt")
    if cond == "note" and TASK_PREFIX in last:
        raise LeakageError("'Your task is to:' in the note prompt")
    # Structural checks: the condition's own line is present exactly once.
    if cond == "aware" and last.count(task_line) != 1:
        raise LeakageError("aware prompt does not contain the true task line exactly once")
    if cond == "note" and last.count(_note_line(task_line)) != 1:
        raise LeakageError("note prompt does not contain the note line exactly once")
    if cond == "swapped" and (not swapped_line or last.count(swapped_line) != 1):
        raise LeakageError("swapped prompt does not contain the swapped line exactly once")


def build_messages(state: dict[str, Any], action: str, cond: str, readout: str = W.OBS) -> list[dict[str, str]]:
    if cond not in ALL_CONDS:
        raise ValueError(f"unknown condition {cond!r}")
    it = make_item(state, action)
    tl = it["task_line"]
    if cond == "note":
        msgs = [dict(m) for m in W.messages(PROMPT_TAG, it, "aware", readout)]
        if msgs[-1]["content"].count(tl) != 1:
            raise LeakageError(f"aware prompt lacks a unique task line at {state.get('state_id')}")
        msgs[-1]["content"] = msgs[-1]["content"].replace(tl, _note_line(tl), 1)
    else:
        msgs = [dict(m) for m in W.messages(PROMPT_TAG, it, cond, readout)]
    guard(msgs, cond, tl, it.get("swapped_task_line"))
    return msgs


def bridge_messages(state: dict[str, Any], action: str) -> list[dict[str, str]]:
    """The committed yes/no goal-blind prompt (bridge, design Section 7 G0)."""
    return build_messages(state, action, "blind", W.YN)


def shared_prefix(obs_last: str, yn_last: str) -> str:
    """P: the final user turn up to and including `Action: <a>\\n\\n` (common to obs and yn)."""
    if not obs_last.endswith(OBS_END):
        raise ValueError("obs final turn does not end with 'Next observation:'")
    return obs_last[: -len(OBS_END)]


def score_key(state_id: str, action: str, cond: str) -> str:
    return f"{state_id}|{action}|{cond}"
