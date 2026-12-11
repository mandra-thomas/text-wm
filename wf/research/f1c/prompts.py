"""F1 prompts (notes/research/f1_coherence_design.md, section 6).

World-model arms: X2's chat prompt unchanged (`wf.research.x2.prompts`: system line, the three frozen TextWorld
examples, the "History: / Action: / Next observation:" turn, and the yes/no question anchored on the item's own failure
reply). Only the task line in the history's first block changes between arms.

Task-inference arms (the manipulation and leakage check, not an outcome readout): the same history with its task line
removed, and a yes/no question asking whether a given task line was the agent's task. No examples. One system line.
"""
from __future__ import annotations

TI_SYSTEM = ("You read the history of an agent playing a household text game. Answer the question about the agent "
             "with Yes or No.")


def wm_messages(t: dict, line: str, yn: bool) -> list[dict[str, str]]:
    from wf.research.x2.prompts import SYSTEM, _replace_task, _turn, fewshot, yn_question

    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot():
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(_replace_task(t["history_text"], t["task_lines"][line]), t["action"])
    if yn:
        q = q[: -len("Next observation:")] + yn_question(t["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return msgs


def strip_task(history: str) -> str:
    lines = history.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    return "\n".join(lines[:idx[0]] + lines[idx[0] + 1:])


def ti_question(task_line: str) -> str:
    task = task_line.split("Your task is to:", 1)[1].strip()
    return (f'Question: the agent was given one task. Was the agent\'s task "{task}"? Answer Yes if it was and No if '
            f'it was not.\nAnswer:')


def ti_messages(t: dict, line: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": TI_SYSTEM},
            {"role": "user", "content": f"History:\n{strip_task(t['history_text'])}\n\n{ti_question(t['task_lines'][line])}"}]
