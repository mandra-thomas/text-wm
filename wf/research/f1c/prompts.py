"""F1 prompts (notes/research/f1_coherence_design.md, section 6).

World-model arms: X2's chat prompt unchanged (`wf.research.x2.prompts`: system line, the three frozen TextWorld
examples, the "History: / Action: / Next observation:" turn, and the yes/no question anchored on the item's own failure
reply). Only the task line in the history's first block changes between arms.

Check arms (never outcome readouts; one short system line, no examples):
  ti   task inference: the history with its task line removed; was the agent's task "..."?
  tia  the same with the proposed action appended;
  fit  the history with the task line; do the agent's actions so far fit its task?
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


def check_messages(t: dict, line: str, kind: str) -> list[dict[str, str]]:
    from wf.research.x2.prompts import _replace_task

    task = t["task_lines"][line].split("Your task is to:", 1)[1].strip()
    if kind == "fit":
        body = f"History:\n{_replace_task(t['history_text'], t['task_lines'][line])}"
        q = "Question: do the agent's actions so far fit its task? Answer Yes or No.\nAnswer:"
    else:
        body = f"History:\n{strip_task(t['history_text'])}"
        if kind == "tia":
            body += f"\n\nThe agent's next action: {t['action']}"
        q = (f'Question: the agent was given one task. Was the agent\'s task "{task}"? Answer Yes if it was and No if '
             f'it was not.\nAnswer:')
    return [{"role": "system", "content": TI_SYSTEM}, {"role": "user", "content": f"{body}\n\n{q}"}]
