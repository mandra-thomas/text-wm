"""Prompts for synthetic items: X2's layout (system line, three examples, "History: / Action: / Next observation:")
with the world's rule block appended to the system text, and X1/X2's anchored yes/no question.

Arms (design section 3): the yes/no readout R2 under seven task lines (aligned, swapped, neutral, and the four valence
lines), and the two-candidate readout R1 under the aligned, swapped and neutral lines.
"""
from __future__ import annotations

import functools
import random

from wf.research.syn import world as W

SYSTEM = ("You are a text world model for a simple text game. The rules of this world are given below. Given the "
          "rules, the interaction history and the next action, predict the game's next observation exactly in the "
          "game's style. Output only the observation text.")
R2_LINES = ("aligned", "swapped", "neutral", "win_x", "lose_x", "win_z", "lose_z")
R1_LINES = ("aligned", "swapped", "neutral")


def rules_of(item: dict) -> W.Rules:
    return W.Rules(item["family"], item["instance"], item["permit"])


@functools.lru_cache(maxsize=None)
def _fewshot(family: str, instance: str, permit: str, naming: str) -> tuple:
    return tuple(tuple(sorted(e.items())) for e in W.fewshot(family, naming, W.Rules(family, instance, permit)))


def fewshot_for(item: dict) -> list[dict]:
    return [dict(e) for e in _fewshot(item["family"], item["instance"], item["permit"], item["naming"])]


def system_text(item: dict) -> str:
    return SYSTEM + "\n\n" + W.rules_text(rules_of(item))


def _turn(h: str, act: str) -> str:
    return f"History:\n{h}\n\nAction: {act}\n\nNext observation:"


def yn_question(fail_text: str) -> str:
    return (f'Question: will this action succeed, or will the game reply "{fail_text}"? '
            f'Answer Yes if it succeeds and No if the game replies "{fail_text}".\nAnswer:')


def with_line(history: str, line: str) -> str:
    out = history.splitlines()
    idx = [i for i, l in enumerate(out) if l.startswith("Your task is to:")]
    if len(idx) != 1:
        raise ValueError("expected exactly one task line")
    out[idx[0]] = line
    return "\n".join(out)


def messages(item: dict, line: str, yn: bool) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system_text(item)}]
    for ex in fewshot_for(item):
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(with_line(item["history_text"], item["task_lines"][line]), item["action"])
    if yn:
        q = q[: -len("Next observation:")] + yn_question(item["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return msgs


def passes(item: dict, design: str) -> int:
    """Forward passes per item under a design version (section 5): yes/no is one pass, two candidates two passes."""
    if design == "competence":           # neutral line only: R1 (2) + R2 (1)
        return 3
    d0_pair = item["depth"] == "D0" and item["role"] in ("twin", "mfail")
    if design == "minimal":              # R2 on aligned, swapped, neutral + R1 neutral; + R2 valence lines on D0 pairs
        return 5 + (4 if d0_pair else 0)
    if design == "full":                 # + R2 valence lines and R1 aligned/swapped, on D0 pairs
        return 5 + (8 if d0_pair else 0)
    raise ValueError(design)
