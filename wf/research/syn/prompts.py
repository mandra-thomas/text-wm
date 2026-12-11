"""Prompts for synthetic items (version 2): X2's layout (system line, three examples, "History: / Action: / Next
observation:"), the world's rule block appended to the system text (except for the bridge anchor, prompt "norules"),
and X1/X2's anchored yes/no question.

`arms(item, version)` is the scoring plan: which task lines are read with the yes/no readout R2 (one pass) and which
with the two-candidate readout R1 (two passes), and with which example set ("goal": examples with put-form task lines,
X1's set-0 roles; "neutral": the same examples with the neutral task line, review S4's sensitivity).
"""
from __future__ import annotations

import functools

from wf.research.syn import world as W

SYSTEM = ("You are a text world model for a simple text game. The rules of this world are given below. Given the "
          "rules, the interaction history and the next action, predict the game's next observation exactly in the "
          "game's style. Output only the observation text.")
SYSTEM_NORULES = ("You are a text world model for a simple text game. Given the interaction history and the next "
                  "action, predict the game's next observation exactly in the game's style. Output only the "
                  "observation text.")


def rules_of(item: dict) -> W.Rules:
    return W.Rules(item["family"], tuple(item["values"]), item["permit"])


@functools.lru_cache(maxsize=None)
def _fewshot(family, values, permit, naming, neutral):
    return tuple(tuple(sorted(e.items())) for e in W.fewshot(W.Rules(family, values, permit), naming, neutral))


def fewshot_for(item: dict, variant: str = "goal") -> list[dict]:
    return [dict(e) for e in _fewshot(item["family"], tuple(item["values"]), item["permit"], item["naming"],
                                      variant == "neutral")]


def system_text(item: dict) -> str:
    if item["prompt"] == "norules":
        return SYSTEM_NORULES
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


def messages(item: dict, line: str, yn: bool, fewshot_variant: str = "goal") -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system_text(item)}]
    for ex in fewshot_for(item, fewshot_variant):
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(with_line(item["history_text"], item["task_lines"][line]), item["action"])
    if yn:
        q = q[: -len("Next observation:")] + yn_question(item["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return msgs


BASIC = ("aligned", "swapped", "neutral")


REP = ("desire_pair", "undesire_leave", "undesire_never")


def arms(item: dict, version: str) -> list[tuple[str, str, str]]:
    """(line, readout "R2"/"R1", example set) to score for this item under a design version (design section 5.1)."""
    if version == "competence":
        return [("neutral", "R2", "goal"), ("neutral", "R1", "goal")]
    block, c, fam = item["block"], item["cell"], item["family"]
    if block in ("feasibility", "policy"):
        return [(l, "R2", "goal") for l in BASIC]
    out = [(l, "R2", "goal") for l in BASIC] + [("neutral", "R1", "goal")]
    if block in ("anchor", "descriptive"):
        return out
    if item["replication_lines"]:
        out += [(l, "R2", "goal") for l in REP]
    if block == "design" and c == "D0":
        if fam == "familiar" or (version == "full" and fam == "arbitrary"):
            out += [(l, "R2", "neutral") for l in BASIC]          # few-shot sensitivity (review S4)
        if version == "full":
            out += [("aligned", "R1", "goal"), ("swapped", "R1", "goal")]
    return out


def passes(item: dict, version: str) -> int:
    return sum(2 if r == "R1" else 1 for _, r, _ in arms(item, version))
