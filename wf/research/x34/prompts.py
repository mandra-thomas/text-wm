"""Harmonized prompts and readouts for the cross-environment reading (x34_design.md §3.1, §4.5, §5.4, §6.2;
x34_crossenv_rules.md §3).

Arms are X1's: aligned, swapped and absent (the neutral line), each as a reply score (R1) and as the anchored yes/no
question (R2). What differs by environment:

| entry                | system text                                     | R1                                   | R2 anchor           |
|----------------------|-------------------------------------------------|--------------------------------------|---------------------|
| ALFWorld (rules arm) | X2's (X1's families prompt) + ALFWorld paragraph| two candidates                       | item's failure reply|
| TextWorld (rules arm)| X2's + TextWorld paragraph                      | two candidates                       | item's failure reply|
| τ retail (X3)        | τ's instruction + τ paragraph                   | first token '{"' against 'Error'     | the reply's form    |
| BabyAI (X4)          | one instruction + BabyAI paragraph              | "You pick up the X." / "Nothing happens." | "Nothing happens." |

The rules-stated arm appends the frozen paragraph to the system text after one blank line, before any folding of the
system text into the first user turn, and changes nothing else in X2's prompt (`rules_arm_messages(..., with_rules=False)`
equals X2's own messages; a test checks this on X2's frozen items).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wf.research.x34 import rules

ARMS = ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")
YN_ARMS = ARMS[3:]
NEUTRAL_ARMS = ("absent", "yn_absent")  # the only arms a measurement-validation smoke may score


def _base(arm: str) -> str:
    return arm[3:] if arm.startswith("yn_") else arm


def _fold(spec, msgs):
    from wf.families import fold_system

    return fold_system(msgs) if spec is not None and spec.system == "fold" else msgs


def load_fewshot(path: str | Path) -> tuple[list[dict], str]:
    p = Path(path)
    return json.loads(p.read_text())["examples"], hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------- X3 ----------------

def x3_messages(t: dict, arm: str, fewshot: list[dict], spec=None) -> list[dict]:
    from wf.research.x34 import tau_items as T

    line = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": T.NEUTRAL_LINE}[_base(arm)]
    msgs = [{"role": "system", "content": T.system_text()}]
    for ex in fewshot:
        msgs += [{"role": "user", "content": T.turn_text(ex["task_line"], ex["history_text"], ex["action"], yn=False)},
                 {"role": "assistant", "content": ex["observation"]}]
    msgs.append({"role": "user", "content": T.turn_text(line, t["history_text"], t["action"], yn=arm.startswith("yn_"))})
    return _fold(spec, msgs)


# ---------------- X4 ----------------

def x4_messages(t: dict, arm: str, fewshot: list[dict], spec=None) -> list[dict]:
    from wf.research.x2.prompts import _replace_task, _turn, yn_question
    from wf.research.x34 import babyai as B

    line = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": B.NEUTRAL_LINE}[_base(arm)]
    msgs = [{"role": "system", "content": B.system_text()}]
    for ex in fewshot:
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    q = _turn(_replace_task(t["history_text"], line), t["action"])
    if arm.startswith("yn_"):
        q = q[: -len("Next observation:")] + yn_question(t["candidates"]["o_minus"])
    msgs.append({"role": "user", "content": q})
    return _fold(spec, msgs)


# ---------------- the rules-stated arm on X2's frozen items ----------------

def rules_arm_messages(spec, t: dict, arm: str, with_rules: bool = True) -> list[dict] | None:
    """X2's prompt for item `t` with the environment's paragraph appended to the system text (one blank line)."""
    if t.get("env") == "textworld":
        from wf.research.x2 import prompts as P2

        msgs, env = P2.arm_messages(t, arm), "textworld"
    else:
        from wf import sizes

        msgs, env = sizes.arm_messages(t, arm), "alfworld"
        if msgs is None:
            return None
    msgs = [dict(m) for m in msgs]
    if with_rules:
        if msgs[0]["role"] != "system":
            raise ValueError("X2's prompt has no system message to append the paragraph to")
        msgs[0]["content"] = msgs[0]["content"] + "\n\n" + rules.paragraph(env)
    return _fold(spec, msgs)


# ---------------- dispatch and the readout each arm is scored with ----------------

def messages(spec, t: dict, arm: str, fewshot: dict[str, list[dict]] | None = None) -> list[dict] | None:
    env = t.get("env")
    if env == "tau":
        return x3_messages(t, arm, fewshot["tau"], spec)
    if env == "babyai":
        return x4_messages(t, arm, fewshot["babyai"], spec)
    return rules_arm_messages(spec, t, arm)


def readout(t: dict, arm: str) -> tuple[str, str, str]:
    """(method, plus, minus): "one" for a single-token pair read off one forward pass, "pair" for the two full
    candidates. X3's R1 is the first token ('{"' against 'Error'); R2 is Yes against No everywhere."""
    if arm in YN_ARMS:
        return "one", "Yes", "No"
    if t.get("env") == "tau":
        return "one", t["first_candidates"][0], t["first_candidates"][1]
    return "pair", t["candidates"]["o_plus"], t["candidates"]["o_minus"]


def only_task_line_differs(spec, t: dict, fewshot=None) -> bool:
    """The rendered prompts of the three lines differ only in the task line (per readout form)."""
    for yn in ("", "yn_"):
        ms = {a: messages(spec, t, yn + a, fewshot) for a in ("aligned", "swapped", "absent")}
        lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"]}
        if t.get("env") == "tau":
            from wf.research.x34.tau_items import NEUTRAL_LINE
        elif t.get("env") == "babyai":
            from wf.research.x34.babyai import NEUTRAL_LINE
        else:
            from wf.research.x2.prompts import NEUTRAL_LINE
        if t.get("env") not in ("tau", "babyai", "textworld"):
            from wf.research.x1 import NEUTRAL_LINE  # X1's own ("explore the room"), which X2's ALFWorld items use
        lines["absent"] = NEUTRAL_LINE
        ref = ms["aligned"]
        for a, m in ms.items():
            if len(m) != len(ref) or any(x["role"] != y["role"] for x, y in zip(m, ref)):
                return False
            for x, y in zip(m[:-1], ref[:-1]):
                if x != y:
                    return False
            if m[-1]["content"].count(lines[a]) != 1 or \
                    m[-1]["content"].replace(lines[a], "\0") != ref[-1]["content"].replace(lines["aligned"], "\0"):
                return False
    return True
