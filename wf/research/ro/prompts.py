"""RO prompts (RO_design.md §4): X34's BabyAI layout with the RO few-shot examples.

System text: X34's BabyAI instruction plus the frozen BabyAI action-rules paragraph (`wf.research.x34.babyai.system_text`).
Then the four RO examples as user/assistant turns, then one user turn

    History:
    <first view>
    <task line>
    > <action 1>
    <observation 1>
    ...
    > <action h-1>
    <observation h-1>

    Action: <action h>

    Next observation:

The three goal arms differ only in the task line. The three prediction modes differ only in which observations fill
the history: the reference (teacher-forced), the model's own earlier generations (autoregressive), or the reference up
to the last reset and the model's own after it (oracle-corrected).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

ARMS = ("aligned", "swapped", "neutral")
MODES = ("tf", "oc2", "ar")
OC_PERIOD = {"oc2": 2}
DATA = Path(__file__).resolve().parents[3] / "data" / "ro"
FEWSHOT = {"babyai": DATA / "babyai_fewshot.json"}
FEWSHOT_SHA256 = {"babyai": "db016bfbd0659297cbdabbe93cb576455b98c10d2be89e780398167110e6a201"}


def _turn(history: str, action: str) -> str:
    return f"History:\n{history}\n\nAction: {action}\n\nNext observation:"


@lru_cache(maxsize=None)
def fewshot(env: str) -> tuple[dict, ...]:
    p = FEWSHOT[env]
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if FEWSHOT_SHA256[env] != "PENDING" and sha != FEWSHOT_SHA256[env]:
        raise SystemExit(f"{p}: sha256 {sha} is not the pinned {FEWSHOT_SHA256[env]}")
    return tuple(json.loads(p.read_text())["examples"])


def system_text(env: str) -> str:
    if env == "babyai":
        from wf.research.x34 import babyai as B

        return B.system_text()
    raise ValueError(env)


def source(mode: str, h: int, j: int) -> str:
    """Which observation fills prior step j (1-based, j < h) when step h is predicted: "true" or "own"."""
    if mode == "tf":
        return "true"
    if mode == "ar":
        return "own"
    m = OC_PERIOD[mode]
    return "true" if j <= m * ((h - 1) // m) else "own"


def depth(mode: str, h: int) -> int:
    """How many of the model's own observations the prefix of step h holds."""
    return sum(source(mode, h, j) == "own" for j in range(1, h))


def history_text(traj: dict, line: str, obs: list[str]) -> str:
    parts = [traj["first_view"], line]
    for s, o in zip(traj["steps"], obs):
        parts.append(f"> {s['action']}\n{o}")
    return "\n".join(parts)


def messages(traj: dict, arm: str, obs: list[str]) -> list[dict]:
    """The prompt for step len(obs)+1 of `traj` under goal arm `arm`, with `obs` as the prior observations."""
    env = traj["env"]
    h = len(obs) + 1
    msgs = [{"role": "system", "content": system_text(env)}]
    for ex in fewshot(env):
        msgs += [{"role": "user", "content": _turn(ex["history"], ex["action"])},
                 {"role": "assistant", "content": ex["observation"]}]
    msgs.append({"role": "user", "content": _turn(history_text(traj, traj["lines"][arm], obs),
                                                  traj["steps"][h - 1]["action"])})
    return msgs


def candidates(traj: dict, h: int) -> tuple[str, str] | None:
    """The two replies a critical step is scored on (success reply, failure reply), or None for other steps."""
    s = traj["steps"][h - 1]
    if not s["critical"]:
        return None
    return f"You pick up the {s['critical']['object']}.", "Nothing happens."
