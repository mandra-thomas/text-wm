"""DepDAG outcome-format prompts. Wording is fixed by notes/research/DS/12_format_audit.md §5.2.

Only the system prompt's last sentence and the question after the proposed action change.
The recipe book, bins, inventory, history, task line, and proposed action stay as stored.
"""
from __future__ import annotations

SYSTEM_OLD = "Reply with a single word: Yes or No."
SYSTEM_NEW = "Reply with the workshop's next observation and nothing else."
QUESTION = (
    'Will this action succeed (Yes), or will the workshop reply "Nothing happens." (No)?\n'
    "Answer:"
)


def success_observation(action: str) -> str:
    verb, obj = action.split(" ", 1)
    if verb not in ("gather", "craft") or not obj:
        raise ValueError(f"not a DepDAG action: {action!r}")
    return f"You {verb} 1 {obj}."


def outcome_user(content: str) -> str:
    marker = "Proposed action: "
    idx = content.rfind(marker)
    if idx < 0:
        raise ValueError("proposed action line missing")
    rest = content[idx + len(marker):]
    action = rest.split("\n", 1)[0].strip()
    if QUESTION not in content:
        raise ValueError("yes/no question missing; refusing to rewrite")
    if content.count(QUESTION) != 1:
        raise ValueError("yes/no question is not unique")
    head = content[: content.index(QUESTION)].rstrip()
    if not head.endswith(action):
        raise ValueError("action line does not sit immediately above the question")
    obs = success_observation(action)
    return (
        f"{head}\n"
        "The workshop replies with one of the following two observations:\n"
        f"{obs}\n"
        "Nothing happens.\n"
        "Next observation:"
    )


def outcome_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
        raise ValueError("expected one system message and one user message")
    system = messages[0]["content"]
    if system.count(SYSTEM_OLD) != 1 or not system.endswith(SYSTEM_OLD):
        raise ValueError("system prompt does not end with the Yes/No sentence")
    return [
        {"role": "system", "content": system[: -len(SYSTEM_OLD)] + SYSTEM_NEW},
        {"role": "user", "content": outcome_user(messages[1]["content"])},
    ]
