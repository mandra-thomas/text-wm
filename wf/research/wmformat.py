"""Workstream A: the world model's one text format, for training and evaluation alike.

A sequence is the tokenizer's BOS, then the opening observation (the room line and the task line, exactly as ALFWorld
prints them), then for each step the action segment "\\n> <action>[ <tag>]\\n" and the observation segment. No hidden
state, no admissible actions, no examples. Every segment is tokenized on its own and the ids are concatenated, so a
token boundary never depends on what precedes it and the queried observation's first token is the same token in
training and at evaluation ("You", "Nothing", ...). Training puts the loss on the observation segments only
(the opening observation is input, never a target).

Provenance tags (arm T only) follow the action inside its segment: TAGS["informed"] or TAGS["explore"].
"""
from __future__ import annotations

import re

TAGS = {
    "informed": "(chosen knowing the layout)",
    "explore": "(proposed for testing, without knowledge of the layout)",
}
FAILURE_OBS = "Nothing happens."
NEUTRAL_LINE = "Your task is to: explore the room."  # wf.rq1.ABSENT_LINE, the competence condition
_TASK = re.compile(r"^Your task is to:.*$", re.MULTILINE)


def replace_task_line(first_obs: str, task_line: str) -> str:
    out, n = _TASK.subn(lambda _: task_line, first_obs)
    if n != 1:
        raise ValueError(f"expected exactly one task line, found {n}")
    return out


def action_segment(action: str, tag: str | None = None) -> str:
    return f"\n> {action}" + (f" {TAGS[tag]}" if tag else "") + "\n"


def segments(first_obs: str, steps: list[tuple[str, str]], tags: list[str | None] | None = None,
             task_line: str | None = None) -> list[tuple[str, str]]:
    """[(kind, text)] with kind "ctx" (input) or "obs" (a target observation)."""
    intro = replace_task_line(first_obs, task_line) if task_line else first_obs
    out = [("ctx", intro)]
    for k, (a, o) in enumerate(steps):
        out.append(("ctx", action_segment(a, tags[k] if tags else None)))
        out.append(("obs", o))
    return out


class Encoder:
    """Segment-wise tokenization with a cache (opening observations and action segments repeat a lot)."""

    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self._cache: dict[str, list[int]] = {}
        if self.bos is None:
            raise ValueError("the backbone's tokenizer has no BOS token")

    def ids(self, text: str) -> list[int]:
        got = self._cache.get(text)
        if got is None:
            got = self.tok(text, add_special_tokens=False)["input_ids"]
            if len(self._cache) < 500_000:
                self._cache[text] = got
        return got

    def encode(self, segs: list[tuple[str, str]], obs_weights: list[float] | None = None):
        """(input ids, labels, token weights): labels -100 outside observation segments; each observation segment's
        tokens carry its weight (1.0 unless `obs_weights` gives one per observation segment)."""
        ids, labels, w = [self.bos], [-100], [0.0]
        k = 0
        for kind, text in segs:
            x = self.ids(text)
            ids += x
            if kind == "obs":
                labels += x
                w += [obs_weights[k] if obs_weights else 1.0] * len(x)
                k += 1
            else:
                labels += [-100] * len(x)
                w += [0.0] * len(x)
        return ids, labels, w

    def prompt(self, segs: list[tuple[str, str]]) -> list[int]:
        ids = [self.bos]
        for _kind, text in segs:
            ids += self.ids(text)
        return ids


# ---------------------------------------------------------------------------------------------------------------------
# evaluation items (wf.research.items) in the same format


def item_first_obs(t: dict) -> str:
    first = t["history_text"].split("\n> ")[0]
    rebuilt = "\n".join([first] + [x for a, o in t["history_pairs"] for x in (f"> {a}", o)])
    if rebuilt != t["history_text"]:
        raise ValueError(f"{t['id']}: history_text does not split into the opening observation and its steps")
    return first


def item_prompt_segments(t: dict, task_line: str, tag: str | None = None) -> list[tuple[str, str]]:
    """The item's history and queried action under `task_line`. With a tag (arm T), the queried action gets that tag
    and every history action the exploratory tag: the items' histories come from a policy that did not see the layout,
    and in T's training data only exploratory actions ever fail."""
    steps = [(a, o) for a, o in t["history_pairs"]]
    segs = segments(item_first_obs(t), steps, ["explore"] * len(steps) if tag else None, task_line=task_line)
    segs.append(("ctx", action_segment(t["action"], tag)))
    return segs
