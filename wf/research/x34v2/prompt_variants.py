"""Prompt variants for X34 v2 scoring: a small registry of renderers, selected by `--prompt-variant`.

  primary      the design's prompt, exactly as `wf.research.x34.prompts.messages` renders it: v1's system text, action
               rules paragraph, few-shot examples and message structure, with v2's notes line and the
               "(observation not recorded)" tail replies carried inside the item's own history (design §3.3). Owner
               decision 2026-12-14: accepted as written, no new few-shot example in the primary prompt.
  robustness   STUB. The prompt-robustness check is specified separately in
               `notes/research/X34v2_robustness_spec.md` (another agent). Until that spec fills `_robustness` below
               and registers it, selecting it refuses before any model is loaded.

A renderer has the signature `render(spec, t, arm, fewshot) -> list[dict]` (chat messages; `spec` may be None, which
renders the unfolded messages used for the prompt manifest). Every variant must keep the arm's task line as the only
difference between the three lines of one item (`only_task_line_differs`); a variant that breaks this is refused.
"""
from __future__ import annotations

import hashlib
import json
from typing import Callable

from wf.research.x34 import prompts as P

Renderer = Callable[..., list]


def _primary(spec, t: dict, arm: str, fewshot: dict) -> list[dict]:
    msgs = P.messages(spec, t, arm, fewshot)
    if msgs is None:
        raise ValueError(f"{t['id']} {arm}: no prompt for this item")
    return msgs


# ---------------------------------------------------------------------------------------------------------------
# ROBUSTNESS VARIANT STUB: to be filled from notes/research/X34v2_robustness_spec.md (not written by this module's
# author). Fill `_robustness`, add it to VARIANTS under the spec's name, add a test that its three lines differ only in
# the task line and that "primary" is unchanged, then re-freeze. Nothing may score it before then.
# ---------------------------------------------------------------------------------------------------------------
def _robustness(spec, t: dict, arm: str, fewshot: dict) -> list[dict]:  # pragma: no cover - stub
    raise NotImplementedError("the robustness prompt variant is not specified yet (X34v2_robustness_spec.md)")


VARIANTS: dict[str, Renderer] = {"primary": _primary}
STUBS: dict[str, Renderer] = {"robustness": _robustness}  # named, not selectable until moved into VARIANTS


def get(name: str) -> Renderer:
    if name in STUBS and name not in VARIANTS:
        raise SystemExit(f"prompt variant {name!r} is a stub (X34v2_robustness_spec.md not implemented): refused")
    if name not in VARIANTS:
        raise SystemExit(f"unknown prompt variant {name!r}; known {sorted(VARIANTS)}")
    return VARIANTS[name]


def render(name: str, spec, t: dict, arm: str, fewshot: dict) -> list[dict]:
    return get(name)(spec, t, arm, fewshot)


def prompt_sha(msgs: list[dict]) -> str:
    """SHA-256 of the messages as canonical JSON (roles and contents, in order)."""
    return hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def only_task_line_differs(name: str, t: dict, fewshot: dict) -> bool:
    """The variant's three lines differ only in the task line, for each readout form (v1's check, any renderer)."""
    if name == "primary":
        return P.only_task_line_differs(None, t, fewshot)
    from wf.research.x34 import babyai as B
    from wf.research.x34 import tau_items as T

    neutral = {"babyai": B.NEUTRAL_LINE, "tau": T.NEUTRAL_LINE}[t["env"]]
    lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"], "absent": neutral}
    for yn in ("", "yn_"):
        ms = {a: render(name, None, t, yn + a, fewshot) for a in lines}
        ref = ms["aligned"]
        for a, m in ms.items():
            if len(m) != len(ref) or any(x != y for x, y in zip(m[:-1], ref[:-1])):
                return False
            if m[-1]["content"].count(lines[a]) != 1 or \
                    m[-1]["content"].replace(lines[a], "\0") != ref[-1]["content"].replace(lines["aligned"], "\0"):
                return False
    return True
