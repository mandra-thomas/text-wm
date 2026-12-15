"""Prompts, reasoning blocks and answer positions as token ids, and the tokenization gate (design note, section 4)."""
from __future__ import annotations

from typing import Any

from wf.research.ls.encode import render as ls_render
from wf.research.rb.models import Spec


def _ids(tok: Any, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


class _Kw:                                           # LS's render reads only .template_kwargs
    def __init__(self, kw: dict):
        self.template_kwargs = kw


def _template(tok: Any, msgs: list[dict], kw: dict) -> tuple[list[int], str]:
    ids, text = ls_render(tok, _Kw(kw), msgs)
    if _ids(tok, text) != ids:
        raise SystemExit("the template's ids differ from the tokenization of its text")
    return ids, text


def open_text(tok: Any, spec: Spec, msgs: list[dict], on_kwargs: dict | None = None) -> str:
    """The thinking-on prompt up to and including the opener of the reasoning block."""
    _, text = _template(tok, msgs, on_kwargs or spec.on_kwargs)
    if text.endswith(spec.header + spec.opener):
        return text
    if text.endswith(spec.header):                   # Qwen3 and Gemma 4 leave the opener to the model
        return text + spec.opener
    raise SystemExit(f"{spec.tag}: thinking-on prompt ends with {text[-60:]!r}")


def open_ids(tok: Any, spec: Spec, msgs: list[dict], on_kwargs: dict | None = None) -> list[int]:
    return _ids(tok, open_text(tok, spec, msgs, on_kwargs))


def budget0_ids(tok: Any, spec: Spec, msgs: list[dict]) -> list[int]:
    """Budget 0: the thinking-on prompt with an empty block, tokenized as one text (as a template writes it)."""
    return _ids(tok, open_text(tok, spec, msgs) + spec.empty_close)


def native_off_ids(tok: Any, spec: Spec, msgs: list[dict]) -> list[int]:
    return _template(tok, msgs, spec.off_kwargs)[0]


def end_id(tok: Any, spec: Spec) -> int:
    x = _ids(tok, spec.end_token)
    if len(x) != 1:
        raise SystemExit(f"{spec.tag}: {spec.end_token!r} is {len(x)} tokens")
    return x[0]


def read_ids(tok: Any, spec: Spec, prompt: list[int], trace: list[int], closed: bool, budget: int) -> list[int]:
    """The sequence whose next token is the answer when the model may reason for at most `budget` (>= 1) tokens.
    `trace` holds the reasoning tokens only (no end token). A trace that closed itself within the budget keeps its own
    ending; any other is cut at the budget and closed."""
    if budget < 1:
        raise ValueError("budget 0 is budget0_ids")
    if closed and len(trace) <= budget:
        return prompt + trace + [end_id(tok, spec)] + _ids(tok, spec.natural_tail)
    return prompt + trace[:budget] + _ids(tok, spec.forced_close)


def candidates(tok: Any, spec: Spec, msgs: list[dict]) -> tuple[int, int]:
    """The single tokens of the replies "Yes" and "No" at the answer position: adding the reply to the budget-0 text
    adds exactly one token."""
    text = open_text(tok, spec, msgs) + spec.empty_close
    base = _ids(tok, text)
    out = []
    for w in ("Yes", "No"):
        x = _ids(tok, text + w)
        if x[:-1] != base or tok.decode(x[-1:]) != w:
            raise SystemExit(f"{spec.tag}: the reply {w!r} is not one token after the closed block")
        out.append(x[-1])
    return out[0], out[1]


def gate(tok: Any, spec: Spec, prompts: list[list[dict]]) -> dict:
    """Every check on every prompt. `budget0_is_native_off` must be what the spec says (True for the Qwen models)."""
    problems, same, cands = [], [], set()
    for i, m in enumerate(prompts):
        try:
            b0, off = budget0_ids(tok, spec, m), native_off_ids(tok, spec, m)
            same.append(b0 == off)
            cands.add(candidates(tok, spec, m))
            if open_ids(tok, spec, m) == b0:
                problems.append(f"prompt {i}: the empty block adds nothing")
        except SystemExit as e:
            problems.append(f"prompt {i}: {e}")
    if len(cands) != 1:
        problems.append(f"answer tokens differ across prompts: {sorted(cands)}")
    if spec.off_is_budget0 and not (same and all(same)):
        problems.append("the thinking-on prompt with a closed empty block is not the thinking-off prompt, token for token")
    return {"ok": not problems, "problems": problems[:20], "n_prompts": len(prompts),
            "budget0_is_native_off": bool(same) and all(same), "expected_budget0_is_native_off": spec.off_is_budget0,
            "candidates": list(next(iter(cands))) if len(cands) == 1 else None}
