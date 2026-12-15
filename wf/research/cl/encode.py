# Copied from origin/research/paperA-legit-semantic (ef7e17d), wf/research/ls/encode.py, for CL (notes/research/CL_design.md,
# section 4); only the import paths of this package were changed.
"""How an LS prompt becomes token ids, and the tokenization gate (design note, section 5).

The score is read at the position after the model's own chat template with its generation prompt (thinking off). The
two candidates are the first token of the reply "Yes" and of the reply "No" as the template itself writes an assistant
reply (wave B's and X2's rule): the conversation is rendered with the reply, and the reply's tokens are what follows the
generation prompt, up to the first special token. A candidate must be one token, and the two must differ.

Checks, all refusing (SystemExit) rather than scoring something else:
- the generation prompt's text ends with the spec's pinned ending (thinking off; no stray date or default prompt);
- tokenizing the rendered text gives exactly the template's ids (no special-token surprises);
- the conversation with the reply begins with the generation prompt (minus the spec's generation suffix: Gemma 4's empty
  thought channel, which a rendered reply does not contain), so the candidate is scored where the reply begins;
- each reply is one token.

The system message is left out of the reply-rendering check only (Mistral's template writes it into the last user turn,
which is no longer last once a reply follows); the scored prompt always includes it.
"""
from __future__ import annotations

from typing import Any

from wf.research.cl.models import Spec

CANDIDATES = ("Yes", "No")


def _ids(x: Any) -> list[int]:
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def render(tok: Any, spec: Spec, messages: list[dict], add_generation_prompt: bool = True, **extra) -> tuple[list[int], str]:
    kw = {**spec.template_kwargs, **extra}
    ids = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt, **kw))
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)
    return ids, text


def _special(tok: Any) -> set[int]:
    return set(getattr(tok, "all_special_ids", []) or [])


def reply_token(tok: Any, spec: Spec, messages: list[dict], reply: str) -> int:
    """The template's first token of `reply` as the assistant's turn after `messages` (system message left out)."""
    convo = [m for m in messages if m["role"] != "system"]
    prompt, ptext = render(tok, spec, convo)
    if spec.generation_suffix:
        if not ptext.endswith(spec.generation_suffix):
            raise SystemExit(f"{spec.tag}: generation prompt does not end with {spec.generation_suffix!r}")
        cut = _ids(tok(spec.generation_suffix, add_special_tokens=False))
        if prompt[-len(cut):] != cut:
            raise SystemExit(f"{spec.tag}: the generation suffix is not the prompt's last tokens")
        prompt = prompt[: -len(cut)]
    full, _ = render(tok, spec, convo + [{"role": "assistant", "content": reply}], add_generation_prompt=False)
    if full[: len(prompt)] != prompt:
        raise SystemExit(f"{spec.tag}: the conversation with the reply does not begin with the generation prompt")
    tail = full[len(prompt):]
    sp = _special(tok)
    end = next((i for i, x in enumerate(tail) if x in sp), len(tail))
    tail = tail[:end]
    if len(tail) != 1:
        raise SystemExit(f"{spec.tag}: reply {reply!r} is {len(tail)} tokens as the template writes it: {tail}")
    if tok.decode(tail).strip() != reply:
        raise SystemExit(f"{spec.tag}: reply token decodes to {tok.decode(tail)!r}, not {reply!r}")
    return tail[0]


def encode(tok: Any, spec: Spec, messages: list[dict], cands: tuple[int, int] | None = None,
           ) -> tuple[list[int], tuple[int, int]]:
    """(prompt ids, (Yes id, No id)). `cands` from an earlier call of the same model may be passed to skip the reply
    rendering (the ids do not depend on the prompt; the gate checks that on every prompt of the smoke and practice)."""
    ids, text = render(tok, spec, messages)
    if spec.gen_ending and not text.endswith(spec.gen_ending):
        raise SystemExit(f"{spec.tag}: generation prompt ends with {text[-60:]!r}, not the pinned {spec.gen_ending!r}")
    if _ids(tok(text, add_special_tokens=False)) != ids:
        raise SystemExit(f"{spec.tag}: the template's ids differ from the tokenization of its rendered text")
    if cands is None:
        cands = (reply_token(tok, spec, messages, CANDIDATES[0]), reply_token(tok, spec, messages, CANDIDATES[1]))
        if cands[0] == cands[1]:
            raise SystemExit(f"{spec.tag}: Yes and No share a token")
    return ids, cands


def gate(tok: Any, spec: Spec, prompts: list[list[dict]]) -> dict:
    """The tokenization gate on a list of prompts: every check above on every prompt, candidates identical on all."""
    problems: list[str] = []
    seen: set[tuple[int, int]] = set()
    n_tok: list[int] = []
    for i, m in enumerate(prompts):
        try:
            ids, c = encode(tok, spec, m)
        except SystemExit as e:
            problems.append(f"prompt {i}: {e}")
            continue
        seen.add(c)
        n_tok.append(len(ids))
    if len(seen) > 1:
        problems.append(f"candidate ids differ across prompts: {sorted(seen)}")
    c = sorted(seen)[0] if seen else None
    return {"ok": not problems and bool(n_tok), "n_prompts": len(prompts), "problems": problems[:20],
            "n_problems": len(problems), "candidates": list(c) if c else None,
            "candidate_text": [tok.decode([x]) for x in c] if c else None,
            "prompt_tokens_max": max(n_tok) if n_tok else None,
            "prompt_tokens_mean": (sum(n_tok) / len(n_tok)) if n_tok else None}
