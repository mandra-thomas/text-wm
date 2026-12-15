"""How a PAR prompt becomes token ids in each cell, the candidates' ids, and the tokenization gate.

Chat cells render the messages with the model's own template and settings (the Paper A roster, `wf.research.ls.models`:
pinned revisions, thinking off), then:
- `think="native"`: the rendered text unchanged (Qwen: ends with the empty block "<think>\\n\\n</think>\\n\\n");
- `think="absent"`: the trailing empty block removed, so the prompt ends "<|im_start|>assistant\\n";
- `think="filled"`: the block holds `cells.FILL` ("<think>\\n" + FILL + "\\n</think>\\n\\n").
Only the final generation prompt's block changes; earlier assistant turns are rendered as the template writes them.
The text is tokenized without added special tokens, and for native cells the ids must equal the template's own ids
(the Paper A check: no special-token surprises).

Plain cells join the messages with wave B's plain-text rule (system text, then each example as its user text, one
space and its reply, then the query, blank lines between; no role labels, no template; `plain_text`) and tokenize with
the tokenizer's own special tokens (BOS), as wave B did.

Candidates: in chat cells the rule every RQ2-format number was read with (`LogoddsScorer`): the candidate text
tokenized alone without special tokens and appended to the prompt. In plain cells (review finding 3) the joint rule:
the tokens that prompt + " " + candidate adds after the prompt's own tokens, which must be unchanged (wave B's boundary
check), so a SentencePiece tokenizer never scores a stray word-boundary token. The gate refuses R1 or R2 separately.
"""
from __future__ import annotations

from typing import Any

from wf.research.ls.models import QWEN_OFF, Spec
from wf.research.par.cells import FILL, Cell

QWEN_GEN = "<|im_start|>assistant\n"
QWEN_MODELS = ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b")
PLAIN_TURN_SEPARATOR = "\n\n"      # as wf/scoring/prompts.py on the wave B branch (plain_text_prompt)
PLAIN_REPLY_SEPARATOR = " "


def _ids(x: Any) -> list[int]:
    if hasattr(x, "keys") and "input_ids" in x:
        x = x["input_ids"]
    if hasattr(x, "tolist"):
        x = x.tolist()
    if x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def plain_text(messages: list[dict[str, str]]) -> str:
    rest = list(messages)
    parts: list[str] = []
    if rest and rest[0]["role"] == "system":
        parts.append(rest[0]["content"])
        rest = rest[1:]
    roles = [m["role"] for m in rest]
    if not rest or roles != ["user", "assistant"] * (len(rest) // 2) + ["user"]:
        raise ValueError(f"plain format needs alternating user/assistant turns ending with the user's: {roles}")
    for k in range(0, len(rest) - 1, 2):
        parts.append(rest[k]["content"] + PLAIN_REPLY_SEPARATOR + rest[k + 1]["content"])
    parts.append(rest[-1]["content"])
    return PLAIN_TURN_SEPARATOR.join(parts)


def think_ending(think: str) -> str:
    if think == "native":
        return QWEN_OFF
    if think == "absent":
        return QWEN_GEN
    if think == "filled":
        return QWEN_GEN + "<think>\n" + FILL + "\n</think>\n\n"
    raise ValueError(think)


def prompt(tok: Any, spec: Spec, cell: Cell, messages: list[dict[str, str]], **extra: Any) -> tuple[list[int], str]:
    """(ids, text) of the prompt a score is read after (or a generation starts from)."""
    if cell.fmt == "plain":
        text = plain_text(messages)
        return _ids(tok(text, add_special_tokens=True)), text
    kw = {**spec.template_kwargs, **extra}
    t_ids = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw))
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    if spec.gen_ending and not extra and not text.endswith(spec.gen_ending):
        raise SystemExit(f"{spec.tag}: generation prompt ends with {text[-60:]!r}, not {spec.gen_ending!r}")
    if _ids(tok(text, add_special_tokens=False)) != t_ids:
        raise SystemExit(f"{spec.tag}: the template's ids differ from the tokenization of its rendered text")
    if cell.think == "native":
        return t_ids, text
    if spec.tag not in QWEN_MODELS or not text.endswith(QWEN_OFF):
        raise SystemExit(f"{spec.tag}: think-block cell {cell.name} needs a Qwen thinking-off prompt")
    text = text[: -len(QWEN_OFF)] + think_ending(cell.think)
    ids = _ids(tok(text, add_special_tokens=False))
    if ids[: len(t_ids) - 8] != t_ids[: len(t_ids) - 8]:   # only the ending may differ
        raise SystemExit(f"{spec.tag}: the {cell.think} variant changed tokens before the generation prompt")
    return ids, text


def candidate(tok: Any, cell: Cell, text: str, prompt_text: str | None = None) -> list[int]:
    """A candidate's ids as scored after the prompt. Chat cells: RQ2's rule (the text tokenized alone, no special
    tokens). Plain cells (review finding 3): the tokens that prompt + " " + text adds after the prompt's own tokens
    (the joint rule), which must extend the prompt's tokens unchanged (nothing merges across the boundary)."""
    if cell.fmt != "plain":
        return _ids(tok(text, add_special_tokens=False))
    if prompt_text is None:
        raise ValueError("a plain-cell candidate needs its prompt text")
    p = _ids(tok(prompt_text, add_special_tokens=True))
    full = _ids(tok(prompt_text + PLAIN_REPLY_SEPARATOR + text, add_special_tokens=True))
    if full[: len(p)] != p:
        raise SystemExit(f"plain candidate {text[:30]!r}: the prompt's tokens change when the reply follows")
    return full[len(p):]


def yes_no(tok: Any, cell: Cell, prompt_text: str | None = None) -> dict:
    """The yes/no candidates' ids for a cell: {"ids": (yes, no), "rule": ...} or {"ids": None, "rule": "refused"}."""
    try:
        a = (candidate(tok, cell, "Yes", prompt_text), candidate(tok, cell, "No", prompt_text))
    except SystemExit as e:
        return {"ids": None, "rule": "refused", "why": str(e)}
    if all(len(x) == 1 for x in a) and a[0] != a[1]:
        return {"ids": (a[0][0], a[1][0]), "rule": "joint" if cell.fmt == "plain" else "alone"}
    return {"ids": None, "rule": "refused", "why": f"not single distinct tokens: {[list(x) for x in a]}"}


def gate(tok: Any, spec: Spec, cell: Cell, prompts: list[tuple[str, str, list[dict]]], items: list[dict]) -> dict:
    """The tokenization gate for one cell on the given prompts, per readout (review finding 3: an R2 failure refuses
    R2 only). Rendering (every prompt): the checks in `prompt`. R1: both replies non-empty, the prompt's tokens unchanged
    when a reply follows (plain), and different first tokens for the two replies. R2: single, distinct yes/no tokens,
    identical on every prompt. `ok` = rendering passed and at least one readout passed."""
    problems: dict[str, list[str]] = {"render": [], "R1": [], "R2": []}
    yn_seen: set = set()
    rules: set = set()
    n_tok: list[int] = []
    for (ln, ro, msgs), it in zip(prompts, items):
        try:
            ids, text = prompt(tok, spec, cell, msgs)
        except (SystemExit, ValueError) as e:
            problems["render"].append(f"{it['id']} {ln} {ro}: {e}")
            continue
        n_tok.append(len(ids))
        if ro == "yn":
            c = yes_no(tok, cell, text)
            rules.add(c["rule"])
            yn_seen.add(c["ids"])
            if c["ids"] is None:
                problems["R2"].append(f"{it['id']} {ln}: {c.get('why')}")
        else:
            try:
                cp = candidate(tok, cell, it["candidates"]["o_plus"], text)
                cm = candidate(tok, cell, it["candidates"]["o_minus"], text)
            except SystemExit as e:
                problems["R1"].append(f"{it['id']} {ln}: {e}")
                continue
            if not cp or not cm:
                problems["R1"].append(f"{it['id']} {ln}: empty candidate")
            elif cp[0] == cm[0]:
                problems["R1"].append(f"{it['id']} {ln}: the two replies share their first token")
    if len(yn_seen) > 1:
        problems["R2"].append(f"yes/no ids differ across prompts: {sorted(map(str, yn_seen))}")
    yn = sorted(x for x in yn_seen if x is not None)
    render_ok = not problems["render"] and bool(n_tok)
    r1_ok, r2_ok = render_ok and not problems["R1"], render_ok and not problems["R2"]
    return {"ok": r1_ok or r2_ok, "render_ok": render_ok, "R1_ok": r1_ok, "R2_ok": r2_ok, "cell": cell.name,
            "n_prompts": len(prompts), "problems": {k: v[:10] for k, v in problems.items()},
            "n_problems": {k: len(v) for k, v in problems.items()}, "yes_no_ids": list(yn[0]) if yn else None,
            "yes_no_text": [tok.decode([x]) for x in yn[0]] if yn else None, "yes_no_rule": sorted(rules),
            "prompt_tokens_max": max(n_tok) if n_tok else None,
            "prompt_tokens_mean": round(sum(n_tok) / len(n_tok), 1) if n_tok else None}
