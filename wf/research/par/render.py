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

Candidates follow the rule every RQ2-format number was read with (`LogoddsScorer`): chat, the candidate text tokenized
alone without special tokens and appended to the prompt; plain, the same after one space. If a yes/no candidate is not
one token that way in a plain cell, the joint rule is used instead (the tokens that "prompt + ' Yes'" adds after the
prompt's own tokens, which must be a prefix) and the gate records it; if that is not one token either, the cell's R2
is refused (not assessable, tokenization).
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


def candidate(tok: Any, cell: Cell, text: str) -> list[int]:
    s = (PLAIN_REPLY_SEPARATOR + text) if cell.fmt == "plain" else text
    return _ids(tok(s, add_special_tokens=False))


def yes_no(tok: Any, cell: Cell, prompt_text: str | None = None) -> dict:
    """The yes/no candidates' ids for a cell: {"ids": (yes, no), "rule": "alone"|"joint"} or {"ids": None, ...}."""
    a = (candidate(tok, cell, "Yes"), candidate(tok, cell, "No"))
    if all(len(x) == 1 for x in a) and a[0] != a[1]:
        return {"ids": (a[0][0], a[1][0]), "rule": "alone"}
    if cell.fmt == "plain" and prompt_text is not None:
        p = _ids(tok(prompt_text, add_special_tokens=True))
        tails = []
        for w in ("Yes", "No"):
            full = _ids(tok(prompt_text + PLAIN_REPLY_SEPARATOR + w, add_special_tokens=True))
            tails.append(full[len(p):] if full[: len(p)] == p else [])
        if all(len(x) == 1 for x in tails) and tails[0] != tails[1]:
            return {"ids": (tails[0][0], tails[1][0]), "rule": "joint"}
    return {"ids": None, "rule": "refused", "alone": [list(x) for x in a]}


def gate(tok: Any, spec: Spec, cell: Cell, prompts: list[tuple[str, str, list[dict]]], items: list[dict]) -> dict:
    """The tokenization gate for one cell on every prompt of the given items: rendering checks, the R2 candidates (one
    token each, identical on every prompt), non-empty R1 candidates, and the prompt lengths."""
    problems: list[str] = []
    yn_seen: set = set()
    rules: set = set()
    n_tok: list[int] = []
    for (ln, ro, msgs), it in zip(prompts, items):
        try:
            ids, text = prompt(tok, spec, cell, msgs)
        except (SystemExit, ValueError) as e:
            problems.append(f"{it['id']} {ln} {ro}: {e}")
            continue
        n_tok.append(len(ids))
        if ro == "yn":
            c = yes_no(tok, cell, text)
            rules.add(c["rule"])
            yn_seen.add(c["ids"])
            if c["ids"] is None:
                problems.append(f"{it['id']} {ln}: yes/no candidates are not single tokens: {c.get('alone')}")
        else:
            for k in ("o_plus", "o_minus"):
                if not candidate(tok, cell, it["candidates"][k]):
                    problems.append(f"{it['id']}: empty candidate {k}")
    if len(yn_seen) > 1:
        problems.append(f"yes/no ids differ across prompts: {sorted(map(str, yn_seen))}")
    yn = sorted(x for x in yn_seen if x is not None)
    return {"ok": not problems and bool(n_tok), "cell": cell.name, "n_prompts": len(prompts),
            "problems": problems[:20], "n_problems": len(problems), "yes_no_ids": list(yn[0]) if yn else None,
            "yes_no_text": [tok.decode([x]) for x in yn[0]] if yn else None, "yes_no_rule": sorted(rules),
            "prompt_tokens_max": max(n_tok) if n_tok else None,
            "prompt_tokens_mean": round(sum(n_tok) / len(n_tok), 1) if n_tok else None}
