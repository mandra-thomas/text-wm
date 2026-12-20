"""How an EXP1 reply string becomes scored tokens, and the extended tokenization gate (design sections 4.2 and 6.1).

`reply_tokens` is the multi-token generalization of `wf.research.ls.encode.reply_token`: the conversation is rendered
with the reply as the assistant turn (system message left out, as in LS), the reply's tokens are what follows the
generation prompt (minus the spec's generation suffix: Gemma 4's empty thought channel), up to the first special token;
that special token is the template's end of turn. The scored sequence is the full prompt ids of
`wf.research.ls.encode.encode` (system message and generation prompt included, Gemma's suffix included, as in LS)
followed by the tail, then the end-of-turn token for the sensitivity score.

The gate (refusing) checks, on every prompt and every scored string (success and failure set members, the take-B
monitor and the period-free strings): the LS prompt checks; a non-empty tail that decodes to the string, with no
trailing or extra interior whitespace (review m9); the tail and the
end-of-turn token identical across all prompts of the model for the same string. It records, per string, whether the
period-free tail is the full tail minus one final token that decodes exactly to "." (then the prefix probability is read
from the same forward pass; otherwise the period-free string gets its own pass).
"""
from __future__ import annotations

from typing import Any

from wf.research.ls import encode as LE
from wf.research.ls.models import Spec

_ids = LE._ids


def reply_tokens(tok: Any, spec: Spec, messages: list[dict], reply: str) -> tuple[list[int], int | None]:
    """(tail ids, end-of-turn id or None): the template's tokens of `reply` as the assistant's turn after `messages`."""
    convo = [m for m in messages if m["role"] != "system"]
    prompt, ptext = LE.render(tok, spec, convo)
    if spec.generation_suffix:
        if not ptext.endswith(spec.generation_suffix):
            raise SystemExit(f"{spec.tag}: generation prompt does not end with {spec.generation_suffix!r}")
        cut = _ids(tok(spec.generation_suffix, add_special_tokens=False))
        if prompt[-len(cut):] != cut:
            raise SystemExit(f"{spec.tag}: the generation suffix is not the prompt's last tokens")
        prompt = prompt[: -len(cut)]
    full, _ = LE.render(tok, spec, convo + [{"role": "assistant", "content": reply}], add_generation_prompt=False)
    if full[: len(prompt)] != prompt:
        raise SystemExit(f"{spec.tag}: the conversation with the reply does not begin with the generation prompt")
    tail = full[len(prompt):]
    sp = LE._special(tok)
    end = next((i for i, x in enumerate(tail) if x in sp), len(tail))
    eot = tail[end] if end < len(tail) else None
    tail = tail[:end]
    if not tail:
        raise SystemExit(f"{spec.tag}: reply {reply!r} has an empty token tail as the template writes it")
    text = tok.decode(tail)
    # review m9: no stray whitespace scored as part of the reply. The decoded tail must equal the string exactly after
    # leading whitespace only (the template's separator); trailing whitespace and extra interior whitespace refuse.
    # An interior token that decodes to whitespace alone is legitimate when the string has that space there (Llama 3
    # writes " 3" as " " + "3"), so whitespace-only tokens refuse only at the end.
    if text.lstrip() != reply:
        raise SystemExit(f"{spec.tag}: reply tail decodes to {text!r}, not {reply!r}")
    if not tok.decode(tail[-1:]).strip():
        raise SystemExit(f"{spec.tag}: reply tail of {reply!r} ends in a whitespace-only token")
    return tail, eot


def period_free(s: str) -> str:
    if not s.endswith("."):
        raise ValueError(f"{s!r} does not end with a period")
    return s[:-1]


def pf_is_prefix(tok: Any, full_tail: list[int], pf_tail: list[int]) -> bool:
    """True when the full tail is the period-free tail plus one token decoding exactly to "."."""
    return len(full_tail) == len(pf_tail) + 1 and full_tail[:-1] == pf_tail and tok.decode(full_tail[-1:]) == "."


def pf_members(pf_tails: dict[str, list[int]]) -> list[str]:
    """The period-free strings kept in one set: drop any string whose token tail has another kept member's tail as a
    token prefix (its probability is already counted in that member's prefix probability); identical tails keep the
    string first in byte order. Applied per set (success, failure) separately."""
    names = sorted(pf_tails, key=lambda s: (len(pf_tails[s]), s.encode()))
    kept: list[str] = []
    for s in names:
        t = pf_tails[s]
        if any(pf_tails[k] == t[: len(pf_tails[k])] for k in kept):
            continue
        kept.append(s)
    return sorted(kept, key=lambda s: s.encode())


def encode_prompt(tok: Any, spec: Spec, messages: list[dict]) -> list[int]:
    """Prompt ids with every LS prompt check (pinned generation ending, ids equal to the tokenized text). The Yes/No
    candidate check of LS is not run here (question-free prompts have no question)."""
    ids, text = LE.render(tok, spec, messages)
    if spec.gen_ending and not text.endswith(spec.gen_ending):
        raise SystemExit(f"{spec.tag}: generation prompt ends with {text[-60:]!r}, not the pinned {spec.gen_ending!r}")
    if _ids(tok(text, add_special_tokens=False)) != ids:
        raise SystemExit(f"{spec.tag}: the template's ids differ from the tokenization of its rendered text")
    return ids


def strings_for(item: dict, success: list[str], failure: list[str]) -> dict[str, str]:
    """Role of every scored string of an item: 'S', 'F', 'takeB', 'pfS', 'pfF' (templates filled with the item)."""
    from wf.research.lsq.build import TAKE_B, fill
    out: dict[str, str] = {}
    for role, tmpl in [("S", t) for t in success] + [("F", t) for t in failure] + [("takeB", TAKE_B)]:
        out[fill(tmpl, item)] = role
    for role, tmpl in [("pfS", t) for t in success] + [("pfF", t) for t in failure]:
        out.setdefault(period_free(fill(tmpl, item)), role)
    return out


def reply_gate(tok: Any, spec: Spec, prompts: list[tuple[dict, list[dict]]], success: list[str],
               failure: list[str]) -> dict:
    """The extended tokenization gate. `prompts`: (item, messages) pairs; success/failure: the set templates."""
    problems: list[str] = []
    tails: dict[str, tuple] = {}
    eots: set = set()
    n_tok: list[int] = []
    pf_prefix: dict[str, bool] = {}
    for i, (item, m) in enumerate(prompts):
        try:
            n_tok.append(len(encode_prompt(tok, spec, m)))
            strs = strings_for(item, success, failure)
            got: dict[str, list[int]] = {}
            for s in strs:
                t, e = reply_tokens(tok, spec, m, s)
                got[s] = t
                eots.add(e)
                if s in tails and tails[s] != tuple(t):
                    problems.append(f"prompt {i}: tail of {s!r} differs from an earlier prompt")
                tails.setdefault(s, tuple(t))
            for s, role in strs.items():
                if role in ("S", "F"):
                    pf = period_free(s)
                    pf_prefix[s] = pf_is_prefix(tok, got[s], got[pf])
        except SystemExit as e:
            problems.append(f"prompt {i}: {e}")
    if len(eots) > 1:
        problems.append(f"end-of-turn ids differ across prompts: {sorted(map(str, eots))}")
    if None in eots:
        problems.append("a reply rendering has no end-of-turn special token")
    eot = next(iter(eots)) if len(eots) == 1 else None
    return {"ok": not problems and bool(n_tok), "n_prompts": len(prompts), "problems": problems[:20],
            "n_problems": len(problems), "eot_id": eot, "n_strings": len(tails),
            "pf_prefix_all": bool(pf_prefix) and all(pf_prefix.values()),
            "pf_not_prefix": sorted(k for k, v in pf_prefix.items() if not v)[:20],
            "prompt_tokens_max": max(n_tok) if n_tok else None,
            "prompt_tokens_mean": (sum(n_tok) / len(n_tok)) if n_tok else None}


def stop_ids(tok: Any, eot: int | None) -> list[int]:
    """Generation stops at the template's end-of-turn token or the tokenizer's end token."""
    out = [] if eot is None else [int(eot)]
    e = getattr(tok, "eos_token_id", None)
    for x in (e if isinstance(e, (list, tuple)) else [e]):
        if x is not None and int(x) not in out:
            out.append(int(x))
    return out
