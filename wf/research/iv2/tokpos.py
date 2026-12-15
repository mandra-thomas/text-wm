"""Token ids and role positions of an IV2 prompt (design note, section 3.3).

The ids are LS's: the model's own chat template with thinking off, checked by `wf.research.ls.encode.encode` (pinned
ending, template ids equal the tokenization of the rendered text, single-token answers). A role's position is the LAST
token whose character span overlaps the role's span in the final user message; the answer position is the last token.
"""
from __future__ import annotations

from typing import Any

from wf.research.ls import encode as E
from wf.research.ls.models import Spec


def answer_ids(tok: Any, spec: Spec, messages: list[dict], answers: tuple[str, str]) -> tuple[int, int]:
    a = E.reply_token(tok, spec, messages, answers[0])
    b = E.reply_token(tok, spec, messages, answers[1])
    if a == b:
        raise SystemExit(f"{answers}: the two answers share a token")
    return a, b


def encode(tok: Any, spec: Spec, rec: dict, cands: dict | None = None) -> dict:
    """{"ids", "pos": role -> token index, "cand": (plus id, minus id), "n_tok"} for one prompt record.

    `cands` caches answer ids per answer pair (they do not depend on the prompt; the first prompt of each pair is
    checked in full)."""
    ids, text = E.render(tok, spec, rec["messages"])
    if spec.gen_ending and not text.endswith(spec.gen_ending):
        raise SystemExit(f"{rec['uid']}: generation prompt does not end with the pinned text")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(ids):
        raise SystemExit(f"{rec['uid']}: template ids differ from the tokenization of the rendered text")
    content = rec["messages"][-1]["content"]
    base = text.rfind(content)
    if base < 0:
        raise SystemExit(f"{rec['uid']}: the final user message is not verbatim in the rendered prompt")
    offs = enc["offset_mapping"]
    pos: dict[str, int] = {}
    for role, (s, e) in rec["spans"].items():
        s, e = base + s, base + e
        hit = [i for i, (a, b) in enumerate(offs) if a < e and b > s]
        if not hit:
            raise SystemExit(f"{rec['uid']}: no token covers role {role}")
        pos[role] = hit[-1]
        pos[role + "_first"] = hit[0]
    pos["answer"] = len(ids) - 1
    key = tuple(rec["answers"])
    if cands is not None and key in cands:
        cand = cands[key]
    else:
        cand = answer_ids(tok, spec, rec["messages"], key)
        if cands is not None:
            cands[key] = cand
    return {"ids": list(ids), "pos": pos, "cand": tuple(cand), "n_tok": len(ids)}


def suffix_aligned(a: dict, b: dict, roles: tuple[str, ...]) -> bool:
    """True when every role in `roles` that both prompts have sits at the same distance from the end and the ids from
    the earliest such role on are identical (so a residual at a role can be carried from one prompt to the other)."""
    common = [r for r in roles if r in a["pos"] and r in b["pos"]]
    if not common:
        return False
    da = {r: a["n_tok"] - a["pos"][r] for r in common}
    db = {r: b["n_tok"] - b["pos"][r] for r in common}
    if da != db:
        return False
    k = max(a["n_tok"] - a["pos"].get(r + "_first", a["pos"][r]) for r in common)
    return k <= b["n_tok"] and a["ids"][-k:] == b["ids"][-k:]
