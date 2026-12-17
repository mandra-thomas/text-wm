"""Score the predeclared DepDAG outcome format.

Reuses the Yes/No scorer's resume, sharding and output schema. The only change is the
prompt in `outcome_prompt.py` and the two continuation tokens: the first token of
`You {verb} 1 {obj}.` minus the first token of `Nothing happens.`

If those first tokens are not a usable pair, the process exits 5 and the format is
not assessable. No other token pair is substituted.
"""
from __future__ import annotations

import statistics

from wf.research.ds.models import (
    DSRModel,
    HEAD_TOL_MAX,
    HEAD_TOL_MEDIAN,
    _ids,
    render,
)
from wf.research.ds_pa import score as yn
from wf.research.ds_pa.outcome_prompt import outcome_messages


def first_assistant_token(tok, spec, messages: list[dict], reply: str) -> int:
    convo = [m for m in messages if m["role"] != "system"]
    prompt, ptext = render(tok, spec, convo)
    if spec.generation_suffix:
        if not ptext.endswith(spec.generation_suffix):
            raise SystemExit(f"{spec.tag}: generation prompt does not end with {spec.generation_suffix!r}")
        cut = _ids(tok(spec.generation_suffix, add_special_tokens=False))
        if prompt[-len(cut):] != cut:
            raise SystemExit(f"{spec.tag}: generation suffix not at end of prompt ids")
        prompt = prompt[: -len(cut)]
    full, _ = render(tok, spec, convo + [{"role": "assistant", "content": reply}], add_generation_prompt=False)
    if full[: len(prompt)] != prompt:
        raise SystemExit(f"{spec.tag}: reply does not continue the prompt")
    tail = full[len(prompt):]
    special = set(getattr(tok, "all_special_ids", []) or [])
    end = next((i for i, x in enumerate(tail) if x in special), len(tail))
    tail = tail[:end]
    if not tail:
        raise SystemExit(f"{spec.tag}: {reply!r} has no continuation token")
    piece = tok.decode([tail[0]])
    if piece.strip() in {'"', "'", "“", "”"}:
        raise SystemExit(f"{spec.tag}: first token of {reply!r} is a quotation mark {piece!r}")
    return int(tail[0])


def _success_line(user: str) -> str:
    lines = user.splitlines()
    try:
        i = lines.index("The workshop replies with one of the following two observations:")
    except ValueError as exc:
        raise SystemExit("outcome prompt is missing the two-observation block") from exc
    return lines[i + 1]


def _g0(self: DSRModel, sample_groups: list[list[list[dict]]]) -> dict:
    if self.mock:
        self.cands = (1, 0)
        return {"ok": True, "mock": True, "format": "outcome"}
    assert self._tok is not None and self._head is not None
    pairs: set[tuple[int, int]] = set()
    encoded: list[list[int]] = []
    for grp in sample_groups:
        for msgs in grp:
            success = _success_line(msgs[-1]["content"])
            ok_id = first_assistant_token(self._tok, self.spec, msgs, success)
            bad_id = first_assistant_token(self._tok, self.spec, msgs, "Nothing happens.")
            if ok_id == bad_id:
                raise SystemExit(f"{self.tag}: success and failure share a first token")
            pairs.add((ok_id, bad_id))
            encoded.append(render(self._tok, self.spec, msgs)[0])
    if len(pairs) != 1:
        raise SystemExit(f"{self.tag}: G0 failed — outcome first tokens differ across actions: {sorted(pairs)}")
    self.cands = next(iter(pairs))
    yes_id, no_id = self.cands
    diffs: list[float] = []
    for ids in encoded[:8]:
        lp, nat = self._head.score_full(ids)
        diffs.append(abs(float((lp[yes_id] - lp[no_id]).item()) - float((nat[yes_id] - nat[no_id]).item())))
    ok = bool(diffs) and max(diffs) <= HEAD_TOL_MAX and statistics.median(diffs) <= HEAD_TOL_MEDIAN
    self.use_prefix_cache = False
    return {
        "ok": ok,
        "format": "outcome",
        "candidates": list(self.cands),
        "candidate_text": [self._tok.decode([x]) for x in self.cands],
        "head_check": {"n": len(diffs), "max": round(max(diffs), 6),
                       "median": round(statistics.median(diffs), 6), "ok": ok},
        "prefix_cache": {"enabled": False, "ok": False, "error": "disabled for outcome"},
    }


def _expand(state, allowed_conds=None, prompt_tag="llama3.1-8b"):
    rows = _expand.orig(state, allowed_conds=allowed_conds, prompt_tag=prompt_tag)
    for q in rows:
        q["messages"] = outcome_messages(q["messages"])
        q["prompt_sha"] = yn._prompt_sha(q["messages"])
    return rows


def main(argv: list[str] | None = None) -> int:
    _expand.orig = yn.expand_state_queries
    yn.expand_state_queries = _expand
    DSRModel.g0_check = _g0
    return yn.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
