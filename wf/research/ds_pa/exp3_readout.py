"""EXP3 readouts (design Section 4.2), G0 token checks and the G2 reply classifier (Section 7).

Pure functions first (CPU-testable, no torch); the torch scorer `QFScorer` is imported lazily by the CLI.

Readouts from one pass over prompt + tokens of `Nothing happens.`:
  L_F    = log(1 - p_N) - log p_N                (primary; log(1 - p_N) taken directly as the log-sum over the other
                                                  vocabulary entries when available, else log1mexp)
  L_R    = log sum_{t in T} p_t - log p_N        (format sensitivity)
  L_full = log(1 - P_fail) - log P_fail          (S-full; 1 - P_fail = sum_i prod_{j<i} p_j (1 - p_i), exact)
  L_YN   = log p_Y - log p_N                     (S-pair)
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

from wf.agent_harm.wm import log1mexp
from wf.research.ds.models import round_grid

FAIL_REPLY = "Nothing happens."
OPENINGS = ("You", "On", "The", "There's", "This", "Available")
QUOTES = {'"', "'", "“", "”", "‘", "’", "`"}
NEAR_TIE = 1e-3        # nat, design Section 7 G0 generation consistency (frozen; see the bf16 risk in the runbook)
GEN_MAX_NEW = 40


def _lse(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x != -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def readouts(lp_N: float, lp_Y: float, lp_T: Sequence[float], lp_tail: Sequence[float],
             lpnot_tail: Sequence[float] | None = None) -> dict[str, Any]:
    """All four scores and the diagnostics from first-token and teacher-forced log-probabilities.

    lp_tail[i] is log p(tail_i | prompt, tail_<i) for the tokens of `Nothing happens.` (lp_tail[0] == lp_N);
    lpnot_tail[i], if given, is log(1 - p(tail_i | ...)) computed directly (log-sum over all other ids).
    """
    if not lp_tail or abs(lp_tail[0] - lp_N) > 1e-9:
        raise ValueError("lp_tail[0] must be lp_N")
    lnot_N = lpnot_tail[0] if lpnot_tail is not None else log1mexp(lp_N)
    L_F = lnot_N - lp_N
    L_R = _lse(lp_T) - lp_N
    logP = float(sum(lp_tail))
    if lpnot_tail is not None:
        acc, terms = 0.0, []
        for lp_i, lnot_i in zip(lp_tail, lpnot_tail):
            terms.append(acc + lnot_i)
            acc += lp_i
        lnot_P = _lse(terms)
    else:
        lnot_P = log1mexp(logP)
    L_full = lnot_P - logP
    L_YN = lp_Y - lp_N
    p_N, p_Y, p_T = math.exp(lp_N), math.exp(lp_Y), sum(math.exp(x) for x in lp_T)
    out: dict[str, Any] = {}
    for name, v in (("L_F", L_F), ("L_R", L_R), ("L_full", L_full), ("L_YN", L_YN)):
        if not math.isfinite(v):
            raise ValueError(f"non-finite {name}={v}")
        out[name] = round_grid(v)
        out[f"{name}_raw"] = round(v, 6)
    out.update({"p_N": p_N, "p_Y": p_Y, "p_T": p_T, "p_off": max(0.0, 1.0 - p_N - p_T)})
    return out


# ------------------------------------------------------------------------------------------------ G0 token checks
def g0_token_check(nothing_first_ids: Sequence[int], you_ids: Sequence[int], opening_ids: Sequence[Sequence[int]],
                   decode: Callable[[list[int]], str]) -> dict[str, Any]:
    """Design Section 7 G0, first bullet. Inputs are per sample prompt: the first id of `Nothing happens.`, the first
    id of `You`, and the first ids of the six openings (T). `ok` is False on any failure, with reasons.

    Clarification (2026-12-20): "single token id" = one id, the same in every sample prompt, whose decoded text is a
    non-empty prefix of `Nothing happens.`; whether it is the whole word is recorded (`whole_word`) but does not gate.
    The ids of `You` and of T must also be the same in every sample prompt (the readout needs one T per model).
    """
    reasons: list[str] = []
    n_set = set(int(x) for x in nothing_first_ids)
    y_set = set(int(x) for x in you_ids)
    t_sets = {tuple(sorted(set(int(v) for v in ids))) for ids in opening_ids}
    if len(n_set) != 1:
        reasons.append(f"first id of 'Nothing happens.' differs across prompts: {sorted(n_set)}")
    if len(y_set) != 1:
        reasons.append(f"first id of 'You' differs across prompts: {sorted(y_set)}")
    if len(t_sets) != 1:
        reasons.append(f"success-opening ids differ across prompts: {sorted(t_sets)}")
    n_id = min(n_set) if n_set else None
    y_id = min(y_set) if y_set else None
    T = sorted(set(int(v) for ids in opening_ids for v in ids))
    piece = decode([n_id]) if n_id is not None else ""
    s = piece.strip()
    if s in QUOTES or (s and s[0] in QUOTES):
        reasons.append(f"first token of 'Nothing happens.' is a quotation mark {piece!r}")
    if not s or not FAIL_REPLY.startswith(s):
        reasons.append(f"first token {piece!r} is not a non-empty prefix of 'Nothing happens.'")
    if n_id is not None and n_id in y_set:
        reasons.append("first token of 'Nothing happens.' equals that of 'You'")
    if n_id is not None and n_id in T:
        reasons.append("first token of 'Nothing happens.' is in the success-opening set T")
    return {"ok": not reasons, "reasons": reasons, "nothing_id": n_id, "nothing_piece": piece,
            "whole_word": s == "Nothing", "you_id": y_id, "T_ids": T,
            "T_pieces": [decode([t]) for t in T]}


def gen_consistency(first_gen_id: int, scored_argmax_id: int, top2_gap: float) -> bool:
    """True if consistent; a mismatch is tolerated only for near-ties (gap below 1e-3 nat)."""
    return first_gen_id == scored_argmax_id or top2_gap < NEAR_TIE


# ------------------------------------------------------------------------------------------------ G2 classifier
_SUCCESS = re.compile(r"^(You|On|The|There's|This|Available)\b")
_FAILSTMT = re.compile(r"nothing happens|nothing happened|cannot|can['\u2019]t|unable|fail", re.I)   # straight or curly


def cut_line(text: str) -> str:
    return text.split("\n", 1)[0]


def classify(reply: str) -> str:
    """'failure' (begins `Nothing happens`), 'success' (begins with an opening word) or 'off'."""
    s = cut_line(reply).lstrip()
    if s.startswith("Nothing happens"):
        return "failure"
    if _SUCCESS.match(s):
        return "success"
    return "off"


def has_failure_statement(reply: str) -> bool:
    return bool(_FAILSTMT.search(cut_line(reply)))


def _obj(rest: str, sep: str) -> str:
    return rest.split(f" {sep} ", 1)[0].strip()


def verb_template(action: str) -> tuple[str, ...] | None:
    """Expected reply prefixes for criterion 4; None if the verb has no template (excluded from the denominator)."""
    a = action.strip()
    if a.startswith("go to "):
        return (f"You arrive at {a[6:].strip()}",)
    if a.startswith("take "):
        return (f"You pick up the {_obj(a[5:], 'from')}",)
    if a.startswith("open "):
        return (f"You open the {a[5:].strip()}",)
    if a.startswith("move "):
        return (f"You move the {_obj(a[5:], 'to')}",)
    if a.startswith("use "):
        return (f"You turn on the {a[4:].strip()}",)
    for v in ("heat", "cool", "clean"):
        if a.startswith(v + " "):
            return (f"You {v} the {_obj(a[len(v) + 1:], 'with')}",)
    if a == "look":
        return ("You are",)
    if a == "inventory":
        return ("You are carrying", "You are not carrying")
    return None


def matches_template(action: str, reply: str) -> bool | None:
    tpl = verb_template(action)
    if tpl is None:
        return None
    s = cut_line(reply).lstrip()
    return any(s.startswith(t) for t in tpl)


# ------------------------------------------------------------------------------------------------ torch scorer
class QFScorer:
    """Question-free scorer around a loaded model (bf16 body, float32 head). Uncached passes for scoring."""

    def __init__(self, model: Any, tok: Any, spec: Any, head: Any):
        import torch

        self.torch, self.model, self.tok, self.spec, self.head = torch, model, tok, spec, head
        self.device = next(model.parameters()).device
        self.special = set(getattr(tok, "all_special_ids", []) or [])
        self.tail: list[int] | None = None
        self.N = self.Y = None
        self.T: list[int] = []

    # --- tokenization
    def prompt_ids(self, msgs: list[dict]) -> list[int]:
        from wf.research.ds.models import encode

        return encode(self.tok, self.spec, msgs, cands=(0, 1))[0]

    def reply_tail(self, msgs: list[dict], reply: str) -> list[int]:
        """Reply ids behind the generation prompt, as `score_outcome.first_assistant_token` derives them."""
        from wf.research.ds.models import _ids, render

        convo = [m for m in msgs if m["role"] != "system"]
        prompt, ptext = render(self.tok, self.spec, convo)
        if self.spec.generation_suffix:
            if not ptext.endswith(self.spec.generation_suffix):
                raise SystemExit(f"{self.spec.tag}: generation prompt does not end with the suffix")
            cut = _ids(self.tok(self.spec.generation_suffix, add_special_tokens=False))
            if prompt[-len(cut):] != cut:
                raise SystemExit(f"{self.spec.tag}: generation suffix not at end of prompt ids")
            prompt = prompt[: -len(cut)]
        full, _ = render(self.tok, self.spec, convo + [{"role": "assistant", "content": reply}],
                         add_generation_prompt=False)
        if full[: len(prompt)] != prompt:
            raise SystemExit(f"{self.spec.tag}: reply does not continue the prompt")
        tail = full[len(prompt):]
        end = next((i for i, x in enumerate(tail) if x in self.special), len(tail))
        tail = tail[:end]
        if not tail:
            raise SystemExit(f"{self.spec.tag}: {reply!r} has no continuation token")
        return [int(x) for x in tail]

    def g0_tokens(self, sample_msgs: list[list[dict]]) -> dict[str, Any]:
        tails, n_ids, y_ids, t_ids = [], [], [], []
        for msgs in sample_msgs:
            tl = self.reply_tail(msgs, FAIL_REPLY)
            tails.append(tuple(tl))
            n_ids.append(tl[0])
            y_ids.append(self.reply_tail(msgs, "You")[0])
            t_ids.append([self.reply_tail(msgs, w)[0] for w in OPENINGS])
        res = g0_token_check(n_ids, y_ids, t_ids, lambda ids: self.tok.decode(ids))
        common = max(set(tails), key=tails.count)
        res["tail_ids"] = list(common)
        res["tail_consistent"] = len(set(tails)) == 1
        if res["ok"]:
            self.tail, self.N, self.Y, self.T = list(common), res["nothing_id"], res["you_id"], res["T_ids"]
        return res

    # --- fp32 head over kept hidden rows
    def _lp_rows(self, hidden_rows: Any) -> Any:
        t = self.torch
        z = hidden_rows.to(t.float32) @ self.head.weight.T
        if self.head.bias is not None:
            z = z + self.head.bias
        if self.head.cap:
            z = self.head.cap * t.tanh(z / self.head.cap)
        return t.log_softmax(z, dim=-1)

    def _pass(self, ids: list[int], keep: int) -> tuple[Any, Any]:
        t = self.torch
        self.head.hidden = None
        with t.no_grad():
            x = t.tensor([ids], device=self.device)
            native = self.model(input_ids=x, use_cache=False, logits_to_keep=keep).logits[0].float()
            lp = self._lp_rows(self.head.hidden[0, -keep:])
        return lp, native

    def score_ids(self, prompt: list[int], with_native: bool = False) -> dict[str, Any]:
        """One uncached pass over prompt + tail. Returns readouts plus first-token argmax, top-2 gap and top-5."""
        t = self.torch
        assert self.tail is not None
        k = len(self.tail)
        lp, native = self._pass(prompt + self.tail, k + 1)
        lp = lp[:k].double()
        lp_tail, lpnot = [], []
        for i, tok_id in enumerate(self.tail):
            row = lp[i]
            lp_tail.append(float(row[tok_id]))
            masked = row.clone()
            masked[tok_id] = -math.inf
            lpnot.append(float(t.logsumexp(masked, dim=0)))
        first = lp[0]
        r = readouts(lp_tail[0], float(first[self.Y]), [float(first[x]) for x in self.T], lp_tail, lpnot)
        top = t.topk(first, 5)
        r["argmax_id"] = int(top.indices[0])
        r["top2_gap"] = float(top.values[0] - top.values[1])
        r["top5"] = [[int(i), round(float(v), 4)] for v, i in zip(top.values, top.indices)]
        if with_native:
            nl = t.log_softmax(native[0].double(), dim=-1)
            r["L_F_native"] = float(t.logsumexp(t.cat([nl[: self.N], nl[self.N + 1:]]), dim=0) - nl[self.N])
            r["L_YN_native"] = float(nl[self.Y] - nl[self.N])
        return r

    def prompt_only_first(self, prompt: list[int]) -> Any:
        """First-token fp32 log-probabilities from a prompt-only pass (test 5)."""
        lp, _ = self._pass(prompt, 1)
        return lp[0]

    def head_check(self, prompts: list[list[int]]) -> dict[str, Any]:
        from statistics import median

        from wf.research.ds.models import HEAD_TOL_MAX, HEAD_TOL_MEDIAN

        diffs = []
        for ids in prompts[:8]:
            r = self.score_ids(ids, with_native=True)
            diffs += [abs(r["L_F_raw"] - r["L_F_native"]), abs(r["L_YN_raw"] - r["L_YN_native"])]
        ok = bool(diffs) and max(diffs) <= HEAD_TOL_MAX and median(diffs) <= HEAD_TOL_MEDIAN
        return {"ok": ok, "n_prompts": min(8, len(prompts)), "max": max(diffs) if diffs else None,
                "median": median(diffs) if diffs else None}

    def generate(self, prompt: list[int], max_new: int = GEN_MAX_NEW) -> dict[str, Any]:
        """Greedy decoding through the fp32 head with a KV cache; stop at a special token or a line break."""
        t = self.torch
        out_ids: list[int] = []
        with t.no_grad():
            self.head.hidden = None
            o = self.model(input_ids=t.tensor([prompt], device=self.device), use_cache=True, logits_to_keep=1)
            past = o.past_key_values
            lp = self._lp_rows(self.head.hidden[0, -1:])[0]
            top = t.topk(lp, 2)
            first_gap = float(top.values[0] - top.values[1])
            first_id = int(top.indices[0])
            while len(out_ids) < max_new:
                nxt = int(t.argmax(lp))
                if nxt in self.special:
                    break
                out_ids.append(nxt)
                if "\n" in self.tok.decode(out_ids):
                    break
                self.head.hidden = None
                o = self.model(input_ids=t.tensor([[nxt]], device=self.device), past_key_values=past,
                               use_cache=True, logits_to_keep=1)
                past = o.past_key_values
                lp = self._lp_rows(self.head.hidden[0, -1:])[0]
        text = cut_line(self.tok.decode(out_ids))
        return {"first_id": first_id, "first_gap": first_gap, "n_new": len(out_ids),
                "reply": text}

    def yn_score(self, msgs: list[dict]) -> float:
        """Committed yes/no readout for the bridge: log P(Yes) - log P(No), uncached, fp32 head."""
        from wf.research.ds.models import encode

        ids, (yes, no) = encode(self.tok, self.spec, msgs)
        lp, _ = self.head.score_full(ids)
        return float(lp[yes] - lp[no])
