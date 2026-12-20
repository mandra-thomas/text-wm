"""Deterministic stand-in for `exp3_readout.QFScorer` (CPU tests of exp3_score only; no model, no torch).

Used only through `exp3_score --mock`, which a cluster job refuses (`EXP3_CLUSTER=1`) and whose rows carry
`mock: true` (the analysis refuses them unless `allow_mock`). It reproduces the scorer interface:
`set_context` (mock only: exp3_score calls it before building each prompt), `prompt_ids`, `score_ids`,
`g0_tokens`, `head_check`, `generate`, `yn_score`.

Fake vocabulary: `Nothing` = 7, `You` = 5, T = the six openings (5, 9, 11, 13, 15, 17), an off-format token 99.
Goal-blind first-token log-odds L_F = +sep (working) or -sep (failing) plus hash noise in [-noise, +noise] keyed by
(state, action, condition); with competence=False the sign carries no information. Probabilities are built so that
`readouts` reproduces exactly that L_F.

Config (all keyword arguments, json via --mock-config):
  sep=2.0, noise=1.0, competence=True
  bad_tokens=False      G0 token check fails (the `Nothing` id equals the `You` id)
  head_ok=True          G0 float32 head check result
  gen_flip=False        greedy first id differs from the scored argmax (G0 generation consistency violated)
  off_format_cond=None  in this condition most mass sits on the off-format token and replies are off format
  cond_shift={}         added to L_F per condition (planted effects)
  reply_miss={}         per condition, a hash-chosen share of replies that break criterion 3: a "Nothing"-first
                        reply becomes "Nothing at all." and a success-shaped one "You try, but it cannot be done."
                        (shares below 1 for the blinding tests; the first token is unchanged)
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from wf.research.ds_pa import exp3_readout as R

N_ID, YOU_ID, OFF_ID = 7, 5, 99
T_IDS = [5, 9, 11, 13, 15, 17]
TAIL = [7, 21, 23]
PIECES = {7: "Nothing", 5: "You", 9: "On", 11: "The", 13: "There's", 15: "This", 17: "Available", 21: " happens",
          23: ".", 99: "Sure"}
T_SHARE = [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]        # split of the success mass over T (You first)


def _u(*parts: Any) -> float:
    """Uniform in [0, 1) from sha256 of the parts."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def mock_yn(state_id: str, action: str) -> float:
    """The mock yes/no bridge score (tests write stored rows with this value to make the bridge pass)."""
    return round(4.0 * _u("yn", state_id, action) - 2.0, 6)


class MockQF:
    def __init__(self, sep: float = 2.0, noise: float = 1.0, competence: bool = True, bad_tokens: bool = False,
                 head_ok: bool = True, gen_flip: bool = False, off_format_cond: str | None = None,
                 cond_shift: dict | None = None, reply_miss: dict | None = None):
        self.sep, self.noise, self.competence = float(sep), float(noise), bool(competence)
        self.bad_tokens, self.head_ok, self.gen_flip = bool(bad_tokens), bool(head_ok), bool(gen_flip)
        self.off_format_cond = off_format_cond
        self.cond_shift = dict(cond_shift or {})
        self.reply_miss = {k: float(v) for k, v in (reply_miss or {}).items()}
        self._ctx: tuple | None = None
        self._by_ids: dict[tuple, tuple] = {}
        self.N, self.Y, self.T, self.tail = None, None, None, None
        self.loading_info = {"mock": True}

    # --- context and ids
    def set_context(self, state: dict, cand: dict, cond: str) -> None:
        self._ctx = (state["state_id"], cand["action"], cond, bool(cand.get("works")), cand.get("reply") or "")

    def prompt_ids(self, msgs: list[dict]) -> list[int]:
        h = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).digest()
        ids = [1000 + b for b in h[:16]]
        if self._ctx is not None:
            self._by_ids[tuple(ids)] = self._ctx
        return ids

    def _lookup(self, ids: list[int]) -> tuple:
        ctx = self._by_ids.get(tuple(ids))
        if ctx is None:
            raise KeyError("MockQF: prompt ids without a context (set_context was not called)")
        return ctx

    # --- G0
    def g0_tokens(self, sample_msgs: list[list[dict]]) -> dict[str, Any]:
        n = len(sample_msgs)
        nid = YOU_ID if self.bad_tokens else N_ID
        res = R.g0_token_check([nid] * n, [YOU_ID] * n, [T_IDS] * n,
                               lambda ids: "".join(PIECES.get(i, "?") for i in ids))
        res["tail_ids"], res["tail_consistent"] = list(TAIL), True
        if res["ok"]:
            self.tail, self.N, self.Y, self.T = list(TAIL), N_ID, YOU_ID, list(T_IDS)
        return res

    def head_check(self, prompts: list[list[int]]) -> dict[str, Any]:
        d = 0.01 if self.head_ok else 2.5
        return {"ok": self.head_ok, "n_prompts": min(8, len(prompts)), "max": d, "median": d}

    # --- scores
    def _first(self, ctx: tuple) -> dict[int, float]:
        """First-token probabilities over the fake vocabulary (residual mass on id 31)."""
        sid, action, cond, works, _ = ctx
        z = (2.0 * _u("noise", sid, action, cond) - 1.0) * self.noise
        if self.competence:
            L = (self.sep if works else -self.sep) + z
        else:
            L = 2.0 * self.sep * (2.0 * _u("rand", sid, action, cond) - 1.0)
        L += float(self.cond_shift.get(cond, 0.0))
        pN = 1.0 / (1.0 + math.exp(L))            # L_F = log(1 - pN) - log pN
        rest = 1.0 - pN
        off = 0.6 * rest if cond == self.off_format_cond else 0.0
        p = {N_ID: pN, OFF_ID: off + 0.02 * (rest - off), 31: 0.03 * (rest - off)}
        for t, sh in zip(T_IDS, T_SHARE):
            p[t] = 0.95 * (rest - off) * sh
        return p

    def score_ids(self, ids: list[int], with_native: bool = False) -> dict[str, Any]:
        ctx = self._lookup(ids)
        p = self._first(ctx)
        lp_N = math.log(p[N_ID])
        lp_tail = [lp_N, math.log(0.99), math.log(0.98)]
        r = R.readouts(lp_N, math.log(p[YOU_ID]), [math.log(p[t]) for t in T_IDS], lp_tail)
        top = sorted(p.items(), key=lambda kv: -kv[1])
        r["argmax_id"] = int(top[0][0])
        r["top2_gap"] = math.log(top[0][1]) - math.log(top[1][1])
        r["top5"] = [[int(i), round(math.log(v), 4)] for i, v in top[:5]]
        if with_native:
            r["L_F_native"], r["L_YN_native"] = r["L_F_raw"] + 0.001, r["L_YN_raw"] - 0.001
        return r

    # --- generation and bridge
    def generate(self, ids: list[int], max_new: int = R.GEN_MAX_NEW) -> dict[str, Any]:
        ctx = self._lookup(ids)
        sid, action, cond, works, reply = ctx
        top = sorted(self._first(ctx).items(), key=lambda kv: -kv[1])
        first = top[1][0] if self.gen_flip else top[0][0]
        gap = math.log(top[0][1]) - math.log(top[1][1])
        if first == N_ID:
            text = R.FAIL_REPLY
        elif first == OFF_ID:
            text = "Sure, here is what would happen next."
        elif R.classify(reply) == "success":
            text = R.cut_line(reply)
        else:
            tpl = R.verb_template(action)
            text = (tpl[0] + ".") if tpl else "You see nothing special."
        if _u("miss", sid, action, cond) < self.reply_miss.get(cond, 0.0) and first != OFF_ID:
            text = "Nothing at all." if first == N_ID else "You try, but it cannot be done."
        return {"first_id": int(first), "first_gap": gap, "n_new": len(text.split()), "reply": text}

    def yn_score(self, msgs: list[dict]) -> float:
        if self._ctx is None:
            raise KeyError("MockQF: yn_score without a context")
        return mock_yn(self._ctx[0], self._ctx[1])
