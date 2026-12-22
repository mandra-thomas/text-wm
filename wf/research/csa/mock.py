"""A synthetic backend for CSA tests (no model). Every prompt is mapped back to its generator record by
`gen.prompt_hash` of what the scorer passes (system text, user text, success and failure code; None for the NL
arms), so a scorer that passes the wrong text or codes fails the lookup.

Planted readout of a record: l = slope * x + extra(rec) + noise, with x the exact posterior log-odds clipped at
+-CLIP (the settled and deterministic cells, whose posterior is 0 or 1, get -+CLIP) and seeded noise N(0, noise_sd)
per uid. Code arms: lp_succ = log(mass) + log sigmoid(l), lp_fail = log(mass) + log sigmoid(-l). NL arms: the same
with `nl_mass`. Greedy continuations are valid (a code) unless the uid hashes below `g3_invalid`.

Interruptions: `fail_after=n` raises KeyboardInterrupt on call n + 1 (a kill); `stop_after=n` calls
`wf.research.csa.score.request_stop()` on call n (a clean stop by signal). `nonfinite_uid` returns NaN there.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

from wf.research.csa import gen as G

CLIP = 6.0
_INDEX: dict[str, dict] = {}
_DONE: set[str] = set()
CODE_IDS = {"X": 101, "Y": 102, "P": 103, "Q": 104}


def _hash(system: str, user: str, succ, fail) -> str:
    return hashlib.sha256(json.dumps([system, user, succ, fail]).encode()).hexdigest()


def lookup(msgs: list[dict], succ, fail) -> dict:
    k = _hash(msgs[0]["content"], msgs[-1]["content"], succ, fail)
    for part in ("dev", "conf"):
        if k in _INDEX:
            break
        if part not in _DONE:
            for r in G.build(part):
                _INDEX[G.prompt_hash(r)] = r
            _DONE.add(part)
    if k not in _INDEX:
        raise KeyError("mock: prompt not in the generator records")
    return _INDEX[k]


def _log_sig(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x > -30 else x


def exact_x(rec: dict) -> float:
    if rec["exact_logit"] is not None:
        return max(-CLIP, min(CLIP, rec["exact_logit"]))
    return CLIP if Fraction(rec["exact_p"]) == 1 else -CLIP


@dataclass
class Truth:
    slope: float = 0.5
    noise_sd: float = 0.3
    mass: float = 0.9
    nl_mass: float = 0.6
    extra: Callable[[dict], float] = lambda rec: 0.0
    g3_invalid: float = 0.0
    nonfinite_uid: str | None = None

    def l(self, rec: dict) -> float:
        n = random.Random(zlib.crc32(rec["uid"].encode())).gauss(0.0, self.noise_sd) if self.noise_sd else 0.0
        return self.slope * exact_x(rec) + self.extra(rec) + n


class MockBackend:
    def __init__(self, truth: Truth | None = None, device: str = "MOCK-GPU", fail_after: int | None = None,
                 stop_after: int | None = None, token_gate_ok: bool = True):
        self.t = truth or Truth()
        self.device = device
        self.calls = 0
        self.fail_after, self.stop_after, self.token_gate_ok = fail_after, stop_after, token_gate_ok
        self.code_ids: dict[str, int] | None = None
        self.seen_arms: list[str] = []

    def _tick(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("planted interruption")
        if self.stop_after is not None and self.calls == self.stop_after:
            from wf.research.csa import score as SC
            SC.request_stop()

    def token_gate(self, recs: list[dict]) -> dict:
        problems = [] if self.token_gate_ok else ["planted failure"]
        self.code_ids = dict(CODE_IDS)
        return {"ok": not problems, "n_prompts": len(recs), "problems": problems, "n_problems": len(problems),
                "codes": dict(CODE_IDS), "nl_eot": 999, "rendered_tail": {"code": "<mock>", "nl": "<mock>"},
                "gen_ending": "<mock>"}

    def _pair(self, rec, mass):
        if self.t.nonfinite_uid == rec["uid"]:
            return math.nan, -1.0
        l, lm = self.t.l(rec), math.log(mass)
        return lm + _log_sig(l), lm + _log_sig(-l)

    def code_lp(self, msgs, succ, fail) -> dict:
        self._tick()
        rec = lookup(msgs, succ, fail)
        self.seen_arms.append(rec["arm"])
        a, b = self._pair(rec, self.t.mass)
        return {"lp_succ": a, "lp_fail": b, "top": CODE_IDS[succ if a >= b else fail], "lp_top": max(a, b)}

    def nl_lp(self, msgs, replies) -> dict:
        self._tick()
        rec = lookup(msgs, None, None)
        self.seen_arms.append(rec["arm"])
        a, b = self._pair(rec, self.t.nl_mass)
        return {"lp_succ": a, "lp_fail": b, "lp_succ_eot": -0.01, "lp_fail_eot": -0.01}

    def greedy(self, msgs, succ, fail) -> dict:
        self._tick()
        rec = lookup(msgs, succ, fail)
        bad = (zlib.crc32(("g3" + rec["uid"]).encode()) % 10_000) / 10_000 < self.t.g3_invalid
        a, b = self._pair(rec, self.t.mass)
        first = "The" if bad else (succ if a >= b else fail)
        return {"first_id": 7 if bad else CODE_IDS[first], "first_text": first, "text": first + " ...",
                "n_new": 2}
