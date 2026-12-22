"""A synthetic yes/no backend for EXP1b tests (design section 14), with planted quantities per readout. No model: every
prompt is mapped back from its message text to (item, prompt type, readout).

Content log-odds of a prompt (Yes on "s" = success/present; Yes on "f" = failure/absent):

    l = base + copy[r] * (stated - base)            relevant sentence (posterior or control) on STP / YNP
    l = base + anchor[r] * stated                   irrelevant-number control (box j, object C)
    l = base                                        YN0, ST0, or a posterior readout in ignore_sentence

plus `extra(item, pt, readout)` (planted task, interference or cue effects; default 0) and seeded noise
N(0, noise_sd) per (item, context, readout), shared by both polarities. `base` is the exact posterior log-odds of the
context without its sentence (`build.exact`, the control's neutral history for controls), clipped at +-CLIP; `stated`
is the log-odds of the stated N in M, clipped likewise. With a correct posterior sentence, stated = base, so copying
changes nothing. Yes and No share `mass`: lp_yes = log(mass) + log sigmoid(+-l). A readout in `f_agrees_s` answers
the negative question like the positive one (planted G2 failure).

Interruptions: `fail_after=n` raises KeyboardInterrupt on call n + 1 (a kill); `stop_after=n` calls
`wf.research.lsqb.score.request_stop()` on call n (a clean stop by signal).
"""
from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass, field
from typing import Callable

from wf.research.ls.build import PType
from wf.research.lsq import build as Q
from wf.research.lsqb import build as B

CLIP = 6.0
_INDEX: dict[tuple[str, str], tuple[dict, PType, str]] = {}
_INDEXED: set[str] = set()


def _index_partition(part: str) -> None:
    if part in _INDEXED:
        return
    items = Q.items("smoke") if part == "smoke" else B.items(part)
    tpart = "evaluation" if part == "smoke" else part
    for it in items:
        for r in B.READOUTS:
            for pt in B.types(tpart, r):
                m = B.messages(it, pt, r)
                _INDEX[(m[0]["content"], m[1]["content"])] = (it, pt, r)
    _INDEXED.add(part)


def lookup(msgs: list[dict]) -> tuple[dict, PType, str]:
    k = (msgs[0]["content"], msgs[-1]["content"])
    for part in ("smoke", "practice", "evaluation"):
        if k in _INDEX:
            break
        _index_partition(part)
    return _INDEX[k]


def clip_logit(p: float) -> float:
    if p <= 0:
        return -CLIP
    if p >= 1:
        return CLIP
    return max(-CLIP, min(CLIP, math.log(p / (1 - p))))


def _log_sig(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x > -30 else x


def base_logit(pt: PType) -> float:
    if B.is_control(pt):
        return clip_logit(B.exact(PType("neutral", None, B.CONTROLS[pt.level][0], "-", pt.pol)))
    return clip_logit(B.exact(pt))


def stated_logit(item: dict, pt: PType) -> float:
    if B.is_control(pt):
        _, n, m, _ = B.CONTROLS[pt.level]
    else:
        n, m = B.posterior_fraction(*B._posterior_args(pt))
    return clip_logit(n / m)


@dataclass
class Truth:
    copy: dict = field(default_factory=lambda: {"STP": 0.5, "YNP": 0.5})
    anchor: dict = field(default_factory=lambda: {"STP": 0.0, "YNP": 0.0})
    ignore_sentence: tuple = ()
    extra: Callable[[dict, PType, str], float] = lambda it, pt, r: 0.0
    noise_sd: float = 0.3
    mass: float = 0.95
    f_agrees_s: tuple = ()
    nonfinite_at: str | None = None        # planted: this flat key returns NaN (float check)

    def content(self, it: dict, pt: PType, r: str) -> float:
        base = base_logit(pt)
        l = base
        if r in B.POSTERIOR_READOUTS and r not in self.ignore_sentence:
            st = stated_logit(it, pt)
            if B.is_control(pt) and B.CONTROLS[pt.level][3] == "irr":
                l = base + self.anchor.get(r, 0.0) * st
            else:
                l = base + self.copy.get(r, 0.0) * (st - base)
        return l + self.extra(it, pt, r) + noise(it, pt, r, self.noise_sd)


def noise(it: dict, pt: PType, readout: str, sd: float) -> float:
    if sd == 0:
        return 0.0
    rng = random.Random(zlib.crc32(f"{it['id']}|{B.with_pol(pt, '-').key}|{readout}".encode()))
    return rng.gauss(0.0, sd)


class MockBackend:
    def __init__(self, truth: Truth | None = None, device: str = "MOCK-GPU", fail_after: int | None = None,
                 stop_after: int | None = None, token_gate_ok: bool = True):
        self.t = truth or Truth()
        self.device = device
        self.calls = 0
        self.fail_after, self.stop_after, self.token_gate_ok = fail_after, stop_after, token_gate_ok
        self.gate_prompts = 0

    def yn(self, msgs):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("planted interruption")
        if self.stop_after is not None and self.calls == self.stop_after:
            from wf.research.lsqb import score as SC
            SC.request_stop()
        it, pt, r = lookup(msgs)
        if self.t.nonfinite_at == B.key(r, pt):
            return {"lp_yes": math.nan, "lp_no": -1.0}
        l = self.t.content(it, pt, r)
        sgn = 1.0 if (pt.pol == "s" or r in self.t.f_agrees_s) else -1.0
        lm = math.log(self.t.mass)
        return {"lp_yes": lm + _log_sig(sgn * l), "lp_no": lm + _log_sig(-sgn * l)}

    def token_gate(self, prompts):
        self.gate_prompts = len(prompts)
        return {"ok": bool(self.token_gate_ok), "n_prompts": len(prompts), "problems": [] if self.token_gate_ok
                else ["planted failure"], "n_problems": 0 if self.token_gate_ok else 1}
