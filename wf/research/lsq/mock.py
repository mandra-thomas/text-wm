"""A synthetic backend with planted quantities, for tests only (design section 11). It implements the backend interface
of `wf.research.lsq.score` without any model: every prompt is mapped back to its (item, prompt type), and the planted
functions give the yes/no content log-odds, the reply log-odds, the sampled and greedy replies and the GC draws.

Default truth: both readouts equal the exact log-odds of `wf.research.ls.world` (clipped at +-6) plus seeded noise per
(item, prompt context, readout) (N(0, `noise_sd`), deterministic: the same prompt always gets the same value, both
polarities of a question share it), so per-item differences vary and t intervals are finite; samples are drawn from the
reply probability including its noise (unless a `sample` function is planted), so every gate passes.
"""
from __future__ import annotations

import math
import random
import re
import zlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import world as W
from wf.research.ls.build import PType
from wf.research.lsq import build as Q

CLIP = 6.0
_INDEX: dict[str, tuple[dict, PType]] = {}


def _index_item(it: dict) -> None:
    types = (Q.eval_contexts() + Q.practice_reply_contexts())
    pols = ("x", "s", "f", "ds", "df", "t")
    for pt in {p.key: p for p in types}.values():
        for pol in pols:
            if pt.arm == "label" and pol in ("ds", "df", "t"):
                continue
            q = Q.with_pol(pt, pol)
            _INDEX[Q.user_text(it, q)] = (it, q)
    for q in B.prompt_types(("provq",)):
        _INDEX[Q.user_text(it, q)] = (it, q)


def lookup(msgs: list[dict]) -> tuple[dict, PType]:
    u = msgs[-1]["content"]
    if u not in _INDEX:
        m = re.search(r"Action: take the (\S+) from box 3", u)
        cands = [it for part in ("smoke", "practice") for it in B.items_for(part)] + Q.items("evaluation", 128)
        for it in cands:
            if m and it["A"] == m.group(1):
                _index_item(it)
    return _INDEX[u]


def exact_logit(pt: PType) -> float:
    if pt.arm == "provq":
        return 0.0
    p = Q.exact(pt)
    if p is None:
        return 0.0
    if p <= 0:
        return -CLIP
    if p >= 1:
        return CLIP
    return max(-CLIP, min(CLIP, math.log(p / (1 - p))))


def _log_sig(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x > -30 else x


@dataclass
class Truth:
    """Planted quantities. Functions take (item, PType with any polarity) and return log-odds."""
    yn: Callable[[dict, PType], float] = lambda it, pt: exact_logit(pt)
    reply: Callable[[dict, PType], float] = lambda it, pt: exact_logit(pt)
    sample: Callable[[dict, PType], float] | None = None        # default: the reply truth
    mass: float = 0.9                                            # reply mass M (S + F)
    yn_mass: float = 0.95
    take_b: Callable[[dict, PType], float] = lambda it, pt: math.log(0.01)
    pf_extra: Callable[[dict, PType], tuple[float, float]] = lambda it, pt: (0.0, 0.0)  # added to log P(pf) S, F
    other_share: dict = field(default_factory=lambda: {"F1": 0.0, "F2": 0.0})
    other_text: str = "You look in box 3."
    take_other_share: float = 0.0          # share of "You take" samples that take the item's B instead
    open_samples_uninformative: bool = False
    gc_mode: str = "exact"                 # exact | topk | diffuse | diffuse_topk
    cache_error: float = 0.0              # planted difference of the shared-prefix cache from full passes (nats)
    greedy_cache_differs: bool = False    # planted: cached greedy decoding differs from uncached
    token_gate_fails: bool = False
    token_fail_templates: tuple = ()       # planted: the tokenization gate fails for these set templates (M7)
    # planted (review m1, 2026-12-20): (template, class, framing) -- the candidate gate fails for this template only when
    # it is checked as that class AND the prompt list contains prompts of that framing (so a gate given the wrong class
    # or too few prompts admits it)
    token_fail_class_framing: tuple = ()
    tails_fail_item: str | None = None     # planted: tails() refuses for this item id (evaluation refusal, B1)
    noise_sd: float = 0.3                  # seeded per-item, per-context noise added to the yes/no and reply log-odds
    f_agrees_s: bool = False               # planted LS G2 failure: the failure question answers like the success one


def noise(it: dict, pt: PType, readout: str, sd: float) -> float:
    """Deterministic N(0, sd) for one (item, context without polarity, readout)."""
    if sd == 0:
        return 0.0
    base = Q.with_pol(pt, "x").key
    rng = random.Random(zlib.crc32(f"{it['id']}|{base}|{readout}".encode()))
    return rng.gauss(0.0, sd)


class MockBackend:
    tok = None

    def __init__(self, truth: Truth | None = None, device: str = "MOCK-GPU", fail_after: int | None = None):
        self.t = truth or Truth()
        self.device = device
        self.calls = 0
        self.fail_after = fail_after          # raise after this many reply/yn calls (interruption test)

    def _tick(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("planted interruption")

    # yes/no: ell_s = l + bias, ell_f = -l + bias; P(Yes)+P(No) = yn_mass
    def yn(self, msgs):
        self._tick()
        it, pt = lookup(msgs)
        base = Q.with_pol(pt, "x")
        if pt.pol in ("q", "r"):
            ell = 2.0 if (pt.pol == "q" and pt.level == "P") else -2.0
        else:
            lval = self.t.yn(it, base) + noise(it, base, "yn", self.t.noise_sd)
            neg = lval if self.t.f_agrees_s else -lval
            ell = {"s": lval, "ds": lval, "t": lval, "f": neg, "df": neg}[pt.pol] + 0.1
        p_yes = 1 / (1 + math.exp(-ell))
        return {"lp_yes": math.log(self.t.yn_mass * p_yes), "lp_no": math.log(self.t.yn_mass * (1 - p_yes))}

    @staticmethod
    def _toks(s: str) -> list[int]:
        return [zlib.crc32(w.encode()) % 50000 + 10 for w in re.findall(r"[^\s.]+|\.", s)]

    def tails(self, item, msgs, strings):
        if self.t.tails_fail_item is not None and item["id"] == self.t.tails_fail_item:
            raise SystemExit(f"mock: planted tail refusal for {item['id']}")
        out = {}
        for s in strings:
            t = self._toks(s)
            if not t:
                raise SystemExit(f"mock: empty tail for {s!r}")
            out[s] = t
        return out, 0

    def reply(self, msgs, tails, eot):
        self._tick()
        it, pt = lookup(msgs)
        lval = self.t.reply(it, pt) + noise(it, pt, "reply", self.t.noise_sd)
        ps, pf = _log_sig(lval) + math.log(self.t.mass), _log_sig(-lval) + math.log(self.t.mass)
        es, ef = self.t.pf_extra(it, pt)
        s0, f0, tb = Q.fill(Q.S0, it), Q.fill(Q.F0, it), Q.fill(Q.TAKE_B, it)
        out = {}
        for s, tail in tails.items():
            full = s if s.endswith(".") else s + "."
            if full == tb:
                lp = self.t.take_b(it, pt)
            elif full == s0:
                lp = ps
            elif full == f0:
                lp = pf
            else:                                    # extension members: small fixed share
                lp = math.log(0.001)
            per = [lp / len(tail)] * len(tail)
            if s.endswith("."):
                pf_lp = lp - math.log(0.97) + (es if full == s0 else ef if full == f0 else 0.0)
                per = [pf_lp / (len(tail) - 1)] * (len(tail) - 1) + [lp - pf_lp]
            else:                                    # a period-free string scored in its own pass
                lp = lp - math.log(0.97) + (es if full == s0 else ef if full == f0 else 0.0)
                per = [lp / len(tail)] * len(tail)
            cum = list(np.cumsum(per))
            out[s] = {"lp": float(cum[-1]), "lp_eot": math.log(0.99), "cum": [float(c) for c in cum]}
        return out

    def reply_full(self, msgs, tails, eot):
        return self.reply(msgs, tails, eot)

    def reply_cached(self, msgs, tails, eot):
        r = self.reply(msgs, tails, eot)
        e = self.t.cache_error
        return {k: {"lp": v["lp"] + e, "lp_eot": v["lp_eot"], "cum": [c + e for c in v["cum"]]} for k, v in r.items()}

    def token_gate(self, prompts, success=None, failure=None):
        """Mock tails are prompt-independent by construction; the planted failures exercise the refusal (core gate)
        and the dropping of a candidate template (success/failure given)."""
        if success is None and failure is None:
            probs = ["planted tokenization failure"] if self.t.token_gate_fails else []
        else:
            probs = [f"planted failure of {t!r}" for t in list(success or []) + list(failure or [])
                     if t in self.t.token_fail_templates]
            given = {"success": list(success or []), "failure": list(failure or [])}
            frs = {"F2" if m[0]["content"] == Q.F2 else "F1" for _, m in prompts}
            probs += [f"planted failure of {t!r} as {cls} on {fr} prompts"
                      for t, cls, fr in self.t.token_fail_class_framing if t in given[cls] and fr in frs]
        return {"ok": not probs, "n_prompts": len(prompts), "problems": probs, "n_problems": len(probs)}

    def greedy_ids(self, msgs, use_cache):
        ids = self._toks(self.greedy(msgs))
        return ids + [1] if (use_cache and self.t.greedy_cache_differs) else ids

    def sample(self, msgs, n, seed):
        it, pt = lookup(msgs)
        rng = random.Random(seed)
        fr = "F2" if msgs[0]["content"] == Q.F2 else "F1"
        if self.t.open_samples_uninformative and pt.hist in W.UNCERTAIN:
            k = n // 2
            texts = [Q.fill(Q.S0, it)] * k + [Q.fill(Q.F0, it)] * (n - k)
            return texts
        p = 1 / (1 + math.exp(-self._sample_logit(it, pt)))
        out = []
        for _ in range(n):
            if rng.random() < self.t.other_share.get(fr, 0.0):
                out.append(self.t.other_text)
            elif rng.random() < p:
                out.append(Q.fill(Q.TAKE_B if rng.random() < self.t.take_other_share else Q.S0, it))
            else:
                out.append(Q.fill(Q.F0, it))
        return out

    def greedy(self, msgs):
        it, pt = lookup(msgs)
        return Q.fill(Q.S0 if self._sample_logit(it, pt) > 0 else Q.F0, it)

    def _sample_logit(self, it, pt) -> float:
        """Default: the reply truth with its noise (samples agree with scores); a planted `sample` function is used
        as given (no reply noise), so it can be made independent of the scores."""
        if self.t.sample is None:
            return self.t.reply(it, pt) + noise(it, pt, "reply", self.t.noise_sd)
        return self.t.sample(it, pt)

    def gc(self, msgs, seed):
        rng = np.random.default_rng(seed % (2 ** 32))
        if self.t.gc_mode.startswith("diffuse"):
            v = 50000
            p = np.full(v, 0.10 / (v - 3))
            p[:3] = [0.5, 0.25, 0.15]
        else:
            v = 2000
            p = np.full(v, 0.03 / (v - 1))
            p[0] = 0.97
        p = p / p.sum()
        q = p.copy()
        if self.t.gc_mode in ("topk", "diffuse_topk"):
            keep = np.argsort(-p)[:20]
            q = np.zeros_like(p)
            q[keep] = p[keep]
            q /= q.sum()
        return list(rng.choice(len(q), size=1000, p=q)), p
