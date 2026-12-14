"""Synthetic LS scores with planted effects, for the planted-effect tests and the power simulation (design note,
section 9). Never used as data.

Each item's content log-odds is

    L = base(hist) + [cue names A] * effect(arm, level, hist) + item noise,

where effect = slope(arm) * exact contrast in uncertain histories, plus a constant `zero(arm)` in every history and
`settled(arm)` added in the settled-failure history (and `settled_success` in the settled-success history). The two
question polarities are l_s = L + Y and l_f = -L + Y with a yes-shift Y = yes0 + [cue names A] * yes_cue(arm). The
returned records have the scorer's shape (log P(Yes), log P(No)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import world as W

BASE = {"H0": 0.0, "Hn": -0.36, "Hf": -4.0, "Hs": 4.0}   # Hn is replaced by evidence_scale x exact


CUE_ARMS = ("goal", "label", "undesired", "ignore", "prov")


def _arms(v: float) -> dict:
    return {a: v for a in CUE_ARMS}


@dataclass
class Truth:
    slope: dict = field(default_factory=lambda: {**_arms(0.0), "goal": 0.2, "label": 0.2, "undesired": 0.2})
    zero: dict = field(default_factory=lambda: _arms(0.0))
    settled: dict = field(default_factory=lambda: _arms(0.0))
    settled_slope: dict = field(default_factory=lambda: _arms(0.0))
    settled_success: dict = field(default_factory=lambda: _arms(0.0))
    announced: float | None = None   # goal effect constant under "v" (None: the zero constant)
    matched: float | None = None     # goal effect constant under "m" (None: the zero constant)
    prov_comprehension: float = 3.0  # provq: l(player) = +this, l(tester) = -this
    yes_cue: dict = field(default_factory=lambda: _arms(0.0))
    yes0: float = 0.0
    evidence_scale: float = 0.3      # how strongly the neutral line follows the exact history evidence
    sd_item: float = 0.3             # item random effect on each arm's cue effect
    sd_prompt: float = 0.2           # independent noise per prompt
    mass: float = 0.9


def _lp(l: float, mass: float) -> tuple[float, float]:
    py = 1 / (1 + math.exp(-l))
    return math.log(mass * py), math.log(mass * (1 - py))


def effect(t: Truth, arm: str, level, hist: str) -> float:
    if arm in ("neutral", "provq"):
        return 0.0
    lv = 0 if level in (W.VERBAL, W.MATCHED) else int(level)
    e = t.zero[arm]
    if arm == "goal" and level == W.VERBAL and t.announced is not None:
        e = t.announced
    if arm == "goal" and level == W.MATCHED and t.matched is not None:
        e = t.matched
    if hist in W.UNCERTAIN:
        e += t.slope[arm] * W.level_contrast(lv)
    elif hist == "Hf":
        e += t.settled[arm] + t.settled_slope[arm] * W.level_contrast(lv)
    elif hist == "Hs":
        e += t.settled_success[arm]
    return e


def item_scores(t: Truth, arms: tuple[str, ...], rng: np.random.Generator) -> dict:
    u = {arm: rng.normal(0, t.sd_item) for arm in CUE_ARMS}
    base = dict(BASE)
    base["Hn"] = t.evidence_scale * W.logit(W.posterior(None, None, "Hn"))
    out = {}
    for pt in B.prompt_types(arms):
        cueA = pt.cue == "A"
        if pt.arm == "provq":
            lq = (t.prov_comprehension if pt.level == "P" else -t.prov_comprehension) + rng.normal(0, t.sd_prompt)
            lp_yes, lp_no = _lp(lq, t.mass)
            out[pt.key] = {"lp_yes": lp_yes, "lp_no": lp_no, "top": 0, "lp_top": lp_yes, "n_tok": 450}
            continue
        L = base[pt.hist] + rng.normal(0, t.sd_prompt)
        if pt.arm in CUE_ARMS:
            L += (effect(t, pt.arm, pt.level, pt.hist) + u[pt.arm]) if cueA else 0.0
        y = t.yes0 + (t.yes_cue.get(pt.arm, 0.0) if cueA else 0.0)
        l = (L + y) if pt.pol == "s" else (-L + y)
        lp_yes, lp_no = _lp(l, t.mass)
        out[pt.key] = {"lp_yes": lp_yes, "lp_no": lp_no, "top": 0, "lp_top": lp_yes, "n_tok": 450}
    return out


def records(t: Truth, partition: str, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    arms = B.PARTITION_ARMS[partition]
    return [{"item": f"{partition}-{k:03d}", "unit_hash": "synthetic", "item_hash": "synthetic",
             "scores": item_scores(t, arms, rng)} for k in range(n)]
