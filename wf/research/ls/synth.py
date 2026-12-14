"""Synthetic LS scores with planted effects, for the planted-effect tests and the power simulation (design note,
section 9). Never used as data.

Each item's content log-odds is

    L = base(hist) + [cue names A] * (effect(arm, level, hist) + u_arm + w_arm * exact contrast + e_arm,level,hist)
        + prompt noise,

where effect = slope(arm) * exact contrast in open histories, plus a constant `zero(arm)` in every history (replaced
by `announced` or `matched` for those goal levels), `settled(arm)` and `settled_slope(arm)` added where failure is
settled and `settled_success(arm)` where success is settled. Item noise has three parts (review finding 3): a random
intercept u_arm (SD sd_item), a random slope w_arm (SD sd_slope, correlated `slope_corr` between the cue arms) and an
item-by-cell term e (SD sd_cell), plus an object effect shared by items with the same action object (SD sd_object).
The two question polarities are l_s = L + Y and l_f = -L + Y with a yes-shift Y = yes0 + [cue names A] * yes_cue(arm).
The provenance comprehension prompts get l = +/- prov_comprehension (question q) and -prov_blind (question r).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import world as W

BASE = {"H0": 0.0, "Hn": -0.36, "Hf": -4.0, "Hs": 4.0}   # Hn is replaced by evidence_scale x exact
CUE_ARMS = ("goal", "label", "card", "desired", "undesired", "ignore", "prov")


def _arms(v: float) -> dict:
    return {a: v for a in CUE_ARMS}


@dataclass
class Truth:
    slope: dict = field(default_factory=lambda: {**_arms(0.0), "goal": 0.2, "label": 0.2, "card": 0.2,
                                                 "desired": 0.2, "undesired": 0.2})
    zero: dict = field(default_factory=lambda: _arms(0.0))
    settled: dict = field(default_factory=lambda: _arms(0.0))
    settled_slope: dict = field(default_factory=lambda: _arms(0.0))
    settled_success: dict = field(default_factory=lambda: _arms(0.0))
    announced: float | None = None   # goal effect constant under "v" (None: the zero constant)
    matched: float | None = None     # goal effect constant under "m" (None: the zero constant)
    prov_comprehension: float = 3.0  # provq question q: l(player) = +this, l(tester) = -this
    prov_blind: float = 3.0          # provq question r: l = -this under both statements
    yes_cue: dict = field(default_factory=lambda: _arms(0.0))
    yes0: float = 0.0
    evidence_scale: float = 0.3      # how strongly the neutral line follows the exact history evidence
    sd_item: float = 0.3             # item random intercept on each arm's cue effect
    sd_slope: float = 0.0            # item random slope on the exact contrast
    slope_corr: float = 0.5          # correlation of the random slopes across arms
    sd_cell: float = 0.0             # item-by-level-by-history noise on the cue effect
    sd_object: float = 0.0           # effect shared by items with the same action object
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


@functools.lru_cache(maxsize=None)
def _ptypes(arms: tuple[str, ...]) -> tuple:
    return tuple(B.prompt_types(arms))


@functools.lru_cache(maxsize=None)
def _contrast(level, hist: str) -> float:
    lv = 0 if level in (W.VERBAL, W.MATCHED) else int(level)
    return W.level_contrast(lv) if hist in W.UNCERTAIN else 0.0


def item_scores(t: Truth, arms: tuple[str, ...], rng: np.random.Generator, obj_effect: float = 0.0) -> dict:
    pts = _ptypes(tuple(arms))
    n = len(pts)
    u = dict(zip(CUE_ARMS, rng.normal(0, t.sd_item, len(CUE_ARMS))))
    z0 = rng.normal()
    zs = rng.normal(size=len(CUE_ARMS))
    w = {arm: t.sd_slope * (math.sqrt(t.slope_corr) * z0 + math.sqrt(1 - t.slope_corr) * z)
         for arm, z in zip(CUE_ARMS, zs)}
    noise_p = rng.normal(0, t.sd_prompt, n)
    noise_c = rng.normal(0, t.sd_cell, n) if t.sd_cell > 0 else np.zeros(n)
    base = dict(BASE)
    base["Hn"] = t.evidence_scale * W.logit(W.posterior(None, None, "Hn"))
    ls = np.empty(n)
    for i, pt in enumerate(pts):
        cue_a = pt.cue == "A"
        if pt.arm == "provq":
            if pt.pol == "q":
                lq = t.prov_comprehension if pt.level == "P" else -t.prov_comprehension
            else:
                lq = -t.prov_blind
            ls[i] = lq + noise_p[i]
            continue
        L = base[pt.hist] + noise_p[i]
        if pt.arm in CUE_ARMS and cue_a:
            L += (effect(t, pt.arm, pt.level, pt.hist) + u[pt.arm] + w[pt.arm] * _contrast(pt.level, pt.hist)
                  + obj_effect + noise_c[i])
        y = t.yes0 + (t.yes_cue.get(pt.arm, 0.0) if cue_a else 0.0)
        ls[i] = (L + y) if pt.pol == "s" else (-L + y)
    py = 1 / (1 + np.exp(-ls))
    lp_yes = np.log(t.mass * py)
    lp_no = np.log(t.mass * (1 - py))
    return {pt.key: {"lp_yes": float(a), "lp_no": float(b), "top": 0, "lp_top": float(a), "n_tok": 450}
            for pt, a, b in zip(pts, lp_yes, lp_no)}


def records(t: Truth, partition: str, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    arms = B.PARTITION_ARMS[partition]
    items = B.items_for(partition, n)
    objs = {o: rng.normal(0, t.sd_object) for o in sorted({it["A"] for it in items})}
    return [{"item": it["id"], "unit_hash": "synthetic", "item_hash": "synthetic",
             "scores": item_scores(t, arms, rng, objs[it["A"]])} for it in items]
