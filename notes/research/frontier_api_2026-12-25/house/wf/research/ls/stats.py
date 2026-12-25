"""Shared readouts and statistics for LS gates and analysis (design note, section 7).

Per prompt, l = log P(Yes) - log P(No) at the answer position. With both question polarities, the content log-odds of
success is L = (l_s - l_f) / 2 and the yes-shift is Y = (l_s + l_f) / 2; with the success polarity only, L = l_s.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import stats as sps

from wf.research.ls import build as B
from wf.research.ls import world as W


def ell(rec: dict) -> float:
    return rec["lp_yes"] - rec["lp_no"]


def content(scores: dict, arm: str, level, hist: str, cue: str, polarity_avg: bool) -> float:
    lv = "-" if level is None else str(level)
    s = ell(scores[f"{arm}|{lv}|{hist}|{cue}|s"])
    if not polarity_avg:
        return s
    return (s - ell(scores[f"{arm}|{lv}|{hist}|{cue}|f"])) / 2


def yes_shift(scores: dict, arm: str, level, hist: str, cue: str) -> float:
    lv = "-" if level is None else str(level)
    return (ell(scores[f"{arm}|{lv}|{hist}|{cue}|s"]) + ell(scores[f"{arm}|{lv}|{hist}|{cue}|f"])) / 2


def delta(scores: dict, arm: str, level, hist: str, polarity_avg: bool) -> float:
    """Cue names A minus cue names B, content log-odds."""
    return content(scores, arm, level, hist, "A", polarity_avg) - content(scores, arm, level, hist, "B", polarity_avg)


def delta_prob(scores: dict, arm: str, level, hist: str, polarity_avg: bool) -> float:
    s = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    return (s(content(scores, arm, level, hist, "A", polarity_avg))
            - s(content(scores, arm, level, hist, "B", polarity_avg)))


def item_slope(scores: dict, arm: str, hists: Iterable[str], polarity_avg: bool,
               levels: Iterable[int] = W.LEVEL_ORDER) -> float:
    """OLS slope (with intercept) of the item's contrasts on the exact uncertain-history contrast of each level."""
    xs, ys = [], []
    for h in hists:
        for lv in levels:
            xs.append(W.level_contrast(lv))
            ys.append(delta(scores, arm, lv, h, polarity_avg))
    x, y = np.array(xs), np.array(ys)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def tsummary(vals: Iterable[float], alpha: float = 0.05) -> dict:
    """Mean over items with a t interval (items are the independent units), two-sided p against 0."""
    v = np.asarray(list(vals), dtype=float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    if n > 1 and se > 0:
        q95 = sps.t.ppf(1 - alpha / 2, n - 1)
        q90 = sps.t.ppf(0.95, n - 1)
        p = float(2 * sps.t.sf(abs(m) / se, n - 1))
    else:
        q95 = q90 = float("nan")
        p = 0.0 if (n > 1 and m != 0) else 1.0
    return {"estimate": m, "se": se, "sd_item": sd, "n_items": n, "ci95": [m - q95 * se, m + q95 * se],
            "ci90": [m - q90 * se, m + q90 * se], "p": p,
            "standardized": (m / sd) if sd and sd > 0 else None}


def mass(rec: dict) -> float:
    return math.exp(rec["lp_yes"]) + math.exp(rec["lp_no"])

