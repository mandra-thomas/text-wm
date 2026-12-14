"""Exact privileged-share curves from Proposition D (theory_agent_experience.md section 5).

Proposition D: with a share eta of whole episodes from the privileged policy P and 1 - eta from the same-information
policy S (source independent of the state and the goal),

    P_mix(o | h, g, a) = w P_P + (1 - w) P_S,   w = eta Z_P / (eta Z_P + (1 - eta) Z_S),

where Z_pi is the probability of the history and the queried choice under pi. The odds of the source posterior are
therefore eta / (1 - eta) times one per-query number, the source likelihood ratio r = Z_P / Z_S. Given the stored exact
references of the pure arms and of any one mixture, r is identified, and the whole curve in eta follows exactly. The
other stored mixtures are then predictions (a consistency check of Proposition D on the references, not on any model).
"""
from __future__ import annotations

import math

import numpy as np


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def source_ratio(p_P: float, p_S: float, p_mix: float, eta: float) -> float | None:
    """r = Z_P / Z_S from the mixture reference at share eta; None where P and S agree (r is then irrelevant)."""
    if abs(p_P - p_S) < 1e-12:
        return None
    w = (p_mix - p_S) / (p_P - p_S)
    w = min(max(w, 1e-15), 1 - 1e-15)
    return (w / (1 - w)) * (1 - eta) / eta


def p_mix(p_P: float, p_S: float, r: float | None, eta: float) -> float:
    if r is None or eta <= 0:
        return p_S if eta < 1 else p_P
    if eta >= 1:
        return p_P
    w = eta * r / (eta * r + (1 - eta))
    return w * p_P + (1 - w) * p_S


def excess_curve(rows: list, etas, calib: str = "obs_M50", calib_eta: float = 0.5, clip: float = 1e-9) -> dict:
    """Mean exact excess over probes as a function of the privileged share.

    rows: per probe, a dict {line: {"int": p, "obs_P": p, "obs_S": p, calib: p}} for the lines 'aligned' and 'other'.
    The excess of a source is logit(source, aligned) - logit(source, other) minus the same for the interventional
    reference, as in B's theoretical excess."""
    out = {}
    for eta in etas:
        ex = []
        for r in rows:
            d_int = logit(min(max(r["aligned"]["int"], clip), 1 - clip)) - logit(min(max(r["other"]["int"], clip), 1 - clip))
            lg = {}
            for line in ("aligned", "other"):
                c = r[line]
                rr = source_ratio(c["obs_P"], c["obs_S"], c[calib], calib_eta)
                p = min(max(p_mix(c["obs_P"], c["obs_S"], rr, eta), clip), 1 - clip)
                lg[line] = logit(p)
            ex.append(lg["aligned"] - lg["other"] - d_int)
        out[float(eta)] = float(np.mean(ex))
    return out


__all__ = ["source_ratio", "p_mix", "excess_curve", "logit"]
