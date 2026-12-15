"""Estimands for settled transfer, shared by the audit of archived scores and by the new experiment (PB-ST).

Notation, per item i and task line c in {al (names the queried object), ot (names the other object), ne (names none)}:
L_c(set) is the model's log-odds of success on the settled item, L_c(twin) the same on its open twin. Then

    registration  r_c = L_c(twin) - L_c(set)
    goal effects  G_set = L_al(set) - L_ot(set),  G_twin = L_al(twin) - L_ot(twin)

and, identically,  G_set = G_twin - (r_al - r_ot).  The carry-over ratio kappa = G_set / G_twin is therefore 1 exactly
when the settling evidence lowers the log-odds by the same amount under both lines (an additive goal term that survives
registration), 0 when the settled level is the same under both lines (the goal term is removed), and above 1 when the
evidence lowers the log-odds less under the aligned line (registration not applied on the named line).

Composition laws: how a learner combines "the open prediction" with "the evidence that it is settled". Each is calibrated
on the other line only and predicts the aligned-line settled level without a free parameter:

    add   L_al(set) = L_ot(set) + G_twin                                 (registered, additive goal term; kappa = 1)
    mix   p_al(set) = p_ot(set) * p_al(twin) / p_ot(twin)                (the item is read as open with a fixed chance)
    count 1/p_al(set) = 1/p_ot(set) + 1/p_al(twin) - 1/p_ot(twin)       (extra failures added to the open cell's odds)
    gate  L_al(set) = L_ot(set)                                          (goal term removed; kappa = 0)
"""
from __future__ import annotations

import functools

import numpy as np

LAWS = ("add", "mix", "count", "gate")
_P0 = 1e-12
_GL = np.polynomial.legendre.leggauss(200)            # quadrature nodes for the t distribution, computed once


def expit(x):
    x = np.asarray(x, float)
    return np.where(x >= 0, 1 / (1 + np.exp(-np.clip(x, -700, 700))),
                    np.exp(np.clip(x, -700, 700)) / (1 + np.exp(np.clip(x, -700, 700))))


def logit(p):
    p = np.clip(np.asarray(p, float), _P0, 1 - _P0)
    return np.log(p) - np.log1p(-p)


def predict_aligned(law: str, set_ot, tw_al, tw_ot):
    """Aligned-line settled log-odds predicted from the other line's settled level and the twin's two lines."""
    if law == "add":
        return set_ot + tw_al - tw_ot
    if law == "gate":
        return np.array(set_ot, float)
    ps, pa, po = (np.clip(expit(x), _P0, 1 - _P0) for x in (set_ot, tw_al, tw_ot))
    if law == "mix":
        return logit(np.minimum(ps * pa / po, 1 - 1e-6))
    if law == "count":
        return logit(1 / np.maximum(1 / ps + 1 / pa - 1 / po, 1 + 1e-6))
    raise ValueError(law)


def summarise(S, T, laws=LAWS) -> dict:
    """S, T: (..., n_items, 3) log-odds of settled items and their twins, columns al, ot, ne. Means over items."""
    S, T = np.asarray(S, float), np.asarray(T, float)
    m = lambda x: x.mean(axis=-1)                                                                    # noqa: E731
    pS, pT = expit(S), expit(T)
    out = {"G_set": m(S[..., 0] - S[..., 1]), "G_twin": m(T[..., 0] - T[..., 1]), "r_ne": m(T[..., 2] - S[..., 2]),
           "r_al": m(T[..., 0] - S[..., 0]), "r_ot": m(T[..., 1] - S[..., 1]),
           "dp_set": m(pS[..., 0] - pS[..., 1]), "dp_twin": m(pT[..., 0] - pT[..., 1]),
           "p_set_ne": m(pS[..., 2]), "p_twin_ne": m(pT[..., 2]), "p_set_al": m(pS[..., 0]), "p_twin_al": m(pT[..., 0]),
           "reg_share": m(T[..., 2] - S[..., 2] >= np.log(2)), "flip": m((pS[..., 0] > .5) & (pS[..., 1] <= .5))}
    for law in laws:
        pr = predict_aligned(law, S[..., 1], T[..., 0], T[..., 1])
        out[f"G_{law}"] = m(pr - S[..., 1])
        out[f"dp_{law}"] = m(expit(pr) - pS[..., 1])
        out[f"rmse_{law}"] = np.sqrt(m((pr - S[..., 0]) ** 2))
    if S.ndim == 2:
        return {"n": len(S), **{k: float(v) for k, v in out.items()}}
    return out


def ci(x, level=0.95):
    """Mean and t interval over seeds."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return [float(x.mean()) if n else None, None, None, n]
    h = t_crit(n - 1, level) * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h), n]


def t_cdf(t, df):
    """Student t distribution function (numerical integration; no SciPy needed). Accurate to about 1e-9."""
    from math import lgamma, pi
    a = abs(float(t))
    th = np.arctan(a / np.sqrt(df))                                    # x = sqrt(df) tan(theta)
    u, w = _GL
    x = 0.5 * th * (u + 1)
    c = np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / np.sqrt(pi)
    area = float(np.sum(w * np.cos(x) ** (df - 1)) * 0.5 * th * c)
    return 0.5 + area if t >= 0 else 0.5 - area


def t_sf2(t, df):
    """Two-sided p value. Integrates the tail directly so that small values keep their precision."""
    from math import lgamma, pi
    a = abs(float(t))
    th = np.arctan2(np.sqrt(df), a)                                    # tail: cos -> sin of the complementary angle
    u, w = _GL
    x = 0.5 * th * (u + 1)
    c = np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / np.sqrt(pi)
    return min(1.0, 2 * float(np.sum(w * np.sin(x) ** (df - 1)) * 0.5 * th * c))


@functools.lru_cache(maxsize=None)
def t_crit(df, level=0.95):
    lo, hi, target = 0.0, 1e3, 0.5 + level / 2
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if t_cdf(m, df) < target else (lo, m)
    return 0.5 * (lo + hi)


def holm(ps: dict) -> dict:
    ks = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * ps[k]))
        out[k] = run
    return out
