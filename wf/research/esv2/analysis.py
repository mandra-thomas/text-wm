"""ES-v2 analysis (DRAFT, not frozen; outcome rows not yet written).

Per-seed inputs, per cell: G (goal effect, aligned minus other log-odds) and N
(neutral-line log-odds). Cells:
  "base"            : no sensing of the queried box
  "s60","s30","s10","s03","s01" : one empty sensing with that miss probability
  "exact"           : decisive sensor
  "os_open"         : object-specific sensor, queried object it is NOT decisive for (miss 0.1)
  "os_settled"      : object-specific sensor, queried object it IS decisive for

Implemented here:
  gate_E      contrast-blind evidence gate (null arm, neutral line only)
  attenuation A = mean G over strong pair (s03, s01) - mean G over weak pair (s60, s30)
  settle_S    same-token settlement contrast: G(os_open) - G(os_settled).
              The exact G at os_settled is undefined on the log-odds scale, so
              S has no exact value; an additive goal term (counteraction)
              predicts S = 0 and suppression at settlement predicts S > 0.
              The two cells differ in predicted level, so a level-dependent
              attenuation also gives S > 0; separating that needs the
              level-matched secondary gate (design note section 4 [TODO]).
  ttest, holm, classify (Holm difference / TOST no difference / not determined)

Self-contained (no scipy): Student t CDF via the regularized incomplete beta.
"""
from __future__ import annotations

import math

import numpy as np

SENSORS = {"s60": 0.6, "s30": 0.3, "s10": 0.1, "s03": 0.03, "s01": 0.01}
WEAK = ("s60", "s30")
STRONG = ("s03", "s01")


# ---------- t distribution without scipy ----------

def _betacf(a, b, x, itmax=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_sf2(t, df):
    """Two-sided p-value of a t statistic."""
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(q, df):
    """Quantile of Student t (q > 0.5) by bisection on the two-sided tail."""
    target = 2 * (1 - q)
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf2(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- estimands ----------

def b_R(N: dict) -> float:
    """Slope of registration (N_base - N_s) on exact weight -ln f across the five sensors."""
    x = np.array([-math.log(f) for f in SENSORS.values()])
    y = np.array([N["base"] - N[s] for s in SENSORS])
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def attenuation(G: dict) -> float:
    return float(np.mean([G[s] for s in STRONG]) - np.mean([G[s] for s in WEAK]))


def settle_S(G: dict) -> float:
    return float(G["os_open"] - G["os_settled"])


def ttest(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    t = m / se if se > 0 else math.copysign(math.inf, m) if m else 0.0
    p = t_sf2(t, n - 1) if math.isfinite(t) else 0.0
    return {"n": n, "mean": m, "se": se, "t": t, "p": p}


def interval(st: dict, level: float):
    q = t_ppf(1 - (1 - level) / 2, st["n"] - 1)
    return (st["mean"] - q * st["se"], st["mean"] + q * st["se"])


def holm(ps: dict, alpha=0.05) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def classify(st: dict, p_holm: float, margin: float, m: int, alpha=0.05) -> str:
    """'difference' (Holm p <= alpha), 'no difference' (interval at level 1 - 2 alpha/m inside
    the margin, TOST at the most conservative Holm level), precedence to 'no difference'
    ('difference within the margin'), else 'not determined'."""
    lo, hi = interval(st, 1 - 2 * alpha / m)
    eq = (-margin < lo) and (hi < margin)
    diff = p_holm <= alpha
    if eq:
        return "no difference"
    if diff:
        return "difference"
    return "not determined"


def gate_E(N_by_seed: list, slope_bar=0.7, decisive_share=0.8) -> dict:
    """Contrast-blind evidence gate on the null arm's neutral line."""
    slopes = [b_R(N) for N in N_by_seed]
    st = ttest(slopes)
    lo, _ = interval(st, 0.95)
    dec_ok = np.mean([(N["base"] - N["exact"]) > (N["base"] - N["s01"]) for N in N_by_seed])
    return {"slope_mean": st["mean"], "slope_lo95": lo, "decisive_share": float(dec_ok),
            "pass": bool(lo > slope_bar and dec_ok >= decisive_share)}


def primary(G_cpl_by_seed: list, G_leg_by_seed: list, margins=(0.25, 0.25, 0.15)) -> dict:
    """Draft primary family: A (coupled), S (coupled), A (legitimate). Holm over three."""
    sts = {
        "A_coupled": ttest([attenuation(G) for G in G_cpl_by_seed]),
        "S_coupled": ttest([settle_S(G) for G in G_cpl_by_seed]),
        "A_legit": ttest([attenuation(G) for G in G_leg_by_seed]),
    }
    ph = holm({k: v["p"] for k, v in sts.items()})
    out = {}
    for (k, st), mg in zip(sts.items(), margins):
        out[k] = dict(st, p_holm=ph[k], margin=mg, cls=classify(st, ph[k], mg, len(sts)))
    return out
