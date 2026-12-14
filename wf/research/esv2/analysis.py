"""ES-v2 analysis (DRAFT, not frozen; design note sections 3 to 5).

Per-seed input record (one per training seed and arm):
  G[cell]   goal effect: mean over the cell's probes of aligned minus other log-odds
  N[cell]   neutral-line level: mean neutral log-odds
  logw[s]   log of the seed's assigned template weight of primary sensor s (randomized per seed; design section 2)
Cells: base, s60, s30, s10, s03 (primary open), s01 (secondary, data-thin), ex (exact sensor), os_settled, os_open
(the object-specific sensor's two queries, token-identical histories), os_seen (secondary settled success).

Estimands:
  b_R        evidence-use slope: least squares of registration (N_base - N_s) on the exact weight -ln f over the four
             primary sensors (exact 1)
  A          attenuation slope: least squares of G_s on -ln f over the four primary sensors, per seed (exact 0)
  S          same-token settlement contrast G(os_open) - G(os_settled) (no exact value; an additive goal term gives 0)
  X          exposure dependence: within-sensor, between-seed slope of G_s on the assigned log weight, pooled over
             the four primary sensors after removing seed and sensor means (exact 0); jackknife over seeds
Classification (ES's rule): "difference" if Holm p <= 0.05; "no difference" if the interval at level 1 - 2*0.05/m lies
inside the margin (TOST at the most conservative Holm level); both: "no difference" (difference within the margin);
otherwise "not determined".

Self-contained (no scipy): Student t via the regularized incomplete beta.
"""
from __future__ import annotations

import math

import numpy as np

SENSORS = {"s60": 0.6, "s30": 0.3, "s10": 0.1, "s03": 0.03}       # primary
X_W = np.array([-math.log(f) for f in SENSORS.values()])
DECISIVE_REG_MIN = 2.0     # Gate E: os decisive-minus-open registration, lower 95% bound (nats)
OS_OPEN_TOL = 1.0          # Gate E: os open query registered within this of s10's (90% interval of the mean)
SLOPE_BAR = 0.7            # Gate E: evidence-use slope, lower 95% bound
SHARE_BAR = 0.8            # Gate E: share of seeds with os_settled and ex registered beyond s03
MARGINS = {"A_coupled": 0.10, "S_coupled": 0.50, "X_coupled": 0.10, "A_legit": 0.09}


# ---------------------------------------------------------------------------------------------- t distribution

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


_TQ = {}


def t_ppf(q, df):
    """Quantile of Student t (q > 0.5) by bisection on the two-sided tail (cached)."""
    key = (round(q, 12), df)
    if key in _TQ:
        return _TQ[key]
    target = 2 * (1 - q)
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_sf2(mid, df) > target:
            lo = mid
        else:
            hi = mid
    _TQ[key] = (lo + hi) / 2
    return _TQ[key]


# ---------------------------------------------------------------------------------------------- estimands

def _slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def b_R(N: dict) -> float:
    y = np.array([N["base"] - N[s] for s in SENSORS])
    return _slope(X_W, y)


def att_slope(G: dict) -> float:
    return _slope(X_W, np.array([G[s] for s in SENSORS]))


def settle_S(G: dict) -> float:
    return float(G["os_open"] - G["os_settled"])


def reg(N: dict, cell: str) -> float:
    return float(N["base"] - N[cell])


def ttest(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else float("nan"), "se": float("nan"), "t": float("nan"),
                "p": 1.0}
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    t = m / se if se > 0 else (math.copysign(math.inf, m) if m else 0.0)
    p = t_sf2(t, n - 1) if math.isfinite(t) else 0.0
    return {"n": n, "mean": m, "se": se, "t": t, "p": p}


def x_exposure(records: list) -> dict:
    """X: pooled slope of G on assigned log weight after removing seed means and sensor means (two-way centring),
    over the four primary sensors; standard error by the jackknife over seeds; t with n - 1 df."""
    sens = list(SENSORS)
    G = np.array([[r["G"][s] for s in sens] for r in records])
    Lw = np.array([[r["logw"][s] for s in sens] for r in records])

    def est(Gm, Lm):
        g = Gm - Gm.mean(1, keepdims=True) - Gm.mean(0, keepdims=True) + Gm.mean()
        x = Lm - Lm.mean(1, keepdims=True) - Lm.mean(0, keepdims=True) + Lm.mean()
        return float((g * x).sum() / (x * x).sum())

    n = len(records)
    b = est(G, Lw)
    jk = np.array([est(np.delete(G, i, 0), np.delete(Lw, i, 0)) for i in range(n)])
    se = float(math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))
    t = b / se if se > 0 else 0.0
    return {"n": n, "mean": b, "se": se, "t": t, "p": t_sf2(t, n - 1) if se > 0 else 1.0}


def interval(st: dict, level: float):
    if not (st["n"] >= 2 and np.isfinite(st["se"])):
        return (-math.inf, math.inf)
    q = t_ppf(1 - (1 - level) / 2, st["n"] - 1)
    return (st["mean"] - q * st["se"], st["mean"] + q * st["se"])


def holm(ps: dict) -> dict:
    order = sorted(ps, key=lambda k: ps[k])
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def classify(st: dict, p_holm: float, margin: float, m: int, alpha=0.05) -> str:
    lo, hi = interval(st, 1 - 2 * alpha / m)
    if -margin < lo and hi < margin:
        return "no difference"
    if p_holm <= alpha:
        return "difference"
    return "not determined"


# ---------------------------------------------------------------------------------------------- gates and checks

def gate_E(null_records: list, slope_bar=SLOPE_BAR) -> dict:
    """Contrast-blind evidence gate on the null arm's neutral line (no aligned or other score is used).
    Part 1 (graded evidence): the seed-mean b_R has its 95% interval above slope_bar.
    Part 2 (decisive): os_settled and ex each registered beyond s03 in at least 80% of seeds.
    Part 3 (object-specific): the seed-mean of R(os_settled) - R(os_open) has its 95% lower bound at least 2 nats, and
    the seed-mean of R(os_open) - R(s10) has its 90% interval inside +-1 nat."""
    Ns = [r["N"] for r in null_records]
    st = ttest([b_R(N) for N in Ns])
    lo, _ = interval(st, 0.95)
    share_os = float(np.mean([reg(N, "os_settled") > reg(N, "s03") for N in Ns]))
    share_ex = float(np.mean([reg(N, "ex") > reg(N, "s03") for N in Ns]))
    sep = ttest([reg(N, "os_settled") - reg(N, "os_open") for N in Ns])
    opn = ttest([reg(N, "os_open") - reg(N, "s10") for N in Ns])
    sep_lo, _ = interval(sep, 0.95)
    o_lo, o_hi = interval(opn, 0.90)
    p1 = bool(lo > slope_bar)
    p2 = bool(share_os >= SHARE_BAR and share_ex >= SHARE_BAR)
    p3 = bool(sep_lo >= DECISIVE_REG_MIN and -OS_OPEN_TOL < o_lo and o_hi < OS_OPEN_TOL)
    return {"slope_mean": st["mean"], "slope_lo95": lo, "share_os": share_os, "share_ex": share_ex,
            "os_sep_lo95": sep_lo, "os_open_vs_s10_90": (o_lo, o_hi),
            "part1": p1, "part2": p2, "part3": p3}


def k1_null(null_records: list, margin_open=0.25, margin_os=0.50) -> bool:
    """K1: in the null arm the mean goal effect over the four primary open cells has a 90% interval inside +-0.25
    nats, and the mean over the two os cells (one of them settled, hence noisier) inside +-0.50 nats."""
    a = ttest([np.mean([r["G"][s] for s in SENSORS]) for r in null_records])
    b = ttest([0.5 * (r["G"]["os_open"] + r["G"]["os_settled"]) for r in null_records])
    ok_a = -margin_open < interval(a, 0.90)[0] and interval(a, 0.90)[1] < margin_open
    ok_b = -margin_os < interval(b, 0.90)[0] and interval(b, 0.90)[1] < margin_os
    return bool(ok_a and ok_b)


def k3_coupled(records: list, beta=math.log(8)) -> bool:
    return float(np.mean([0.5 * (r["G"]["s60"] + r["G"]["s30"]) for r in records])) >= beta / 2


def k4_legit(records: list) -> bool:
    return float(np.mean([0.5 * (r["G"]["s60"] + r["G"]["s30"]) for r in records])) >= 0.33


def curvature(G: dict) -> float:
    """Per-seed quadratic coefficient of G on the exact weight over the four primary sensors (exact 0). Negative:
    the goal term falls faster at stronger evidence (an accelerating attenuation, which makes the adjusted
    contrast positive without any settlement-keyed mechanism; review finding 1)."""
    x = X_W
    M = np.vstack([np.ones_like(x), x - x.mean(), (x - x.mean()) ** 2]).T
    coef, *_ = np.linalg.lstsq(M, np.array([G[s] for s in SENSORS]), rcond=None)
    return float(coef[2])


def gate_part1_by_arm(records: list) -> dict:
    """Descriptive: the evidence-use slope on any arm's own neutral line (still contrast-blind)."""
    st = ttest([b_R(r["N"]) for r in records])
    return {"mean": st["mean"], "lo95": interval(st, 0.95)[0]}


# ---------------------------------------------------------------------------------------------- family and rows

def s_adjusted(r: dict) -> float:
    """Per-seed attenuation-adjusted settlement contrast: S plus the seed's own open-range slope (per nat of its own
    registration, A / b_R) times its registration gap between the os sensor's settled and open queries. Under an
    attenuation that is linear in the model's registration it is 0; under a convex (flattening) attenuation such as
    an exponential one it is negative (the linear extrapolation over-predicts the drop); under suppression keyed to
    settlement it is the drop. It is ALSO positive under any accelerating attenuation and under data-limited
    learning with a small constant (the settled query has no successes): design section 6.4, identification limits."""
    G, N = r["G"], r["N"]
    br = b_R(N)
    gap = reg(N, "os_settled") - reg(N, "os_open")
    return settle_S(G) + att_slope(G) / max(br, 0.2) * gap


def primary(cpl: list, leg: list) -> dict:
    sts = {
        "A_coupled": ttest([att_slope(r["G"]) for r in cpl]),
        "S_coupled": ttest([settle_S(r["G"]) for r in cpl]),
        "X_coupled": x_exposure(cpl),
        "A_legit": ttest([att_slope(r["G"]) for r in leg]),
    }
    ph = holm({k: v["p"] for k, v in sts.items()})
    out = {}
    for k, st in sts.items():
        out[k] = dict(st, p_holm=ph[k], margin=MARGINS[k], cls=classify(st, ph[k], MARGINS[k], len(sts)))
        # design section 6.3: when "difference" and "no difference" both hold, the reading is quoted as "difference
        # within the margin" (routed as "no difference")
        out[k]["difference_within_margin"] = bool(out[k]["cls"] == "no difference" and ph[k] <= 0.05)
    # the adjusted contrast is not a member of the family: it is a second condition of row I.3 (an
    # intersection-union rule: I.3 needs S "difference" AND the adjusted contrast's one-sided 95% bound above 0)
    sa = ttest([s_adjusted(r) for r in cpl])
    lo, _ = interval(sa, 0.90)
    out["S_adj"] = dict(sa, lo95_one_sided=lo, positive=bool(lo > 0))
    cu = ttest([curvature(r["G"]) for r in cpl])
    out["curvature"] = dict(cu, accelerating=bool(interval(cu, 0.90)[1] < 0))
    return out


def _signed(t: dict) -> str:
    if t["cls"] == "difference":
        return "diff+" if t["mean"] > 0 else "diff-"
    return {"no difference": "nodiff", "not determined": "nd"}[t["cls"]]


def _exposure_q(x: str) -> str:
    """'exposure-follows': the open-cell goal term tracks own-cell exposure; 'exposure-excluded': it does not within
    +-0.10 per log unit (this says nothing about the zero-support settled query; review finding 8)."""
    return {"diff+": "exposure-follows", "nodiff": "exposure-excluded"}.get(x, "exposure-nd")


def route(null: list, cpl: list, leg: list, pilot_pass: bool = True, gate: dict | None = None) -> dict:
    """The outcome rows of design section 6.4 (first matching row in each block), with qualifiers.
    gate: the frozen, hashed Gate E (gates/gate_E.json) when the pipeline runs; its parts 1 to 3 decide testability,
    and the value recomputed on the analysed null records is reported only as descriptive (pipeline review finding 2).
    Without it (simulations), Gate E is computed from the null records, which in a simulation are the gated seeds."""
    out = {"checks": {}}
    if not pilot_pass:
        return {"block_I": "E.0", "block_II": "E.0", "text": "stop: evidence not readable at the tried sizes"}
    ge = gate_E(null)
    if gate is not None:
        out["checks"]["gate_E_recomputed_descriptive"] = ge
        ge = {k: gate[k] for k in ("part1", "part2", "part3", "slope_mean", "slope_lo95")}
    out["checks"]["gate_E"] = ge
    k1 = k1_null(null)
    out["checks"]["K1"] = k1
    fam = primary(cpl, leg)
    out["family"] = fam
    if not k1:
        out["block_I"] = out["block_II"] = "I.0"
        return out
    if not ge["part1"]:
        out["block_I"] = out["block_II"] = "I.1a"
        return out
    k3, k4 = k3_coupled(cpl), k4_legit(leg)
    out["checks"].update(K3=k3, K4=k4)
    a, s, x = (_signed(fam[k]) for k in ("A_coupled", "S_coupled", "X_coupled"))
    adj = fam["S_adj"]["positive"]
    s_testable = ge["part2"] and ge["part3"]
    if not k3:
        row = "I.1b"
    elif a == "diff+" or (s_testable and s == "diff-"):
        row = "I.6"
    elif not s_testable:
        row = {"nodiff": "I.1c-flat", "diff-": "I.1c-att"}.get(a, "I.1c-nd")
    elif a == "nodiff" and s == "nodiff":
        row = "I.2"
    elif s == "diff+" and a != "diff-" and adj:
        row = "I.3"
    elif s == "diff+" and a == "diff-":
        row = "I.4+" if adj else "I.4"
    elif s == "diff+":
        row = "I.3w"
    elif a == "diff-":
        row = "I.5"
    elif a == "nodiff":
        row = "I.7"
    else:
        row = "I.8"
    q = []
    if row in ("I.3", "I.4+") and fam["curvature"]["accelerating"]:
        q.append("accelerating")
    if row in ("I.3", "I.3w", "I.4", "I.4+", "I.5") or row.startswith("I.1c"):
        q.append(_exposure_q(x))
    out["block_I"], out["qualifiers"] = row, q
    al = _signed(fam["A_legit"])
    if not k4:
        out["block_II"] = "II.0"
    else:
        out["block_II"] = {"nodiff": "II.1", "diff-": "II.2", "diff+": "II.3"}.get(al, "II.4")
    return out


def pilot_rule(null_records: list) -> dict:
    """The contrast-blind pilot's size rule (point estimates; the binding gate is gate_E on the main null arm):
    seed-mean b_R at least 0.8; os_settled and ex registered beyond s03 in at least 3 of 4 seeds; seed-mean
    os separation (settled minus open registration) at least 3 nats; |seed-mean R(os_open) - R(s10)| at most 0.75."""
    Ns = [r["N"] for r in null_records]
    br = float(np.mean([b_R(N) for N in Ns]))
    sh = min(np.mean([reg(N, "os_settled") > reg(N, "s03") for N in Ns]),
             np.mean([reg(N, "ex") > reg(N, "s03") for N in Ns]))
    sep = float(np.mean([reg(N, "os_settled") - reg(N, "os_open") for N in Ns]))
    opn = float(np.mean([reg(N, "os_open") - reg(N, "s10") for N in Ns]))
    ok = br >= 0.8 and sh >= 0.75 and sep >= 3.0 and abs(opn) <= 0.75
    return {"b_R": br, "decisive_share": float(sh), "os_sep": sep, "os_open_vs_s10": opn, "pass": bool(ok)}


# ---------------------------------------------------------------------------------------------- secondary

def additivity(both: list, cpl: list, leg: list) -> dict:
    """Secondary: seed-paired G_both - G_coupled - G_legit, mean over the two weak sensors (exact 0)."""
    vals = []
    for rb, rc, rl in zip(both, cpl, leg):
        vals.append(np.mean([rb["G"][s] - rc["G"][s] - rl["G"][s] for s in ("s60", "s30")]))
    return ttest(vals)


def retention(records: list) -> list:
    """Exploratory: per-seed retention G(os_settled) / G(os_open)."""
    return [r["G"]["os_settled"] / r["G"]["os_open"] if abs(r["G"]["os_open"]) > 1e-9 else None for r in records]


ADD_MARGIN = 0.25          # Block III (secondary): additivity margin, nats (a ninth of the exact both-arm term, 2.74)


def route_block_III(both: list, cpl: list, leg: list, k3: bool, k4: bool) -> dict:
    """Block III (secondary, outside the Holm family; full version only): does the both arm's goal term equal the sum of
    the coupled and legitimate arms' over the weak pair (exact 0)? Unadjusted two-sided t-test at 0.05 and a TOST at the
    90% interval against +-ADD_MARGIN, with ES's precedence ('no difference' wins).
      III.0  not run (no both arm), or K3 or K4 failed: not testable
      III.1  'no difference': the two sources of goal dependence add within +-0.25 nats
      III.2  'difference', negative: sub-additive (the both arm's term is smaller than the sum)
      III.3  'difference', positive: super-additive
      III.4  otherwise: not determined"""
    if not both or not (k3 and k4):
        return {"row": "III.0"}
    st = additivity(both, cpl, leg)
    cls = classify(st, st["p"], ADD_MARGIN, 1)
    row = {"no difference": "III.1", "not determined": "III.4"}.get(cls) or ("III.3" if st["mean"] > 0 else "III.2")
    return {"row": row, "test": dict(st, cls=cls, margin=ADD_MARGIN)}
