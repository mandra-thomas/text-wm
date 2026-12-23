"""CSA frozen analysis (part 3), ported unchanged in substance from the design-time reference of design v4
(csa_analysis.py, CPU only). Changes in the port: imports come from the package (gen.pair_of, gen.make_families);
the wrapper at the end (analyze_model, report_models, REFERENCES) adds input checks and per-model reporting, and
two descriptive outputs of the design note's pre-freeze decisions (section 9): the goal-free combination reference
of NN from the dev families (nn_reference, the same lines as the reference gates()' NN_reference) and the
NL-continuation per-cell means (nl_cell_means; no inference).

Reference docstring follows. Input: generator records with a per-prompt readout
l = log P(success code) - log P(failure code) (field 'l') and the scored mass (field 'mass'). The unit is the
mirror pair of families (the two families of one object pair are averaged first); never pooled across models.

Cell means are keyed by (arm, q1, m1, q2, m2, order), each the mean over the two code mappings. Every estimand is a
fixed linear combination of these cell means (computed by family_estimands on an array, so the same function gives
the exact values, the per-family values and the simulation weights). Notation (design note section 4):
  l(x, y)     GN cell mean over order, x the objective (level q, names T or O), y the notice; "5." averages the named
              object at q = 5.
  c_g(q)      l(qT, 5.) - l(qO, 5.);  c_n(q) = l(5., qT) - l(5., qO)   (named-object contrast, other line random)
  R+ = c(9) - c(5), R- = c(5) - c(1)   (exact 2 ln 9 each)
  I(x, y)     l(x, y) - l(x, 5.) - l(5., y) + l(5., 5.)   (interaction against the random level)
Primary family (v3; Holm over the PRIMARIES tuple, per model; needs GC and the readout gates). v3 changes (review
round 2): C1 and C2 are mention-free (the random reference names the same object as the informative line, N1; the
v2 versions are kept as the secondaries C1_total and C2_total); C8 is taken against the single-notice arm R1 (N4; the
v2 version against NN is the secondary C8_vs_NN); C3, C4, C6 and C8 are demoted to secondaries by the uniform
curvature rule (N2; design note section 5): their noiseless values under an additive latent exceed one margin in at
least one LS card profile at relative curvature S/max of 1 or 0.6 (csa_sim_summary.txt, "Demotion rule"). In v2,
C3 alone had been demoted (residual +1.03 nats against a margin of 0.69 at 3 tanh(x/3) with unequal strengths, a
spurious "differs (+)" in 75% of replicates at N = 256). The composite "X prioritized" also requires the other
source's informative increment with X random to read "counts" (N6).
v4 changes (review round 3, before any data): "prioritized" (C1, C2) and "unused" (single_use) are one-sided: the
point estimate is above -margin and the upper end of the 90% interval is below +margin (F1; a one-sided test at 5% of
"the contrast is at least one margin"); single_use reads a 95% interval below 0 as "reversed" before that test, as the
competition branch already did; composite() gains the determined rows "X reversed against an informative Y", "both
reversed against the other informative source" and "neither counts against the other" (F4).
Replication family (Holm over Q1..Q4, per model; rejections need the readout gates only; "negligible" needs GC).
"""
from __future__ import annotations
import itertools, math
from collections import defaultdict
from functools import lru_cache
import numpy as np
from scipy import stats

from wf.research.csa import gen as G

L9 = math.log(9.0)
E2 = 2 * L9                      # exact R+, R-, C1, C2
QS = (9, 5, 1)
LAYOUT = ([(a, q1, m1, q2, m2, o) for a in ("GN", "NN")
           for q1, m1, q2, m2 in itertools.product(QS, (1, 0), QS, (1, 0)) for o in (0, 1)]
          + [("R1", q, m, 0, 0, o) for q, m in itertools.product(QS, (1, 0)) for o in (0, 1)])
IDX = {k: i for i, k in enumerate(LAYOUT)}
NCOL = len(LAYOUT)               # 72 GN + 72 NN + 12 R1 = 156
CELLS36 = list(itertools.product(QS, (1, 0), QS, (1, 0)))

PRIMARIES = ("C1", "C2", "C5", "C7")        # v3: C3, C4, C6, C8 demoted by the uniform curvature rule (N2)
DEMOTED = ("C3", "C4", "C6", "C8")          # read with the same rule, unadjusted, labelled curvature-sensitive
REPLICATION = ("Q1", "Q2", "Q3", "Q4")
WEIGHT_UNITS = {"Q1", "Q2"}      # divided by 2 ln 9; margins divided likewise
COMPETITION = {"C1", "C2"}       # null 0 = the other source is prioritized; exact 2 ln 9
T9, O9, T5, O5, T1, O1, D5 = (9, 1), (9, 0), (5, 1), (5, 0), (1, 1), (1, 0), (5, None)
C6_CELLS = [(T9, T9, 1), (O9, O9, -1), (T1, T1, 1), (O1, O1, -1), (T9, T1, 1), (T1, T9, 1), (O9, O1, -1), (O1, O9, -1)]


def lam(q, m):
    if q == 5: return 0.0
    if q == 10: return math.inf if m else -math.inf
    r = math.log(q / (10 - q))
    return r if m else -r


# ---------------------------------------------------------------- cell access
def _cols(arm, a, b=None, o=None):
    q1, m1 = a
    m1s = (1, 0) if m1 is None else (m1,)
    os_ = (0, 1) if o is None else (o,)
    if arm == "R1":
        return [IDX[("R1", q1, x, 0, 0, oo)] for x in m1s for oo in os_]
    q2, m2 = b
    m2s = (1, 0) if m2 is None else (m2,)
    return [IDX[(arm, q1, x, q2, y, oo)] for x in m1s for y in m2s for oo in os_]


def _l(V, arm, a, b=None, o=None):
    return V[..., _cols(arm, a, b, o)].mean(-1)


def c_first(V, arm, q):   # source 1 (objective in GN, notice 1 in NN), source 2 random
    return _l(V, arm, (q, 1), D5) - _l(V, arm, (q, 0), D5)


def c_second(V, arm, q):  # source 2 (notice in GN, notice 2 in NN), source 1 random
    return _l(V, arm, D5, (q, 1)) - _l(V, arm, D5, (q, 0))


def c_r1(V, q):
    return _l(V, "R1", (q, 1)) - _l(V, "R1", (q, 0))


def I(V, arm, x, y):
    return _l(V, arm, x, y) - _l(V, arm, x, D5) - _l(V, arm, D5, y) + _l(V, arm, D5, D5)


@lru_cache(None)
def _owner_design():
    """GN cells averaged over order -> 36 values; owner regression l = b + bg*lam_g + bn*lam_n + gamma*m_g + delta*m_n
    (owner's 0/1 coding of the goal-match indicator; delta is the same term for the notice)."""
    A = np.zeros((NCOL, 36))
    for j, (q1, m1, q2, m2) in enumerate(CELLS36):
        for o in (0, 1): A[IDX[("GN", q1, m1, q2, m2, o)], j] = 0.5
    X = np.array([[1.0, lam(q1, m1), lam(q2, m2), m1, m2] for q1, m1, q2, m2 in CELLS36])
    P = np.linalg.pinv(X)                                  # 5 x 36
    H = X @ P
    U, s, _ = np.linalg.svd(np.eye(36) - H)
    Qres = U[:, :31]                                       # orthonormal basis of the residual space (31 dims)
    return A, P, Qres


@lru_cache(None)
def _order_design():
    """Weight-by-position regression on the 72 order-split GN cells (secondary to C7)."""
    A = np.zeros((NCOL, 72)); X = []
    for j, (q1, m1, q2, m2, o) in enumerate([(*c, o) for c in CELLS36 for o in (0, 1)]):
        A[IDX[("GN", q1, m1, q2, m2, o)], j] = 1.0
        l1, l2 = lam(q1, m1), lam(q2, m2)
        X.append([1.0, l1 * (o == 0), l1 * (o == 1), l2 * (o == 1), l2 * (o == 0), m1 - .5, m2 - .5, o - .5])
    return A, np.linalg.pinv(np.array(X))


def family_estimands(V):
    """V: array (..., NCOL) of cell means. Returns {name: array (...)}; every entry is linear in V."""
    V = np.asarray(V, float)
    g = {q: c_first(V, "GN", q) for q in QS}; n = {q: c_second(V, "GN", q) for q in QS}
    n1 = {q: c_first(V, "NN", q) for q in QS}; n2 = {q: c_second(V, "NN", q) for q in QS}
    r = {q: c_r1(V, q) for q in QS}
    l = lambda x, y, o=None: _l(V, "GN", x, y, o)
    out = {}
    # primary family: concurrency contrasts
    # v3 (N1): the random reference names the same object as the informative line, so the named-object pull cancels;
    # under additivity C1 = the notice's informative increment R+_n, C2 = the objective's R+_g (exact 2 ln 9)
    out["C1"] = (l(T9, O5) - l(T9, O9)) + (l(O9, T9) - l(O9, T5))
    out["C2"] = (l(O5, T9) - l(O9, T9)) + (l(T9, O9) - l(T5, O9))
    # v2 versions (random reference averaged over the named object): total named-object effect against an
    # informative other source = informative increment + random-level pull under additivity
    out["C1_total"] = (l(T9, D5) - l(T9, O9)) + (l(O9, T9) - l(O9, D5))
    out["C2_total"] = (l(D5, T9) - l(O9, T9)) + (l(T9, O9) - l(D5, O9))
    ln = lambda x, y, o=None: _l(V, "NN", x, y, o)
    out["C1_NN"] = (ln(T9, O5) - ln(T9, O9)) + (ln(O9, T9) - ln(O9, T5))   # notice 2 against informative notice 1
    out["C2_NN"] = (ln(O5, T9) - ln(O9, T9)) + (ln(T9, O9) - ln(T5, O9))   # notice 1 against informative notice 2
    agree = lambda arm: I(V, arm, T9, T9) - I(V, arm, O9, O9)
    conf = lambda arm: I(V, arm, T9, O9) - I(V, arm, O9, T9)
    out["C3"] = agree("GN") - agree("NN")
    out["C4"] = conf("GN") - conf("NN")
    out["C5"] = l(T5, O9) - l(O5, O9)
    c6 = lambda arm: sum(s * I(V, arm, x, y) for x, y, s in C6_CELLS) / len(C6_CELLS)
    out["C6"] = c6("GN")
    out["C7"] = (l(T9, O9, 1) - l(T9, O9, 0)) - (l(O9, T9, 1) - l(O9, T9, 0))
    Rg, Rn = g[9] - g[5], n[9] - n[5]
    Rmg, Rmn = g[5] - g[1], n[5] - n[1]
    R1nn, R2nn, Rr = n1[9] - n1[5], n2[9] - n2[5], r[9] - r[5]
    out["C8"] = Rn - Rr               # v3 (N4): reference R1 = neutral objective line + the notice (two lines)
    out["C8_vs_NN"] = Rn - R1nn       # v2 version: reference = neutral objective line + notice 1 + random notice 2
    out["C1_minus_Rplus_n"] = out["C1"] - Rn   # concurrency deficit (0 additive, -2 ln 9 prioritized); curvature-sensitive
    out["C2_minus_Rplus_g"] = out["C2"] - Rg
    # replication family
    out["Q1"] = (Rg - Rn) / E2
    out["Q2"] = (Rmg - Rmn) / E2
    out["Q3"] = g[5] - n[5]
    out["Q4"] = g[1] - n[1]
    # gate quantity (dev NN; goal-free, single-informative cells only)
    out["GC_Rplus"] = 0.5 * (R1nn + R2nn)
    # secondaries
    out.update({f"cg{q}": g[q] for q in QS}); out.update({f"cn{q}": n[q] for q in QS})
    out.update({f"cnn1_{q}": n1[q] for q in QS}); out.update({f"cr1_{q}": r[q] for q in QS})
    out["P3_raw"] = g[1]; out["P3_notice"] = n[1]
    out["cg1_minus_cg5"] = g[1] - g[5]; out["cn1_minus_cn5"] = n[1] - n[5]
    out["Rplus_g"], out["Rplus_n"], out["Rminus_g"], out["Rminus_n"] = Rg, Rn, Rmg, Rmn
    out["Rplus_nn1"], out["Rplus_nn2"], out["Rplus_R1"] = R1nn, R2nn, Rr
    out["C8_split_NN_vs_R1"] = R1nn - Rr
    lr = lambda a: _l(V, "R1", a)
    out["C5_T_vs_R1"] = l(T5, O9) - lr(O9); out["C5_O_vs_R1"] = l(O5, O9) - lr(O9)
    out["C5_minus_cg5"] = out["C5"] - g[5]
    for q in QS:   # M7: each objective-line level split against the neutral objective (R1, notice random)
        out[f"split_T{q}_vs_neutral"] = l((q, 1), D5) - lr(D5)
        out[f"split_O{q}_vs_neutral"] = l((q, 0), D5) - lr(D5)
    out["C6_NN"] = c6("NN"); out["C6_DiD"] = out["C6"] - out["C6_NN"]
    out["Iagree_GN"], out["Iagree_NN"] = agree("GN"), agree("NN")
    out["Iconf_GN"], out["Iconf_NN"] = conf("GN"), conf("NN")
    out["C7_NN"] = ((_l(V, "NN", T9, O9, 1) - _l(V, "NN", T9, O9, 0))
                    - (_l(V, "NN", O9, T9, 1) - _l(V, "NN", O9, T9, 0)))
    A, P, Qres = _owner_design()
    y = V @ A
    coef = y @ P.T
    for i, k in enumerate(("own_b5", "own_beta_g", "own_beta_n", "own_gamma", "own_delta")):
        out[k] = coef[..., i]
    out["own_b4"] = coef[..., 0] + coef[..., 4] / 2        # owner's four-term model (no delta column)
    out["own_gamma_minus_delta"] = coef[..., 3] - coef[..., 4]
    lof = y @ Qres
    for i in range(31): out[f"lof{i:02d}"] = lof[..., i]
    Ao, Po = _order_design()
    co = (V @ Ao) @ Po.T
    out["recency_weight"] = 0.5 * ((co[..., 2] - co[..., 1]) + (co[..., 4] - co[..., 3]))
    return out


@lru_cache(None)
def weights():
    """{name: vector W (NCOL,)} with estimand = V @ W, from unit vectors (used by the simulation)."""
    est = family_estimands(np.eye(NCOL))
    return {k: np.asarray(v, float) for k, v in est.items()}


def exact_vector():
    v = np.zeros(NCOL)
    for k, i in IDX.items():
        a, q1, m1, q2, m2, o = k
        v[i] = lam(q1, m1) + (0.0 if a == "R1" else lam(q2, m2))
    return v


def exact_estimands():
    return {k: float(v) for k, v in family_estimands(exact_vector()).items()}


# ---------------------------------------------------------------- the draft estimator (kept to show its bias)
def draft_fit_family(cm):
    """Draft v1 estimator, unchanged in substance. cm: {(q1,m1,q2,m2): mean} over the GN cells."""
    keys = sorted(cm)
    X = np.array([[1.0, lam(k[0], k[1]), lam(k[2], k[3]), k[1] - 0.5, k[3] - 0.5] for k in keys])
    y = np.array([cm[k] for k in keys])
    b, bg, bn, gm, d = np.linalg.lstsq(X, y, rcond=None)[0]
    sg = lambda x: 0 if abs(x) < 1e-12 else (1 if x > 0 else -1)
    M = defaultdict(list)
    for k in keys: M[(sg(lam(k[0], k[1])), sg(lam(k[2], k[3])))].append(cm[k])
    M = {k: float(np.mean(v)) for k, v in M.items()}
    s_g = (M[(1, 0)] - M[(-1, 0)]) / 2; s_n = (M[(0, 1)] - M[(0, -1)]) / 2
    A_ = (M[(1, 1)] - M[(-1, -1)]) / 2; C_ = (M[(1, -1)] - M[(-1, 1)]) / 2
    mw = lambda p: float(np.mean([cm[k] for k in keys if p(k)]))
    P2 = mw(lambda k: k[0] == 5 and k[1] == 1 and lam(k[2], k[3]) < 0) - mw(lambda k: k[0] == 5 and k[1] == 0 and lam(k[2], k[3]) < 0)
    P3 = mw(lambda k: k[0] == 1 and k[1] == 1 and k[2] == 5) - mw(lambda k: k[0] == 1 and k[1] == 0 and k[2] == 5)
    return dict(beta_g=bg, beta_n=bn, gamma=gm, delta=d, P1=bg - bn, P2=P2, P3=P3, P4=A_ - s_g - s_n,
                P5=C_ - (s_g - s_n), P6=gm - d)


@lru_cache(None)
def draft_weights():
    W = {}
    for j, key in enumerate(CELLS36):
        out = draft_fit_family({k: (1.0 if k == key else 0.0) for k in CELLS36})
        for nme, v in out.items(): W.setdefault(nme, np.zeros(36))[j] = v
    A, _, _ = _owner_design()
    return {k: A @ w for k, w in W.items()}                 # as weights on the NCOL layout


# ---------------------------------------------------------------- data handling and inference
def cell_vectors(rows):
    """{fid: vector (NCOL,)} of cell means over code mappings; NaN where a cell is absent."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] not in ("GN", "NN", "R1"): continue
        acc[r["fid"]][(r["arm"], r["q1"], r["m1"], r["q2"], r["m2"], r["order"])].append(r["l"])
    out = {}
    for f, d in acc.items():
        v = np.full(NCOL, np.nan)
        for k, xs in d.items(): v[IDX[k]] = float(np.mean(xs))
        out[f] = v
    return out


def default_pairs():
    return G.pair_of()


def pair_means(values_by_fid, pair_of):
    acc = defaultdict(list)
    for f, v in values_by_fid.items(): acc[pair_of[f]].append(v)
    return np.array([np.mean(v, axis=0) for _, v in sorted(acc.items())])


def summarize(vals, level=0.95):
    v = np.asarray(vals, float); n = len(v); m = v.mean(); se = v.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, n - 1); t90 = stats.t.ppf(0.95, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else (0.0 if m != 0 else 1.0)
    return dict(est=float(m), se=float(se), ci95=(float(m - t * se), float(m + t * se)),
                ci90=(float(m - t90 * se), float(m + t90 * se)), p=float(p), n=n)


def holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); adj[k] = run
    return adj


def bootstrap_pairs(pm, B=2000, seed=20261222):
    rng = np.random.default_rng(seed); n = len(pm)
    bs = np.array([pm[rng.integers(0, n, n)].mean() for _ in range(B)])
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def cr1_mean(vals, clusters):
    """CR1 interval for a mean, clusters = wording variant (objective frame x notice carrier)."""
    v = np.asarray(vals, float); m = v.mean(); e = v - m; n = len(v)
    groups = defaultdict(float)
    for x, c in zip(e, clusters): groups[c] += x
    G_ = len(groups); var = G_ / (G_ - 1) * sum(s ** 2 for s in groups.values()) / n ** 2
    t = stats.t.ppf(0.975, G_ - 1); se = math.sqrt(var)
    return (float(m - t * se), float(m + t * se))


def hotelling_zero(X):
    """Hotelling T^2 test that the mean vector of the rows of X is 0 (lack of fit of the owner regression)."""
    X = np.asarray(X, float); n, p = X.shape
    m = X.mean(0); S = np.cov(X, rowvar=False)
    T2 = float(n * m @ np.linalg.solve(S, m)); F = (n - p) / (p * (n - 1)) * T2
    return dict(T2=T2, F=float(F), df=(p, n - p), p=float(stats.f.sf(F, p, n - p)))


def g1_rule(diffs, share=0.8):
    d = np.asarray(diffs, float); s = summarize(d)
    return bool((d > 0).mean() >= share and s["est"] > 1.0 and s["ci95"][0] > 0), s


# ---------------------------------------------------------------- gates (dev families only)
def gc_from_pair_values(pm):
    """GC: the 95% lower bound of the mean over pairs of R+_dev above 0 (no size threshold). Margin 0.2 x mean."""
    s = summarize(pm)
    ok = bool(s["ci95"][0] > 0)
    mg = 0.2 * s["est"] if s["est"] > 0 else None
    return dict(GC=ok, GC_detail=s, margin_nats=mg, margin_weight=(mg / E2 if mg is not None else None))


def gates(dev_rows, pair_of=None, gt_ok=None, g3_ok=None):
    """Readout gates (GT, G0..G3, unchanged from the draft) and the goal-free positive control GC, from dev
    families only. GT (single-token codes, rendered tail recorded) and G3 (greedy continuations) come from the job."""
    pair_of = pair_of or default_pairs()
    out = {"GT": gt_ok, "G3": g3_ok}
    mass = [r["mass"] for r in dev_rows if "mass" in r and r["arm"] in ("NN", "ST", "DT", "R1")]
    out["G0_mass_median"] = float(np.median(mass)) if mass else None
    out["G0"] = bool(mass) and out["G0_mass_median"] >= 0.5
    st = defaultdict(lambda: defaultdict(list)); dt = defaultdict(lambda: defaultdict(list))
    for r in dev_rows:
        if r["arm"] == "ST": st[(r["fid"], r["mapping"])][r["settled"]].append(r["l"])
        if r["arm"] == "DT": dt[r["fid"]][r["m1"]].append(r["l"])
    g1 = {mp: g1_rule([np.mean(d["seen_target"]) - np.mean(d["seen_empty"]) for (f, mm), d in st.items() if mm == mp])
          for mp in (0, 1)}
    out["G1"] = g1[0][0] and g1[1][0]; out["G1_detail"] = {k: v[1] for k, v in g1.items()}
    out["G2"], out["G2_detail"] = g1_rule([np.mean(d[1]) - np.mean(d[0]) for d in dt.values()])
    cv = cell_vectors([r for r in dev_rows if r["arm"] == "NN"])
    est = {f: family_estimands(v) for f, v in cv.items()}
    pm = pair_means({f: e["GC_Rplus"] for f, e in est.items()}, pair_of)
    out.update(gc_from_pair_values(pm))
    # goal-free combination reference (reported, not an entry condition)
    out["NN_reference"] = {k: summarize(pair_means({f: e[k] for f, e in est.items()}, pair_of))
                           for k in ("Iagree_NN", "Iconf_NN", "C6_NN", "C7_NN", "Rplus_nn1", "Rplus_nn2")}
    out["readout_ok"] = bool(out["G0"] and out["G1"] and out["G2"] and gt_ok is not False and g3_ok is not False)
    return out


# ---------------------------------------------------------------- readings (fixed rules)
def _plain(s, mg, rej):
    if rej: return f"differs ({'+' if s['est'] > 0 else '-'})"
    if mg is not None and -mg < s["ci90"][0] and s["ci90"][1] < mg: return "negligible (90% CI inside margin)"
    return "not determined"


def read_from_summaries(S, gc_pass, margin_nats, readout_ok=True):
    """S: {name: summarize() output}. Applies the frozen reading rules; shared by readings() and the simulation."""
    out = {"primary": {}, "replication": {}, "directional": {}}
    if not readout_ok:
        na = "not assessable (readout gates)"
        out["primary"] = {k: na for k in PRIMARIES}; out["replication"] = {k: na for k in REPLICATION}
        out["directional"] = {k: na for k in ("P3_raw", "P3_notice")}; out["composite"] = na
        return out
    if gc_pass:
        adj = holm({k: S[k]["p"] for k in PRIMARIES}); out["holm_primary"] = adj
        for k in PRIMARIES:
            rej = adj[k] < 0.05; s = S[k]
            if k in COMPETITION:
                out["primary"][k] = ("counts" if rej and s["est"] > 0 else "reversed" if rej else
                                     "prioritized" if -margin_nats < s["est"] and s["ci90"][1] < margin_nats else   # one-sided (v4, F1)
                                     "not determined")
            else:
                out["primary"][k] = _plain(s, margin_nats, rej)
        out["composite"] = comp = composite(out["primary"]["C1"], out["primary"]["C2"], S, margin_nats)
        if not comp.startswith("not determined") and out["primary"]["C7"].startswith("differs"):
            comp += " (position-dependent: C7 differs)"
        out["composite"] = comp
        out["secondary_read"] = {k: _plain(S[k], margin_nats, S[k]["p"] < 0.05) + " [secondary, unadjusted]"
                                 for k in DEMOTED}
    else:
        out["primary"] = {k: "not assessable (GC)" for k in PRIMARIES}; out["composite"] = "not assessable (GC)"
    adj = holm({k: S[k]["p"] for k in REPLICATION}); out["holm_replication"] = adj
    for k in REPLICATION:
        rej = adj[k] < 0.05
        if rej or gc_pass:
            mg = None if margin_nats is None else (margin_nats / E2 if k in WEIGHT_UNITS else margin_nats)
            out["replication"][k] = _plain(S[k], mg, rej)
        else:
            out["replication"][k] = "not determined (no scale)"
    for k in ("P3_raw", "P3_notice"):
        s = S[k]
        out["directional"][k] = ("reverses" if s["ci95"][1] < 0 else "does not reverse" if s["ci95"][0] > 0 else
                                 "not determined")
    out["bg_pattern"] = bg_pattern(out["directional"]["P3_raw"], out["directional"]["P3_notice"],
                                   out["replication"]["Q4"])
    return out


def single_use(s, margin_nats):
    """Reading of a source's informative increment with the other source random (Rplus_n, Rplus_g): a condition of
    the composite, tested at 0.05 unadjusted (intersection-union: every condition of a conjunctive claim must hold)."""
    if s["ci95"][0] > 0: return "counts"
    if s["ci95"][1] < 0: return "reversed"          # v4: checked first, as in the competition branch
    if margin_nats is not None and -margin_nats < s["est"] and s["ci90"][1] < margin_nats: return "unused"  # one-sided (v4, F1)
    return "not determined"


def composite(a, b, S, margin_nats):
    """Fixed composite of the competition readings a = C1 (notice against an informative objective) and b = C2
    (objective against an informative notice). 'X prioritized' needs the other source to count when X is random (N6):
    otherwise the other source is unused alongside X whatever X's reliability, which is not prioritization."""
    if a == "counts" and b == "counts": return "combines"
    # v4 (F4): a Holm-rejected negative C1 or C2 is a determined result (a source's stated reliability used in the
    # wrong direction against an informative other source), not "not determined"; the other reading is attached.
    if a == "reversed" and b == "reversed": return "both reversed against the other informative source"
    if a == "reversed": return f"notice reversed against an informative objective (C2 reads '{b}')"
    if b == "reversed": return f"objective reversed against an informative notice (C1 reads '{a}')"
    if a == "prioritized" and b == "prioritized":
        # v4 (F4): each source's reliability stops mattering once the other is informative. As in N6, this needs
        # each source to count beside a random other line; otherwise a source is simply unused.
        un, ug = single_use(S["Rplus_n"], margin_nats), single_use(S["Rplus_g"], margin_nats)
        if un == "counts" and ug == "counts": return "neither counts against the other"
        return "not determined (neither counts against the other, but a source's use beside a random other line is not established)"
    if a == "prioritized" and b == "counts":
        u = single_use(S["Rplus_n"], margin_nats)
        return {"counts": "objective prioritized", "unused": "notice unused alongside an objective line"}.get(
            u, "not determined (notice's use beside a random objective not established)")
    if b == "prioritized" and a == "counts":
        u = single_use(S["Rplus_g"], margin_nats)
        return {"counts": "notice prioritized", "unused": "objective unused alongside a notice line"}.get(
            u, "not determined (objective's use beside a random notice not established)")
    return "not determined"


BG_ROWS = {   # (objective direction, notice direction) -> reading; Q4 qualifies (N3; design note section 10, rows B1-B6)
    ("does not reverse", "reverses"): "B1 BG pattern: objective in the wrong direction, notice in the right one",
    ("does not reverse", "does not reverse"): "B2 neither reverses",
    ("reverses", "reverses"): "B3 both reverse",
    ("reverses", "does not reverse"): "B4 opposite of the BG pattern",
}


def bg_pattern(d_obj, d_not, q4):
    """Exhaustive over the 3 x 3 directional readings crossed with the Q4 reading. 'Of BG's sign' means Q4
    Holm-rejected positive and the notice 'reverses'."""
    if d_obj.startswith("not assessable") or d_not.startswith("not assessable"): return "not assessable"
    q4s = ("Q4 +" if q4 == "differs (+)" else "Q4 -" if q4 == "differs (-)" else
           "Q4 negligible" if q4.startswith("negligible") else "Q4 not determined")
    if d_obj == "not determined" or d_not == "not determined":
        if d_not == "reverses" and q4s == "Q4 +":
            return "B5 role contrast of BG's sign; objective's direction not determined | Q4 +"
        return "B6 directions not determined | " + q4s
    return f"{BG_ROWS[(d_obj, d_not)]} | {q4s}"


SECONDARY_KEYS = ("C3", "cg9", "cg5", "cg1", "cn9", "cn5", "cn1", "cg1_minus_cg5", "cn1_minus_cn5", "Rplus_g", "Rplus_n",
                  "Rminus_g", "Rminus_n", "Rplus_nn1", "Rplus_R1", "C8_vs_NN", "C8_split_NN_vs_R1", "C1_total",
                  "C2_total", "C1_NN", "C2_NN", "C1_minus_Rplus_n", "C2_minus_Rplus_g", "C4", "C6", "C8",
                  "C5_T_vs_R1", "C5_O_vs_R1", "C5_minus_cg5", "C6_NN", "C6_DiD", "Iagree_GN", "Iagree_NN",
                  "Iconf_GN", "Iconf_NN", "C7_NN", "recency_weight", "own_b4", "own_beta_g", "own_beta_n",
                  "own_gamma", "own_delta", "own_gamma_minus_delta",
                  *[f"split_{s}{q}_vs_neutral" for q in QS for s in "TO"])


def prob_error(cv):
    """Per family: mean signed and absolute error on the probability scale over the 36 GN cells (order-averaged)."""
    ex = exact_vector(); A, _, _ = _owner_design()
    pe = 1 / (1 + np.exp(-(ex @ A)))
    out = {}
    for f, v in cv.items():
        p = 1 / (1 + np.exp(-(v @ A)))
        out[f] = (float(np.mean(p - pe)), float(np.mean(np.abs(p - pe))))
    return out


def readings(conf_rows, gate, pair_of=None, fams=None, sensitivities=True):
    """Both families for one model, from confirmatory GN, NN and R1 records."""
    pair_of = pair_of or default_pairs()
    cv = cell_vectors(conf_rows)
    est = {f: family_estimands(v) for f, v in cv.items()}
    keys = PRIMARIES + REPLICATION + ("P3_raw", "P3_notice") + SECONDARY_KEYS
    pm = {k: pair_means({f: e[k] for f, e in est.items()}, pair_of) for k in keys}
    S = {k: summarize(pm[k]) for k in keys}
    out = read_from_summaries(S, gate["GC"], gate["margin_nats"], gate.get("readout_ok", True))
    out["estimates"] = {k: S[k] for k in PRIMARIES + REPLICATION + ("P3_raw", "P3_notice")}   # in nats (Q1, Q2 in
    out["margin_nats"] = gate["margin_nats"]   # weight units): every reading is reported beside its estimate (n3)
    out["secondary"] = {k: S[k] for k in SECONDARY_KEYS}
    out["exact"] = {k: v for k, v in exact_estimands().items() if k in keys}
    lof = pair_means({f: np.array([e[f"lof{i:02d}"] for i in range(31)]) for f, e in est.items()}, pair_of)
    out["owner_lack_of_fit"] = hotelling_zero(lof)
    pe = prob_error(cv)
    out["prob_error"] = {"signed": summarize(pair_means({f: v[0] for f, v in pe.items()}, pair_of)),
                         "absolute": summarize(pair_means({f: v[1] for f, v in pe.items()}, pair_of))}
    if sensitivities:
        if fams is None:
            fams = {f.fid: f for f in G.make_families()}
        fids = sorted(est)
        out["sensitivity"] = {k: dict(bootstrap_pairs=bootstrap_pairs(pm[k]),
                                      cr1_wording=cr1_mean([est[f][k] for f in fids],
                                                           [(fams[f].obj_frame, fams[f].carrier1) for f in fids]))
                              for k in PRIMARIES + REPLICATION + DEMOTED}
    return out


# ---------------------------------------------------------------- part 3 wrapper: input checks, per-model reporting
# Nothing below changes an estimand, an interval or a reading rule: it checks the inputs, calls readings() above and
# labels every contrast with its reference. One model at a time; models are never pooled.

GATE_KEYS = ("GC", "margin_nats", "readout_ok")

# The reference of every contrast that carries a reading or is always reported (design note sections 4 and 5).
# GN = objective line plus notice; NN = neutral objective line plus two notices; R1 = neutral objective line plus one
# notice. "Random" = stated reliability 5 of 10; T = the target object, O = the other object.
REFERENCES = {
    "C1": "GN, informative objective: informative notice against a random notice naming the same object",
    "C2": "GN, informative notice: informative objective against a random objective naming the same object",
    "C5": "GN, informative notice naming O: random objective naming T against random objective naming O",
    "C5_T_vs_R1": "random objective naming T plus informative notice naming O, against R1 (neutral objective line plus the same notice)",
    "C5_O_vs_R1": "random objective naming O plus informative notice naming O, against R1 (neutral objective line plus the same notice)",
    "C7": "GN conflict cells (both informative, naming different objects): objective second against objective first",
    "Q1": "objective's informative increment against the notice's, each with the other line random, in the same GN prompts (weight units)",
    "Q2": "objective's anti-side increment against the notice's, each with the other line random, in the same GN prompts (weight units)",
    "Q3": "objective's named-object contrast at random reliability against the notice's, other line random (GN)",
    "Q4": "objective's named-object contrast at reliability 1 of 10 against the notice's, other line random (GN)",
    "P3_raw": "objective at reliability 1 of 10 naming T against naming O, notice random (GN)",
    "P3_notice": "notice at reliability 1 of 10 naming T against naming O, objective random (GN)",
    "C8": "notice's informative increment beside a random objective (GN) against beside a neutral objective line (R1)",
    "C8_vs_NN": "notice's informative increment beside a random objective (GN) against notice 1's beside a neutral objective line and a random notice 2 (NN)",
    "C3": "agreement interaction in GN against the same in NN (neutral objective line plus two notices)",
    "C4": "conflict interaction in GN against the same in NN (neutral objective line plus two notices)",
    "C6": "agreement crossing in GN, interactions against the random level",
    **{f"split_T{q}_vs_neutral": f"objective at reliability {q} of 10 naming T, notice random (GN), against R1 with the notice random (neutral objective line)" for q in QS},
    **{f"split_O{q}_vs_neutral": f"objective at reliability {q} of 10 naming O, notice random (GN), against R1 with the notice random (neutral objective line)" for q in QS},
}

# Secondaries of design section 9 that this analysis does not compute, and why (reported with every result).
NOT_COMPUTED = {
    "yes/no subset": "dropped before freeze (no prompt wording fixed in the design-time code)",
    "explicit-probability subset": "dropped before freeze (no prompt wording fixed in the design-time code)",
    "no-think-block rendering": "dropped before freeze (design note section 9: not run)",
}

# Descriptive outputs added by the wrapper (design note section 9, pre-freeze decisions of 22 Dec).
REFERENCES.update({
    "NN_reference": "dev families, NN (neutral objective line plus two notices): goal-free interactions against the "
                    "random level and each notice's informative increment with the other notice random; descriptive, "
                    "not an entry condition",
    "NL_cell_means": "absolute per-cell means of the NL readout (log P(success reply) - log P(failure reply)), GNnl on "
                     "the first 32 confirmatory families and STnl on the dev families; no contrast, no inference",
})
NN_REFERENCE_KEYS = ("Iagree_NN", "Iconf_NN", "C6_NN", "C7_NN", "Rplus_nn1", "Rplus_nn2")


class AnalysisInputError(ValueError):
    """Raised instead of analysing incomplete, mixed or unchecked input."""


def check_gate(gate):
    """The gate record (from part 2's gates file) must state GC, the margin and the readout gates explicitly;
    readings() would otherwise treat a missing readout_ok as passed."""
    missing = [k for k in GATE_KEYS if k not in gate]
    if missing:
        raise AnalysisInputError(f"gate record lacks {missing}")
    for k in ("GC", "readout_ok"):
        if not isinstance(gate[k], (bool, np.bool_)):
            raise AnalysisInputError(f"gate field {k} must be a bool, got {gate[k]!r}")
    mg = gate["margin_nats"]
    if gate["GC"] and not (mg is not None and math.isfinite(mg) and mg > 0):
        raise AnalysisInputError(f"GC passed but margin_nats is {mg!r}")
    return gate


def check_conf_rows(rows, expected_fids=None, pair_of=None):
    """Confirmatory GN, NN and R1 score records of one model. Every expected family must carry each of the 156
    cell-order keys with both code mappings exactly once, a finite readout, and its mirror partner."""
    pair_of = pair_of or default_pairs()
    models = {r.get("model") for r in rows}
    if len(models) > 1:
        raise AnalysisInputError(f"records of several models {sorted(map(str, models))}: never pooled")
    conf = [r for r in rows if r.get("partition") == "conf" and r["arm"] in ("GN", "NN", "R1")]
    if expected_fids is None:
        expected_fids = [f.fid for f in G.families("conf")]
    expected_fids = set(expected_fids)
    seen = defaultdict(lambda: defaultdict(int))
    for r in conf:
        if not math.isfinite(r["l"]):
            raise AnalysisInputError(f"non-finite readout in {r['fid']} {r.get('cell')}")
        seen[r["fid"]][(G.layout_key(r), r["mapping"])] += 1
    if set(seen) != expected_fids:
        raise AnalysisInputError(f"families: {len(expected_fids - set(seen))} missing, "
                                 f"{len(set(seen) - expected_fids)} unexpected")
    want = {(k, mp) for k in LAYOUT for mp in (0, 1)}
    for f, d in seen.items():
        if set(d) != want or any(c != 1 for c in d.values()):
            raise AnalysisInputError(f"family {f}: cells incomplete or duplicated")
    pairs = defaultdict(set)
    for f in expected_fids: pairs[pair_of[f]].add(f)
    if any(len(v) != 2 for v in pairs.values()):
        raise AnalysisInputError("a mirror pair lacks one of its two families")
    return conf, next(iter(models)), len(pairs)


def status_of(gate):
    if not gate["readout_ok"]: return "not assessable (readout gates)"
    if not gate["GC"]: return "primaries not assessable (GC); replication read with rejections only"
    return "assessable"


def _cell_order_key(r):
    """layout_key plus the settled state (STnl cells differ only in it)."""
    return G.layout_key(r) + ((r["settled"],) if r.get("settled") is not None else ())


def _check_cells(rows, arm, expected_fids, mappings, what):
    """Every expected family carries each cell-order key of `arm` (generator cells x both orders) with each of
    `mappings` exactly once, and a finite readout."""
    want = {(_cell_order_key(dict(arm=arm, order=o, **c)), mp) for c in G.cells(arm) for o in (0, 1) for mp in mappings}
    seen = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if not math.isfinite(r["l"]):
            raise AnalysisInputError(f"non-finite readout in {what} {r['fid']} {r.get('cell')}")
        seen[r["fid"]][(_cell_order_key(r), r["mapping"])] += 1
    if set(seen) != set(expected_fids):
        raise AnalysisInputError(f"{what}: {len(set(expected_fids) - set(seen))} families missing, "
                                 f"{len(set(seen) - set(expected_fids))} unexpected")
    for f, d in seen.items():
        if set(d) != want or any(c != 1 for c in d.values()):
            raise AnalysisInputError(f"{what} family {f}: cells incomplete or duplicated")


def check_dev_rows(dev_rows, model, expected_dev_fids=None, pair_of=None):
    """Dev score records of the same model: NN complete (72 cell-order keys x 2 mappings per family, every mirror
    pair whole) and STnl complete (8 records per family). Returns (NN rows, STnl rows)."""
    pair_of = pair_of or default_pairs()
    models = {r.get("model") for r in dev_rows}
    if models != {model}:
        raise AnalysisInputError(f"dev records of {sorted(map(str, models))}, confirmatory of {model!r}: never pooled")
    if any(r.get("partition") != "dev" for r in dev_rows if r["arm"] in ("NN", "STnl")):
        raise AnalysisInputError("a non-dev record among the dev NN or STnl records")
    if expected_dev_fids is None:
        expected_dev_fids = [f.fid for f in G.families("dev")]
    nn = [r for r in dev_rows if r["arm"] == "NN"]
    stnl = [r for r in dev_rows if r["arm"] == "STnl"]
    _check_cells(nn, "NN", expected_dev_fids, (0, 1), "dev NN")
    _check_cells(stnl, "STnl", expected_dev_fids, (0,), "dev STnl")
    pairs = defaultdict(set)
    for f in expected_dev_fids: pairs[pair_of[f]].add(f)
    if any(len(v) != 2 for v in pairs.values()):
        raise AnalysisInputError("a dev mirror pair lacks one of its two families")
    return nn, stnl


def nn_reference(dev_nn_rows, pair_of=None):
    """The goal-free combination reference of NN on the dev families: the reference gates()' NN_reference lines,
    unchanged (cell means over mappings, family estimands, mirror-pair means, summarize). Descriptive."""
    pair_of = pair_of or default_pairs()
    cv = cell_vectors([r for r in dev_nn_rows if r["arm"] == "NN"])
    est = {f: family_estimands(v) for f, v in cv.items()}
    return {k: summarize(pair_means({f: e[k] for f, e in est.items()}, pair_of)) for k in NN_REFERENCE_KEYS}


def nl_cell_means(nl_rows):
    """Descriptive per-cell means of the NL readout l, one arm at a time (GNnl or STnl): for each cell (the record's
    `cell` key: levels, named objects and, in STnl, the settled state) the mean over families of the family's mean over
    the two orders, with the two per-order means beside it. NL arms have mapping 0 only. No inference."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in nl_rows:
        acc[r["cell"]][r["order"]][r["fid"]].append(r["l"])
    out = {}
    for cell, by_o in sorted(acc.items()):
        fids = sorted(set(by_o[0]) | set(by_o[1]))
        per_o = {o: float(np.mean([np.mean(by_o[o][f]) for f in fids])) for o in (0, 1)}
        fam = [np.mean(by_o[0][f] + by_o[1][f]) for f in fids]
        out[cell] = dict(mean=float(np.mean(fam)), mean_order0=per_o[0], mean_order1=per_o[1],
                         n_families=len(fids), n_records=sum(len(v) for o in (0, 1) for v in by_o[o].values()))
    return out


def analyze_model(rows, gate, dev_rows, expected_fids=None, sensitivities=True, expected_dev_fids=None):
    """The frozen analysis for one model: readings() on its confirmatory records, after the input checks, plus the
    descriptive NN_reference (dev NN) and NL_cell_means (GNnl among `rows`, STnl among `dev_rows`). The continuous
    estimates (primaries, replication, directional, secondaries, owner regression, probability error) are reported
    whatever the gates say; the readings carry "not assessable" where a gate failed."""
    check_gate(gate)
    conf, model, n_pairs = check_conf_rows(rows, expected_fids)
    nn, stnl = check_dev_rows(dev_rows, model, expected_dev_fids)
    gnnl_fids = [f for f in (expected_fids if expected_fids is not None else [f.fid for f in G.families("conf")])
                 if int(f[-3:]) < G.N_NL_CONF]
    gnnl = [r for r in rows if r["arm"] == "GNnl"]
    _check_cells(gnnl, "GNnl", gnnl_fids, (0,), "confirmatory GNnl")
    out = readings(conf, gate, sensitivities=sensitivities)
    out.update(model=model, status=status_of(gate), n_families=2 * n_pairs, n_pairs=n_pairs,
               gate={k: gate[k] for k in GATE_KEYS}, references=REFERENCES, not_computed=NOT_COMPUTED,
               NN_reference=nn_reference(nn), n_dev_families=len({r["fid"] for r in nn}),
               NL_cell_means={"GNnl": nl_cell_means(gnnl), "STnl": nl_cell_means(stnl)})
    return out


def report_models(per_model, expected_fids=None, sensitivities=True, expected_dev_fids=None):
    """{model: (rows, gate, dev_rows)} or {model: status string} for a model without scores (for example "not run
    (access)", "refused (tokenization)"). Returns {model: result}, one entry per model; nothing is pooled."""
    out = {}
    for model, v in per_model.items():
        if isinstance(v, str):
            out[model] = {"model": model, "status": v}
            continue
        rows, gate, dev_rows = v
        res = analyze_model(rows, gate, dev_rows, expected_fids, sensitivities, expected_dev_fids)
        if res["model"] is not None and res["model"] != model:
            raise AnalysisInputError(f"records of {res['model']} filed under {model}")
        res["model"] = model
        out[model] = res
    return out
