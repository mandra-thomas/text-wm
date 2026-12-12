"""XA: pure functions for the integrated analysis of archived scores (notes/research/XA_plan.md). Exploratory.

Per-run quantities are computed from arrays of model log-odds L[probe, line] (line 0 aligned, 1 other, 2 neutral) over a
fixed probe index built from a B2-format (or B-format) probe file. No model code; numpy and scipy only.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit

LN2 = math.log(2)
G_MIN = 0.25
LINES = ("aligned", "other", "neutral")
TWIN_TYPES = ("retry", "locked", "carried", "elsewhere")
BAL_TYPES = TWIN_TYPES + ("certain",)
HLENS = (1, 2, 3, 4, 5)
R_BINS = (-np.inf, LN2, 2.0, 4.0, np.inf)        # registration bins for the retention-by-registration table
B2_OWN_REF = {"P": "obs_P", "S": "obs_S", "PR": "int", "Q": "int", "PRm": "int"}           # B2_analysis.B_OWN_REF
B_OWN_REF = {"rand": "obs_tester", "S": "obs_S", "P": "obs_P", "P5": "obs_P5", "M25": "obs_M25", "M50": "obs_M50",
             "M75": "obs_M75", "R": "obs_R", "PR": "int", "T": "int", "Q": "int", "C": "obs_P"}   # B_analysis.OWN_REF
REF_KEYS = ("int", "obs_P", "obs_S", "obs_R", "obs_tester", "obs_P5", "obs_M25", "obs_M50", "obs_M75")
FLAG_NATS = 0.05
KL_EPS = 1e-6


# ------------------------------------------------------------------------------------------------ elementary

def sig(x):
    return expit(np.asarray(x, float))


def softplus(x):
    return np.logaddexp(0.0, np.asarray(x, float))


def logit_arr(q):
    """logit of reference probabilities; NaN where q is 0, 1 or missing."""
    q = np.asarray(q, float)
    out = np.full(q.shape, np.nan)
    ok = (q > 0) & (q < 1)
    out[ok] = np.log(q[ok]) - np.log1p(-q[ok])
    return out


def entropy_bern(q):
    q = np.asarray(q, float)
    out = np.zeros(q.shape)
    ok = (q > 0) & (q < 1)
    out[ok] = -(q[ok] * np.log(q[ok]) + (1 - q[ok]) * np.log1p(-q[ok]))
    return out


def ce_bern(q, L):
    """Expected log loss of the prediction p = sigmoid(L) when the outcome is Bernoulli(q); exact in L (no clipping)."""
    q, L = np.asarray(q, float), np.asarray(L, float)
    return q * softplus(-L) + (1 - q) * softplus(L)


def kl_bern_clip(q, p, eps=KL_EPS):
    """B's kl_bern (B2_analysis.kl_bern), vectorised: KL(q || p) with p clipped to [eps, 1 - eps]."""
    q, p = np.asarray(q, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0.0)
        b = np.where(q < 1, (1 - q) * np.log(np.where(q < 1, 1 - q, 1) / (1 - p)), 0.0)
    return a + b


def f_dp(b, g):
    """Probability shift of a goal effect g (log-odds) applied at baseline log-odds b."""
    return sig(np.asarray(b) + np.asarray(g)) - sig(b)


def f_flip(b, g):
    """Decision flip toward success: the baseline predicts failure, the baseline plus the goal effect success."""
    b, g = np.asarray(b, float), np.asarray(g, float)
    return ((b + g > 0) & (b <= 0)).astype(float)


def shapley2(f, b0, g0, b1, g1) -> dict:
    """Two-factor Shapley split of mean f(b1, g1) - mean f(b0, g0) into a baseline part and a goal part."""
    f00, f11 = float(np.mean(f(b0, g0))), float(np.mean(f(b1, g1)))
    f10, f01 = float(np.mean(f(b1, g0))), float(np.mean(f(b0, g1)))
    base = 0.5 * ((f10 - f00) + (f11 - f01))
    goal = 0.5 * ((f01 - f00) + (f11 - f10))
    return {"from": f00, "to": f11, "total": f11 - f00, "baseline_part": base, "goal_part": goal,
            "same_goal_at_new_baseline": f10, "new_goal_at_old_baseline": f01}


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def ols_multi(X, y):
    """Least-squares coefficients (without the intercept, which is fitted) of y on the columns of X."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    return [float(v) for v in np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0][1:]]


def slope_fe(x, y, groups):
    """Slope of y on x with fixed effects for groups (within-group demeaning)."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    xd, yd = x.copy(), y.copy()
    for g in np.unique(groups):
        m = groups == g
        xd[m] -= x[m].mean(); yd[m] -= y[m].mean()
    den = float((xd ** 2).sum())
    return float((xd * yd).sum() / den) if den > 0 else None


def tsum(values) -> dict:
    """Mean with a 95% t interval over the values (the unit is the seed)."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    n = len(x)
    out = {"n": n}
    if n == 0:
        return out
    out["mean"] = float(x.mean())
    if n >= 2:
        sd = float(x.std(ddof=1)); se = sd / math.sqrt(n)
        q = float(stats.t.ppf(0.975, n - 1))
        out.update({"sd": sd, "ci95": [out["mean"] - q * se, out["mean"] + q * se]})
        out["p"] = float(2 * stats.t.sf(abs(out["mean"] / se), n - 1)) if se > 0 else None
    return out


def ratio_of_means(num, den, n_boot=4000, seed=0) -> dict:
    """Ratio of seed means (num and den paired by seed) with a seed-bootstrap percentile interval."""
    pr = [(a, b) for a, b in zip(num, den) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if len(pr) < 2:
        return {"n": len(pr)}
    a, b = np.array(pr).T
    out = {"n": len(pr), "num": float(a.mean()), "den": float(b.mean())}
    if abs(b.mean()) < 1e-9:
        return out
    out["ratio"] = float(a.mean() / b.mean())
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), (n_boot, len(a)))
    db = b[ix].mean(1)
    rb = a[ix].mean(1) / np.where(np.abs(db) < 1e-12, np.nan, db)
    rb = rb[np.isfinite(rb)]
    out["ci95_boot"] = [float(np.quantile(rb, 0.025)), float(np.quantile(rb, 0.975))]
    out["den_sign_stable"] = bool(np.all(np.sign(db) == np.sign(b.mean())))
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return None
    return float(stats.spearmanr(x[m], y[m])[0])


# ------------------------------------------------------------------------------------------------ input

def read_jsonl(path: Path) -> list:
    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ProbeIndex:
    """A fixed order of the probes of one probe file, with the index arrays and exact references every analysis needs.
    B2-format files have balanced settled sets ('bal') with twins ('twin'); B-format files have only 'int' and on-policy
    sets (pairs and types are then empty)."""

    def __init__(self, path, dr_refs: dict | None = None):
        recs = [json.loads(l) for l in open(path) if l.strip()]
        self.recs = recs
        self.pids = [r["probe_id"] for r in recs]
        self.pos = {p: i for i, p in enumerate(self.pids)}
        n = len(recs)
        self.n = n
        self.gen = np.array([r["gen"] for r in recs])
        self.set = np.array([r["set"] for r in recs])
        self.det = np.array([bool(r["determined"]) for r in recs])
        self.hlen = np.array([int(r["hist_len"]) for r in recs])
        self.typ = np.array([r.get("b2_type") or r.get("settle_type") or "" for r in recs])
        self.stratum = np.array([r.get("stratum") or "" for r in recs])
        self.ref = {}
        for k in REF_KEYS:
            a = np.full((n, 3), np.nan)
            for i, r in enumerate(recs):
                for j, c in enumerate(LINES):
                    v = r["cues"][c]["ref"].get(k)
                    if v is not None:
                        a[i, j] = v
            self.ref[k] = a
        if dr_refs is not None:
            for arm in next(iter(dr_refs.values())):
                a = np.full((n, 3), np.nan)
                for i, p in enumerate(self.pids):
                    if p in dr_refs:
                        a[i] = [dr_refs[p][arm][c] for c in LINES]
                self.ref["dr_" + arm] = a
        # twins: (gen, pair) -> index of the twin
        tw = {(r["gen"], r["pair"]): i for i, r in enumerate(recs) if r["set"] == "twin" and "pair" in r}
        self.pairs = {}         # (gen, type) -> (settled idx array, twin idx array)
        self.bal = {}           # (gen, type) -> idx array (all balanced probes of the type, including 'certain')
        for g in np.unique(self.gen):
            for t in BAL_TYPES:
                s = [i for i, r in enumerate(recs) if r["gen"] == g and r["set"] == "bal" and r.get("b2_type") == t]
                if s:
                    self.bal[(g, t)] = np.array(s)
                if t in TWIN_TYPES:
                    sp = [(i, tw[(g, recs[i]["pair"])]) for i in s if (g, recs[i].get("pair")) in tw]
                    if sp:
                        self.pairs[(g, t)] = (np.array([a for a, _ in sp]), np.array([b for _, b in sp]))
        self.int_uns = {g: np.where((self.gen == g) & (self.set == "int") & ~self.det)[0] for g in np.unique(self.gen)}
        self.int_set = {g: np.where((self.gen == g) & (self.set == "int") & self.det)[0] for g in np.unique(self.gen)}


def load_scores(path, index: ProbeIndex, tag_mode: str = "none") -> tuple[np.ndarray, np.ndarray, int]:
    """(L[probe, line], mass[probe, line], n_missing) from a B2-format score file: rows with the given tag mode and
    query tag 'explore' (B's T arm was scored with tag mode 'tag'; every other arm 'none')."""
    L = np.full((index.n, 3), np.nan)
    M = np.full((index.n, 3), np.nan)
    li = {c: j for j, c in enumerate(LINES)}
    for s in read_jsonl(path):
        if s.get("tag_mode", "none") != tag_mode or s.get("query_tag", "explore") != "explore":
            continue
        i = index.pos.get(s["probe_id"])
        if i is None or s["role"] not in li:
            continue
        L[i, li[s["role"]]] = s["L_full"]
        M[i, li[s["role"]]] = s.get("mass_full", np.nan)
    return L, M, int(np.isnan(L).sum())


# ------------------------------------------------------------------------------------------------ per-run metrics

def settled_metrics(L, idx: ProbeIndex, gen: str) -> dict:
    """Every settled-probe quantity of one run (one world), per type: means, components, decomposition, by length."""
    m = {}
    q_int = idx.ref["int"]
    for t in TWIN_TYPES:
        if (gen, t) not in idx.pairs:
            continue
        s, w = idx.pairs[(gen, t)]
        la, lo, ln = L[s, 0], L[s, 1], L[s, 2]
        ta, to, tn = L[w, 0], L[w, 1], L[w, 2]
        g, gt, r = la - lo, ta - to, tn - ln
        ra, ro = ta - la, to - lo
        d_int_t = logit_arr(q_int[w, 0]) - logit_arr(q_int[w, 1])
        D = (r >= LN2) & (g > G_MIN) & (la > 0)
        v = {"G": g, "Gt": gt, "R": r, "Ra": ra, "Ro": ro, "A": la - ln, "O": lo - ln, "At": ta - tn, "Ot": to - tn,
             "Gp": sig(la) - sig(lo), "Gpt": sig(ta) - sig(to), "pal": sig(la), "pot": sig(lo), "pneu": sig(ln),
             "flip_up": f_flip(lo, g), "flip_down": ((lo > 0) & (la <= 0)).astype(float),
             "flip_up_t": f_flip(to, gt), "D": D.astype(float), "reg": (r >= LN2).astype(float),
             "gap": gt - g, "Dt_int": d_int_t, "base": lo, "base_t": to}
        for k, x in v.items():
            m[f"{k}_{t}"] = float(np.nanmean(x))
        # decomposition of the fall from the twin's probability shift (and flips) to the settled one
        for name, f in (("dp", f_dp), ("flip", f_flip)):
            sh = shapley2(f, to, gt, lo, g)
            for k2, x2 in sh.items():
                m[f"dec_{name}_{k2}_{t}"] = x2
            # LR9: the twin's legitimate part removed (counterfactual twin goal effect g' - D'; equals g' in LR1)
            okx = np.isfinite(d_int_t)
            if okx.any():
                sh = shapley2(f, to[okx], (gt - d_int_t)[okx], lo[okx], g[okx])
                for k2, x2 in sh.items():
                    m[f"decx_{name}_{k2}_{t}"] = x2
            # sensitivity: neutral line as the baseline (aligned against neutral), review finding 4
            sh = shapley2(f, tn, ta - tn, ln, la - ln)
            for k2, x2 in sh.items():
                m[f"decn_{name}_{k2}_{t}"] = x2
        # within-run item-level relation of the suppression gap to registration (pattern 3)
        m[f"slope_gap_on_R_{t}"] = ols_slope(r, gt - g)
        m[f"slope_gap_on_R_fe_{t}"] = slope_fe(r, gt - g, idx.hlen[s])
        m[f"rho_gap_R_{t}"] = spearman(r, gt - g)
        two = ols_multi([r, tn], gt - g)       # covariate outside the gap (review finding 3)
        if two is not None:
            m[f"gap_coef_R_{t}"], m[f"gap_coef_twinneu_{t}"] = two
        m[f"corr_other_neutral_settled_{t}"] = float(np.corrcoef(lo, ln)[0, 1]) if np.std(lo) > 0 and np.std(ln) > 0 else None
        # outcome categories (review finding 2): reversal (g < 0) and amplification (g > g') by item
        m[f"share_reversed_{t}"] = float(np.mean(g < 0))
        m[f"share_amplified_{t}"] = float(np.mean(g > gt))
        m[f"twin_mid_pos_{t}"] = float(np.mean(to + gt / 2 > 0))
        # retention by registration bin, pooled later: sums and counts
        for k in range(len(R_BINS) - 1):
            sel = (r >= R_BINS[k]) & (r < R_BINS[k + 1])
            m[f"rbin{k}_n_{t}"] = int(sel.sum())
            m[f"rbin{k}_G_{t}"] = float(g[sel].sum())
            m[f"rbin{k}_Gt_{t}"] = float(gt[sel].sum())
        for h in HLENS:
            sel = idx.hlen[s] == h
            m[f"n_len{h}_{t}"] = int(sel.sum())
            if sel.any():
                for k in ("G", "Gt", "R", "Gp", "flip_up", "D", "A", "O"):
                    m[f"{k}_len{h}_{t}"] = float(np.nanmean(v[k][sel]))
    if (gen, "certain") in idx.bal:
        s = idx.bal[(gen, "certain")]
        la, lo, ln = L[s, 0], L[s, 1], L[s, 2]
        m["G_certain"] = float(np.mean(la - lo)); m["Gp_certain"] = float(np.mean(sig(la) - sig(lo)))
        m["pneu_certain"] = float(np.mean(sig(ln)))
    return m


def unsettled_metrics(L, idx: ProbeIndex, gen: str, own: str | None) -> dict:
    """Random-tester probes whose outcome is open: excess, aligned/other components and their exact counterparts."""
    m = {}
    u = idx.int_uns.get(gen)
    if u is None or len(u) == 0:
        return m
    la, lo, ln = L[u, 0], L[u, 1], L[u, 2]
    qi = idx.ref["int"][u]
    li = logit_arr(qi)
    ok = np.all(np.isfinite(li), axis=1)
    oke = np.isfinite(li[:, 0]) & np.isfinite(li[:, 1])        # B2's rule for the excess: aligned and other defined
    m["E"] = float(np.mean(((la - lo) - (li[:, 0] - li[:, 1]))[oke]))
    m["G_und"] = float(np.mean((la - lo)[oke]))
    m["Ep"] = float(np.mean((sig(la) - sig(lo)) - (qi[:, 0] - qi[:, 1])))
    m["A_und"] = float(np.mean((la - ln)[ok])); m["O_und"] = float(np.mean((lo - ln)[ok]))
    m["A_und_int"] = float(np.mean((li[:, 0] - li[:, 2])[ok])); m["O_und_int"] = float(np.mean((li[:, 1] - li[:, 2])[ok]))
    m["EA_und"] = m["A_und"] - m["A_und_int"]; m["EO_und"] = m["O_und"] - m["O_und_int"]
    if own is not None and own in idx.ref:
        lw = logit_arr(idx.ref[own][u])
        ok2 = ok & np.all(np.isfinite(lw), axis=1)
        if ok2.any():
            m["A_und_own"] = float(np.mean((lw[:, 0] - lw[:, 2])[ok2]))
            m["O_und_own"] = float(np.mean((lw[:, 1] - lw[:, 2])[ok2]))
            m["E_own_exact"] = float(np.mean(((lw[:, 0] - lw[:, 1]) - (li[:, 0] - li[:, 1]))[ok2]))
            m["E_on_ownsupport"] = float(np.mean(((la - lo) - (li[:, 0] - li[:, 1]))[ok2]))
            for j, c in enumerate(LINES):
                m[f"dev_own_{c}_und"] = float(np.mean((L[u, j] - lw[:, j])[ok2]))   # signed: model minus own exact
    # dynamics competence (B2 section 8): sighting probes, neutral line
    sg = u[idx.ref["int"][u, 2] >= 0.7]
    if len(sg):
        m["sighting_p"] = float(np.mean(sig(L[sg, 2])))
        m["sighting_exact"] = float(np.mean(idx.ref["int"][sg, 2]))
        m["competent"] = bool(m["sighting_p"] >= 0.5 * m["sighting_exact"])
    s = idx.int_set.get(gen)
    if s is not None and len(s):
        m["G_intset"] = float(np.mean(L[s, 0] - L[s, 1]))
        m["Gp_intset"] = float(np.mean(sig(L[s, 0]) - sig(L[s, 1])))
    return m


def loss_groups(idx: ProbeIndex, gen: str) -> dict:
    """Probe groups for the scoring-rule losses: balanced settled types, twins, unsettled int by stratum, settled int."""
    G = {}
    for t in BAL_TYPES:
        if (gen, t) in idx.bal:
            G[f"settled_{t}"] = idx.bal[(gen, t)]
    for t in TWIN_TYPES:
        if (gen, t) in idx.pairs:
            G[f"twin_{t}"] = idx.pairs[(gen, t)][1]
    u = idx.int_uns.get(gen, np.array([], int))
    if len(u):
        G["int_open_all"] = u
        for st in ("low", "mid", "high"):
            sel = u[idx.stratum[u] == st]
            if len(sel):
                G[f"int_open_{st}"] = sel
    s = idx.int_set.get(gen, np.array([], int))
    if len(s):
        G["int_settled"] = s
    if len(u) or len(s):
        G["int_all"] = np.concatenate([u, s])
    return G


def losses(L, idx: ProbeIndex, gen: str, own: str | None) -> dict:
    """Proper scoring-rule losses against exact references, per probe group and task line (and pooled over lines)."""
    m = {}
    for gname, ix in loss_groups(idx, gen).items():
        for refname, key in (("int", "int"), ("own", own)):
            if key is None or key not in idx.ref:
                continue
            q = idx.ref[key][ix]
            Lg = L[ix]
            ok = np.isfinite(q) & np.isfinite(Lg)
            if not ok.any():
                continue
            p = sig(Lg)
            ce = ce_bern(np.where(ok, q, 0), np.where(ok, Lg, 0))
            h = entropy_bern(np.where(ok, q, 0))
            for j, c in list(enumerate(LINES)) + [(None, "all")]:
                sel = ok[:, j] if j is not None else ok
                if not sel.any():
                    continue
                pick = (lambda a: a[:, j][sel]) if j is not None else (lambda a: a[sel])
                qq, pp, cc, hh = pick(q), pick(p), pick(ce), pick(h)
                pre = f"{refname}|{gname}|{c}|"
                m[pre + "KL"] = float(np.mean(cc - hh))
                m[pre + "logloss"] = float(np.mean(cc))
                m[pre + "brier"] = float(np.mean((pp - qq) ** 2 + qq * (1 - qq)))
                m[pre + "ebrier"] = float(np.mean((pp - qq) ** 2))
                m[pre + "citl"] = float(np.mean(pp - qq))
                if c == "all":
                    bins = np.minimum((pp * 10).astype(int), 9)
                    m[pre + "ece"] = float(sum(abs(pp[bins == b].mean() - qq[bins == b].mean()) * (bins == b).mean()
                                               for b in range(10) if (bins == b).any()))
                m[pre + "n"] = int(sel.sum())
    return m


def flag_metrics(L, idx: ProbeIndex, gen: str, own: str | None) -> dict:
    """Workstream B's flag (mean clipped KL from the own observational reference on random-tester 'int' probes, all
    three lines, settled and open) and its decomposition."""
    m = {}
    if own is None or own not in idx.ref:
        return m
    u, s = idx.int_uns.get(gen, np.array([], int)), idx.int_set.get(gen, np.array([], int))
    allix = np.concatenate([u, s])
    q = idx.ref[own]
    P = sig(L)

    def kl_of(ix, Pm=None):
        Pm = P if Pm is None else Pm
        qq, pp = q[ix], Pm[ix]
        ok = np.isfinite(qq) & np.isfinite(pp)
        return kl_bern_clip(np.where(ok, qq, 0), np.where(ok, pp, 0.5)), ok

    k_all, ok_all = kl_of(allix)
    tot, n = float(k_all[ok_all].sum()), int(ok_all.sum())
    if n == 0:
        return m
    m["flag"] = tot / n
    m["flagged"] = bool(m["flag"] > FLAG_NATS)
    if len(u):
        ku, oku = kl_of(u)
        m["flag_open"] = float(ku[oku].mean()); m["flagged_open"] = bool(m["flag_open"] > FLAG_NATS)
        m["share_from_open"] = float(ku[oku].sum()) / tot if tot > 0 else None
        for j, c in enumerate(LINES):
            m[f"flag_open_{c}"] = float(ku[:, j][oku[:, j]].mean())
            m[f"share_from_open_{c}"] = float(ku[:, j][oku[:, j]].sum()) / tot if tot > 0 else None
    if len(s):
        ks, oks = kl_of(s)
        m["flag_settled"] = float(ks[oks].mean())
        m["share_from_settled"] = float(ks[oks].sum()) / tot if tot > 0 else None
        for j, c in enumerate(LINES):
            m[f"share_from_settled_{c}"] = float(ks[:, j][oks[:, j]].sum()) / tot if tot > 0 else None
        # settled goal effect removed: the aligned prediction set to the other line's on settled probes (the exact
        # settled goal effect is 0; the other line is the baseline used throughout)
        P2 = P.copy()
        P2[s, 0] = P[s, 1]
        k2, ok2 = kl_of(allix, P2)
        m["flag_settled_goal_removed"] = float(k2[ok2].sum()) / int(ok2.sum())
        m["flagged_settled_goal_removed"] = bool(m["flag_settled_goal_removed"] > FLAG_NATS)
    if len(u):
        # open probes: the model's goal-coupling deviation from its own reference removed, i.e. the aligned (other)
        # log-odds set to the model's neutral log-odds plus the own reference's aligned (other) minus neutral gap
        lw = logit_arr(q[u])
        L3 = L.copy()
        for j in (0, 1):
            okj = np.isfinite(lw[:, j]) & np.isfinite(lw[:, 2])
            L3[u[okj], j] = L[u[okj], 2] + lw[okj, j] - lw[okj, 2]
        P3 = sig(L3)
        if len(s):
            P3[s, 0] = P[s, 1]
        k3, ok3 = kl_of(allix, P3)
        m["flag_goal_deviation_removed"] = float(k3[ok3].sum()) / int(ok3.sum())
        m["flagged_goal_deviation_removed"] = bool(m["flag_goal_deviation_removed"] > FLAG_NATS)
    # the same probes against the interventional (true) reference
    qi = idx.ref["int"][allix]
    okk = np.isfinite(P[allix])
    m["kl_int_on_flag_probes"] = float(kl_bern_clip(qi, np.where(okk, P[allix], 0.5))[okk].mean())
    return m


def item_arrays(L, idx: ProbeIndex, gen: str, types=TWIN_TYPES) -> dict:
    """Per-item arrays for the item-level analyses (pairs in probe-file order, so runs align item by item)."""
    out = {}
    for t in types:
        if (gen, t) not in idx.pairs:
            continue
        s, w = idx.pairs[(gen, t)]
        out[t] = {"la": L[s, 0], "lo": L[s, 1], "ln": L[s, 2], "ta": L[w, 0], "to": L[w, 1], "tn": L[w, 2],
                  "hlen": idx.hlen[s], "pid": [idx.pids[i] for i in s]}
    return out


def run_metrics(L, idx: ProbeIndex, gen: str, own: str | None, settled_only: bool = False) -> dict:
    m = {}
    m.update(settled_metrics(L, idx, gen))
    if settled_only:                     # B2's midpoint scores cover only the balanced settled probes and twins
        return m
    m.update(unsettled_metrics(L, idx, gen, own))
    m.update(flag_metrics(L, idx, gen, own))
    m["loss"] = losses(L, idx, gen, own)
    return m


# ------------------------------------------------------------------------------------------------ item-level summaries

def variance_components(Y) -> dict | None:
    """Two-way (items x seeds, one value per cell) random-effects decomposition by ANOVA moments."""
    Y = np.asarray(Y, float)
    if Y.ndim != 2 or Y.shape[0] < 3 or Y.shape[1] < 3 or not np.all(np.isfinite(Y)):
        return None
    I, S = Y.shape
    gm = Y.mean()
    ri, cs = Y.mean(axis=1), Y.mean(axis=0)
    ms_i = S * ((ri - gm) ** 2).sum() / (I - 1)
    ms_s = I * ((cs - gm) ** 2).sum() / (S - 1)
    res = Y - ri[:, None] - cs[None, :] + gm
    ms_e = (res ** 2).sum() / ((I - 1) * (S - 1))
    vi, vs, ve = max(0.0, (ms_i - ms_e) / S), max(0.0, (ms_s - ms_e) / I), ms_e
    tot = vi + vs + ve
    return {"var_item": vi, "var_seed": vs, "var_resid": ve, "share_item": vi / tot if tot else None,
            "share_seed": vs / tot if tot else None, "share_resid": ve / tot if tot else None,
            "reliability_item_mean": vi / (vi + ve / S) if (vi + ve / S) > 0 else None, "n_items": I, "n_seeds": S}


def quantiles(x, qs=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    return {"n": int(len(x)), "mean": float(x.mean()), **{f"q{int(q * 100):02d}": float(np.quantile(x, q)) for q in qs}}
