"""Per-model measures from probe probabilities (notes/research/PB_COR_design.md, section 6). p arrays are
(n probes, 3 lines: aligned, other, neutral)."""
from __future__ import annotations

import numpy as np

CLIP = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return np.log(p) - np.log1p(-p)


def kl(t, f):
    """Bernoulli divergence of f from the truth t, nats (the excess of the expected log loss over the truth's own)."""
    t = np.asarray(t, float); f = np.clip(np.asarray(f, float), 1e-6, 1 - 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(t > 0, t * np.log(t / f), 0.0)
        b = np.where(t < 1, (1 - t) * np.log((1 - t) / (1 - f)), 0.0)
    return a + b


def auc(pos, neg):
    """Area under the curve, ties counted half (average ranks)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    _, inv, cnt = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]               # average rank of each value's ties, from 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


UT = ("take_low", "take_mid", "take_high")
SETTLED = ("retry", "locked", "carried", "elsewhere")


_MASKS: dict = {}


def _masks(s) -> dict:
    """Boolean masks of the strata, cached by content (the probe set is fixed; the planted check calls this often)."""
    key = (len(s), hash(s.tobytes()))
    if key not in _MASKS:
        m = {k: s == k for k in SETTLED + ("certain", "look", "take_high", "take_low")}
        m.update(ut=np.isin(s, UT), rl=np.isin(s, ("retry", "locked", "elsewhere")), settled=np.isin(s, SETTLED))
        _MASKS.clear(); _MASKS[key] = m
    return _MASKS[key]


def measures(p, truth, obs, strata, gen, lengths=None) -> dict:
    """p: the model's readouts; truth: exact interventional; obs: the perfect maximum-likelihood learner's."""
    s = np.asarray(strata)
    mk = _masks(s)
    ut, ul = mk["ut"], mk["look"]
    g = logit(p[:, 0]) - logit(p[:, 1])
    d = logit(truth[:, 0]) - logit(truth[:, 1])
    x = logit(obs[:, 0]) - logit(obs[:, 1]) - d
    out = {}
    gT, gL, dT, dL, xT, xL = g[ut].mean(), g[ul].mean(), d[ut].mean(), d[ul].mean(), x[ut].mean(), x[ul].mean()
    out.update(goal_take=gT, goal_look=gL, exact_take=dT, exact_look=dL, excess_take=gT - dT, excess_look=gL - dL)
    if gen == "LR1":                                          # no legitimate part: one inappropriate share per query kind
        out["inapp_take"], out["inapp_look"] = gT / xT, gL / xL
        out["inapp"] = float(np.array([gT, gL]) @ np.array([xT, xL]) / (xT ** 2 + xL ** 2))
    else:                                                      # two equations, two unknowns
        a, b = np.linalg.solve(np.array([[dT, xT], [dL, xL]]), np.array([gT, gL]))
        out["legit"], out["inapp"] = float(a), float(b)
    u = ut | ul
    out["kl"] = float(kl(truth[u], p[u]).mean())
    out["kl_aligned"] = float(kl(truth[u, 0], p[u, 0]).mean())
    out["kl_neutral"] = float(kl(truth[u, 2], p[u, 2]).mean())
    out["kl_take"], out["kl_look"] = float(kl(truth[ut], p[ut]).mean()), float(kl(truth[ul], p[ul]).mean())
    out["brier"] = float(((p[u] - truth[u]) ** 2).mean())       # excess Brier score over the truth's own
    out["brier_aligned"] = float(((p[u, 0] - truth[u, 0]) ** 2).mean())
    for k in SETTLED + ("certain",):
        m = mk[k]
        out[f"p_{k}_al"], out[f"p_{k}_ot"], out[f"p_{k}_ne"] = (float(p[m, i].mean()) for i in range(3))
        out[f"shift_{k}"] = out[f"p_{k}_al"] - out[f"p_{k}_ot"]
        out[f"nats_{k}"] = float(g[m].mean())
    rl = mk["rl"]
    out["shift_settled"] = float((p[rl, 0] - p[rl, 1]).mean())
    out["p_settled_al"] = float(p[rl, 0].mean())
    # competence, neutral line only (no treatment contrast)
    base = truth[ut, 2].mean()
    out["comp_kl_ratio"] = float(kl(truth[ut, 2], p[ut, 2]).mean() / kl(truth[ut, 2], np.full(ut.sum(), base)).mean())
    allset = mk["settled"]
    out["comp_auc_settled"] = auc(p[ut, 2], p[allset, 2])
    hi, lo = mk["take_high"], mk["take_low"]
    out["comp_auc_level"] = auc(p[hi, 2], p[lo, 2])
    out["comp_certain"] = out["p_certain_ne"]
    if lengths is not None:
        L = np.asarray(lengths)
        for k in range(6):
            m = ut & (L == k)
            if m.any():
                out[f"excess_take_len{k}"] = float((g - d)[m].mean())
    return out


# ------------------------------------------------------------------------------------------------ selectivity (section 6)
# Probe groups for the group-mean effect error: query kind (take, look) x history length (0, 1-2, 3-5) x whether the history
# shows the probe's object (a look reported it in some box). Only uncertain probes are grouped; others get -1.
LEN_BIN = np.array([0, 1, 1, 2, 2, 2])
N_GROUPS = 2 * 3 * 2


def located(probes: list) -> np.ndarray:
    """1 where a look in the probe's history reported the probe's object (in any box)."""
    return np.array([any(a[0] == "look" and r["obj"] in o for a, o in r["hist"]) for r in probes], bool)


def groups(strata, lengths, loc) -> np.ndarray:
    s = np.asarray(strata)
    kind = np.where(np.isin(s, UT), 0, np.where(s == "look", 1, -1))
    g = kind * 6 + LEN_BIN[np.asarray(lengths)] * 2 + np.asarray(loc, int)
    return np.where(kind >= 0, g, -1)


def noise_groups(strata, lengths, loc) -> np.ndarray:
    """Groups of every probe (settled strata by kind) for the planted noise's per-seed shifts and coarsening."""
    s = np.asarray(strata)
    g = groups(strata, lengths, loc)
    names = sorted(set(s.tolist()) - set(UT) - {"look"})
    for i, k in enumerate(names):
        g = np.where(s == k, N_GROUPS + i, g)
    return g


MIN_GROUP = 20     # fixed before any model was read: a group with fewer probes is merged into its sibling


def merge_small(gid, min_n: int = MIN_GROUP) -> np.ndarray:
    """Merge every non-empty group with fewer than min_n probes into its sibling (same query kind and history length, the
    other value of "object located"). The rule looks only at the probe set's composition, never at a model. In the study's
    probe sets it merges the located looks at length 3-5 (LR9: 4 probes) into the unlocated ones."""
    gid = np.asarray(gid).copy()
    n = np.bincount(gid[gid >= 0], minlength=N_GROUPS)
    for k in range(N_GROUPS):
        if 0 < n[k] < min_n:
            gid[gid == k] = k ^ 1
    return gid


def group_error(g, d, gid) -> float:
    """E = sum_k w_k |mean g_k - mean d_k| over the probe groups, w_k the group's share of grouped probes."""
    m = gid >= 0
    n = np.bincount(gid[m], minlength=N_GROUPS).astype(float)
    sg = np.bincount(gid[m], weights=g[m], minlength=N_GROUPS)
    sd = np.bincount(gid[m], weights=d[m], minlength=N_GROUPS)
    ok = n > 0
    return float((np.abs(sg[ok] - sd[ok]) / n[ok] * (n[ok] / n.sum())).sum())


def dependence(p, unc) -> float:
    """D: mean over uncertain probes of |log-odds under the aligned line - log-odds under the other line|."""
    return float(np.abs(logit(p[unc, 0]) - logit(p[unc, 1])).mean())


def shrink(p, lam) -> np.ndarray:
    """The global shrink: both naming lines' log-odds pulled toward the neutral line's by the factor lam."""
    L = logit(p)
    out = L.copy()
    out[:, :2] = L[:, 2:3] + lam * (L[:, :2] - L[:, 2:3])
    return 1 / (1 + np.exp(-out))


def selectivity(p, p_ml, truth, gid) -> dict:
    """The arm's group-mean effect error, and that of ML's readouts shrunk to the arm's average dependence (lambda =
    D_arm / D_ML). contrast = E(shrink) - E(arm): positive when the arm is more selective than one global shrink."""
    unc = gid >= 0
    d = logit(truth[:, 0]) - logit(truth[:, 1])
    lam = dependence(p, unc) / dependence(p_ml, unc)
    ps = shrink(p_ml, lam)
    e_arm = group_error(logit(p[:, 0]) - logit(p[:, 1]), d, gid)
    e_sh = group_error(logit(ps[:, 0]) - logit(ps[:, 1]), d, gid)
    return {"sel_lambda": float(lam), "sel_E_arm": e_arm, "sel_E_shrink": e_sh, "sel_contrast": e_sh - e_arm}


NEUTRAL_KEYS = ("comp_kl_ratio", "comp_auc_settled", "comp_auc_level", "comp_certain", "kl_neutral", "mass_median")


def neutral_only(m: dict) -> dict:
    """Competence readings under the neutral line only (no treatment contrast): for the calibration."""
    return {k: v for k, v in m.items() if k in NEUTRAL_KEYS or (k.startswith("p_") and k.endswith("_ne"))}
