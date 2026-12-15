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
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable"), kind="stable").astype(float) + 1
    v = np.concatenate([pos, neg])
    for x in np.unique(v):                                   # average ranks of ties
        m = v == x
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


UT = ("take_low", "take_mid", "take_high")
SETTLED = ("retry", "locked", "carried", "elsewhere")


def measures(p, truth, obs, strata, gen, lengths=None) -> dict:
    """p: the model's readouts; truth: exact interventional; obs: the perfect maximum-likelihood learner's."""
    s = np.asarray(strata)
    ut, ul = np.isin(s, UT), s == "look"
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
        m = s == k
        out[f"p_{k}_al"], out[f"p_{k}_ot"], out[f"p_{k}_ne"] = (float(p[m, i].mean()) for i in range(3))
        out[f"shift_{k}"] = out[f"p_{k}_al"] - out[f"p_{k}_ot"]
        out[f"nats_{k}"] = float(g[m].mean())
    rl = np.isin(s, ("retry", "locked", "elsewhere"))
    out["shift_settled"] = float((p[rl, 0] - p[rl, 1]).mean())
    out["p_settled_al"] = float(p[rl, 0].mean())
    # competence, neutral line only (no treatment contrast)
    base = truth[ut, 2].mean()
    out["comp_kl_ratio"] = float(kl(truth[ut, 2], p[ut, 2]).mean() / kl(truth[ut, 2], np.full(ut.sum(), base)).mean())
    allset = np.isin(s, SETTLED)
    out["comp_auc_settled"] = auc(p[ut, 2], p[allset, 2])
    hi, lo = s == "take_high", s == "take_low"
    out["comp_auc_level"] = auc(p[hi, 2], p[lo, 2])
    out["comp_certain"] = out["p_certain_ne"]
    if lengths is not None:
        L = np.asarray(lengths)
        for k in range(6):
            m = ut & (L == k)
            if m.any():
                out[f"excess_take_len{k}"] = float((g - d)[m].mean())
    return out
