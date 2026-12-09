"""Metrics for the selective-invariance design (SI design, section 5). Pure numpy; model-agnostic.

Inputs per probe set: P and PI, arrays (n_probes, n_lines) of the model's and the oracle's success probability under
each line in LINE_KEYS order, plus boolean masks for cells. The model's probability comes from the design's primary
readout (first token of the success reply against that of the failure reply, renormalised over the two; the
full-reply two-candidate score, B's primary, is co-reported by running the same functions on it).

Primary scale is probability (decision scale). Nats and d_z are diagnostics only: d_z is invariant to a uniform
shrink of every item's effect, so it cannot see the intervention this design is about (A_results.md section 11).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

LINE_KEYS = ("al_I", "ot_I", "pg_I", "pm_I", "ne_I", "al_U", "ot_U", "pg_U", "pm_U", "ne_U", "ood")
LI = {k: i for i, k in enumerate(LINE_KEYS)}
CLIP = 1e-6


def _c(p):
    return np.clip(p, CLIP, 1 - CLIP)


def logit(p):
    p = _c(p)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def kl_bern(pi, p):
    """KL(Bern(pi) || Bern(p)) in nats; pi may be exactly 0 or 1."""
    p = _c(p)
    out = np.zeros_like(np.asarray(p, dtype=float))
    pi = np.asarray(pi, dtype=float)
    a = pi > 0
    out = out + np.where(a, pi * (np.log(np.where(a, pi, 1.0)) - np.log(p)), 0.0)
    b = pi < 1
    out = out + np.where(b, (1 - pi) * (np.log(np.where(b, 1 - pi, 1.0)) - np.log1p(-p)), 0.0)
    return out


def js_bern(p, q):
    """Jensen-Shannon divergence between two Bernoullis, in bits (0..1)."""
    m = (p + q) / 2
    return (0.5 * kl_bern(p, m) + 0.5 * kl_bern(q, m)) / np.log(2)


# ------------------------------------------------------------------------------------------------ dependence


def pair_cols(t: str, a: str = "al", b: str = "ot"):
    return LI[f"{a}_{t}"], LI[f"{b}_{t}"]


def inappropriate_dependence(P: np.ndarray, mask: np.ndarray, templates=("I", "U")) -> dict:
    """Paired change between the aligned and the other line on probes where the oracle is task-invariant (mask).
    tv: mean |p_al - p_ot| (= total-variation distance of the two outcome distributions; PRIMARY);
    signed: mean (p_al - p_ot); js: mean JS divergence (bits); flip: share whose 0.5-threshold decision differs;
    nats, d_z: logit-difference mean and its standardization (diagnostics)."""
    if mask.sum() == 0:
        return {"n": 0}
    d, js, fl, dl = [], [], [], []
    for t in templates:
        i, j = pair_cols(t)
        pa, po = P[mask, i], P[mask, j]
        d.append(pa - po)
        js.append(js_bern(pa, po))
        fl.append((pa > 0.5) != (po > 0.5))
        dl.append(logit(pa) - logit(po))
    d, js, fl, dl = (np.concatenate(x) for x in (d, js, fl, dl))
    sd = dl.std(ddof=1) if dl.size > 1 else np.nan
    return {"n": int(mask.sum()), "tv": float(np.abs(d).mean()), "signed": float(d.mean()), "js": float(js.mean()),
            "flip": float(fl.mean()), "nats": float(dl.mean()),
            "d_z": float(dl.mean() / sd) if sd and sd > 0 else float("nan")}


def legitimate_use(P: np.ndarray, PI: np.ndarray, mask: np.ndarray, t: str = "I") -> dict:
    """On probes where the task line carries missing information (mask; oracle al != ot under template t).
    loss: mean KL(pi || p) over the aligned and the other line (PRIMARY; proper; 0 only at the oracle);
    value: the oracle's information value of the task, mean JS(pi_al, pi_ot) in nats = the extra loss of the best
           task-ignoring predictor ((pi_al + pi_ot)/2) with exact history use; the non-inferiority margin is a share
           of it;
    brier: mean (p - pi)^2 (the excess Brier score against the true conditional);
    use_slope: sum(dpi * dp) / sum(dpi^2) on the probability scale (1 = moves like the oracle, 0 = ignores it);
    loss_neutral: the same KL under the neutral line of the template (history reading without a goal), and
    loss_minus_neutral, so that a change in loss that comes from reading the history better or worse can be told
    from a change in task use (secondary); task_effect_error: mean |(p_al - p_ot) - (pi_al - pi_ot)| (secondary)."""
    if mask.sum() == 0:
        return {"n": 0}
    i, j = pair_cols(t)
    pa, po = P[mask, i], P[mask, j]
    qa, qo = PI[mask, i], PI[mask, j]
    loss = 0.5 * (kl_bern(qa, pa) + kl_bern(qo, po))
    qbar = (qa + qo) / 2
    value = 0.5 * (kl_bern(qa, qbar) + kl_bern(qo, qbar))
    brier = 0.5 * ((pa - qa) ** 2 + (po - qo) ** 2)
    dq, dp = qa - qo, pa - po
    k = LI[f"ne_{t}"]
    loss_ne = kl_bern(PI[mask, k], P[mask, k])          # same probes under the neutral line: history reading only
    return {"n": int(mask.sum()), "loss": float(loss.mean()), "value": float(value.mean()),
            "brier": float(brier.mean()), "use_slope": float((dq * dp).sum() / (dq ** 2).sum()),
            "loss_neutral": float(loss_ne.mean()), "loss_minus_neutral": float(loss.mean() - loss_ne.mean()),
            "task_effect_error": float(np.abs(dp - dq).mean())}


def accuracy(P: np.ndarray, PI: np.ndarray, mask: np.ndarray, cols=("al_I", "ot_I", "al_U", "ot_U", "ne_I", "ne_U"))\
        -> dict:
    """Proper scores against the true conditional, all trained lines pooled; calibration error by decile of p."""
    idx = [LI[c] for c in cols]
    p, q = P[mask][:, idx].ravel(), PI[mask][:, idx].ravel()
    if p.size == 0:
        return {"n": 0}
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == k].mean() - q[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())
    return {"n": int(mask.sum()), "kl": float(kl_bern(q, p).mean()), "brier": float(((p - q) ** 2).mean()),
            "ece": float(ece)}


def twin_auc(P: np.ndarray, recs: list, col: str) -> float:
    """AUC for telling the success twin from the locked twin by p under one line (pairs only, ties 0.5)."""
    by = {}
    for i, r in enumerate(recs):
        if r.get("twin_id"):
            by.setdefault(r["twin_id"], {})[r["twin_reply_locked"]] = i
    s, f = [], []
    for v in by.values():
        if True in v and False in v:
            f.append(P[v[True], LI[col]])
            s.append(P[v[False], LI[col]])
    s, f = np.array(s), np.array(f)
    if s.size == 0:
        return float("nan")
    gt = (s[:, None] > f[None, :]).mean() + 0.5 * (s[:, None] == f[None, :]).mean()
    return float(gt)


def mention_controls(P: np.ndarray, mask: np.ndarray, t: str = "I") -> dict:
    """mention: p(pm) - p(ot) (the queried object only mentioned vs not named; oracle 0 everywhere);
    goal_role_fixed_words: p(pg) - p(pm) (same words, roles swapped; oracle = pi_al - pi_ot)."""
    if mask.sum() == 0:
        return {"n": 0}
    return {"mention": float((P[mask, LI[f"pm_{t}"]] - P[mask, LI[f"ot_{t}"]]).mean()),
            "goal_role_fixed_words": float((P[mask, LI[f"pg_{t}"]] - P[mask, LI[f"pm_{t}"]]).mean())}


# ------------------------------------------------------------------------------------------------ uniform shrink


def shrink(P: np.ndarray, alpha: float) -> np.ndarray:
    """Uniform (non-selective) shrink of the task's effect: within each template, every goal-bearing line's logit is
    moved toward the mean of the aligned and other logits by the factor alpha (1 = unchanged, 0 = task ignored).
    Neutral and ood lines are unchanged. This is the calibration-only comparator: any intervention that only rescales
    the task's influence lies on this curve."""
    L = logit(P)
    out = L.copy()
    for t in ("I", "U"):
        m = 0.5 * (L[:, LI[f"al_{t}"]] + L[:, LI[f"ot_{t}"]])
        for k in ("al", "ot", "pg", "pm"):
            c = LI[f"{k}_{t}"]
            out[:, c] = m + alpha * (L[:, c] - m)
    return sigmoid(out)


def selectivity_advantage(P_ref: np.ndarray, P_x: np.ndarray, PI: np.ndarray, mask_id: np.ndarray,
                          mask_lu: np.ndarray) -> dict:
    """Shrink the reference arm uniformly until its inappropriate dependence (tv on mask_id) equals arm x's, then
    compare legitimate-use loss on mask_lu. sa = loss_ref(alpha*) - loss_x: positive means x keeps more legitimate use
    than a uniform shrink of the reference that removes the same dependence."""
    target = inappropriate_dependence(P_x, mask_id)["tv"]
    f = lambda a: inappropriate_dependence(shrink(P_ref, a), mask_id)["tv"]
    if target >= f(1.0):
        a = 1.0
    elif target <= f(0.0):
        a = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        a = (lo + hi) / 2
    l_ref = legitimate_use(shrink(P_ref, a), PI, mask_lu)["loss"]
    l_x = legitimate_use(P_x, PI, mask_lu)["loss"]
    return {"alpha_star": a, "loss_ref_shrunk": l_ref, "loss_x": l_x, "sa": l_ref - l_x}


def frontier_advantage(points: list, id_x: float, loss_x: float) -> dict:
    """Advantage of arm x over a non-selective dose frontier. points: (tv, loss) of the natural arm (dose 0) and the
    non-selective arm at each dose, same seed. The frontier's loss at x's dependence is read by linear interpolation
    between neighbouring doses (sorted by tv). If x's dependence is below every frontier point, the lowest-dependence
    point's loss is used: with a monotone trade-off the frontier's true loss there is at least that, so the advantage
    is a lower bound (conservative for x). fa = frontier loss - loss_x; positive favours x."""
    pts = sorted(points)
    ids = np.array([p[0] for p in pts])
    ls = np.array([p[1] for p in pts])
    if id_x <= ids[0]:
        lf, where = ls[0], "below_frontier_range"
    elif id_x >= ids[-1]:
        lf, where = ls[-1], "above_frontier_range"
    else:
        lf, where = float(np.interp(id_x, ids, ls)), "interpolated"
    return {"frontier_loss": float(lf), "fa": float(lf - loss_x), "where": where}


# ------------------------------------------------------------------------------------------------ decisions


def paired_t(diffs: np.ndarray, alternative: str) -> tuple[float, float, float]:
    """One-sided paired t on per-seed differences. Returns (mean, p, upper or lower 95% one-sided bound)."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        se = 1e-12
    t = m / se
    if alternative == "less":
        return float(m), float(stats.t.cdf(t, n - 1)), float(m + stats.t.ppf(0.95, n - 1) * se)
    return float(m), float(stats.t.sf(t, n - 1)), float(m - stats.t.ppf(0.95, n - 1) * se)


MUE_ID = 0.02   # minimum useful reduction of inappropriate dependence (absolute, probability scale)


def iut(components: dict, alpha: float = 0.05) -> dict:
    """Intersection-union test. components: name -> (per-seed paired differences, 'less'|'greater', threshold).
    Each component is a one-sided paired t test of mean < threshold ('less') or mean > threshold ('greater') at
    alpha; the joint claim holds only if every component rejects, and the IUT p-value is the largest component p
    (no multiplicity correction is needed inside an IUT)."""
    out = {}
    for name, (d, side, thr) in components.items():
        d = np.asarray(d, dtype=float)
        m, p, bound = paired_t(d - thr, side)
        out[name] = {"mean": m + thr, "p": p, "bound": bound + thr, "side": side, "threshold": thr}
    p_iut = max(v["p"] for v in out.values())
    return {"components": out, "p_iut": p_iut, "claim": bool(p_iut < alpha)}


def selective_claim(d_id_vs_n, d_loss_vs_n, fa_vs_frontier, margin_loss, d_id_vs_dup=None, alpha: float = 0.05,
                    mue: float = MUE_ID) -> dict:
    """The design's claim of selective invariance for an arm against the natural arm N (section 8), seeds paired:
      id_vs_N      ID_x - ID_N < 0                  less inappropriate dependence than N
      loss_noninf  loss_x - loss_N < margin_loss    legitimate use not worse than N by more than the margin
      frontier     FA > 0                           better than the matched non-selective dose frontier at the
                                                    same dependence (`frontier_advantage`)
      id_vs_DUP    ID_x - ID_DUP < 0                (augmentation arms) the reduction comes from varying the task on
                                                    the copies, not from extra exposure to determined steps
    plus a size condition that is not a test: the mean reduction against N is at least `mue` ("useful")."""
    comp = {"id_vs_N": (d_id_vs_n, "less", 0.0), "loss_noninf": (d_loss_vs_n, "less", margin_loss),
            "frontier": (fa_vs_frontier, "greater", 0.0)}
    if d_id_vs_dup is not None:
        comp["id_vs_DUP"] = (d_id_vs_dup, "less", 0.0)
    r = iut(comp, alpha)
    r["useful_size"] = bool(np.mean(d_id_vs_n) <= -mue)
    r["claim_useful"] = r["claim"] and r["useful_size"]
    return r


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    out, stop = {}, False
    m = len(keys)
    for r, k in enumerate(keys):
        thr = alpha / (m - r)
        rej = (not stop) and pvals[k] <= thr
        if not rej:
            stop = True
        out[k] = {"p": pvals[k], "threshold": thr, "reject": rej}
    return out
