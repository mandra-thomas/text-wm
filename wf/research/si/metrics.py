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
    gain: the model's task gain (PRIMARY, v2, review M1): the log loss the model avoids by splitting on the task line,
          against its own task-ignoring prediction pbar = (p_al + p_ot)/2,
          mean of 1/2 [KL(pi_al || pbar) + KL(pi_ot || pbar)] - 1/2 [KL(pi_al || p_al) + KL(pi_ot || p_ot)].
          History-reading error enters both terms and largely cancels; for the oracle it equals `value`; ignoring the
          task gives 0; over-use lowers it. Not a proper score on its own, so `loss` is co-reported;
    loss: mean KL(pi || p) over the aligned and the other line (proper; 0 only at the oracle; co-reported);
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
    pbar = (pa + po) / 2
    gain = 0.5 * (kl_bern(qa, pbar) + kl_bern(qo, pbar)) - loss
    return {"n": int(mask.sum()), "gain": float(gain.mean()), "loss": float(loss.mean()), "value": float(value.mean()),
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
    lu_ref = legitimate_use(shrink(P_ref, a), PI, mask_lu)
    lu_x = legitimate_use(P_x, PI, mask_lu)
    return {"alpha_star": a, "loss_ref_shrunk": lu_ref["loss"], "loss_x": lu_x["loss"],
            "sa": lu_ref["loss"] - lu_x["loss"], "gain_ref_shrunk": lu_ref["gain"], "gain_x": lu_x["gain"],
            "sa_gain": lu_x["gain"] - lu_ref["gain"]}


def frontier_advantage(points: list, id_x: float, loss_x: float) -> dict:
    """[v1 only; superseded in v2 by the matched-dependence comparator, because a coarse interpolated frontier is
    biased toward the tested arm where the trade-off curve dips (review C2). Kept to reproduce v1's numbers.] Advantage of arm x over a non-selective dose frontier. points: (tv, loss) of the natural arm (dose 0) and the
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


MUE_ID = 0.02    # minimum useful reduction of inappropriate dependence (absolute, probability scale)
ID_MATCH_TOL = 0.01         # kept for v1-era callers; v2 uses match_tolerance()
ID_MATCH_TOL_FLOOR = 0.005  # matched-dependence comparator: tolerance = max(floor, share x claimed reduction)
ID_MATCH_TOL_SHARE = 0.25


def match_tolerance(reduction: float) -> float:
    """Equivalence tolerance for the dependence match between the tested arm and its matched non-selective arm: a
    quarter of the reduction being claimed, at least 0.005 (v2; an absolute 0.01 was too loose on a set where every
    arm's dependence is below 0.01 and too strict where it is 0.1 to 0.2)."""
    return max(ID_MATCH_TOL_FLOOR, ID_MATCH_TOL_SHARE * abs(reduction))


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


def equivalent(d, tol: float, level: float = 0.90) -> dict:
    """Two one-sided tests at (1 - level)/2 each: the `level` interval of the mean paired difference lies in (-tol, tol)."""
    d = np.asarray(d, dtype=float)
    n = d.size
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(1 - (1 - level) / 2, n - 1)
    lo, hi = m - q * se, m + q * se
    return {"mean": float(m), "lo": float(lo), "hi": float(hi), "equivalent": bool(-tol < lo and hi < tol)}


def selective_claim(d_id_vs_n, d_gain_vs_n, d_gain_vs_matched, d_id_vs_matched, margin_gain, d_id_vs_dup=None,
                    alpha: float = 0.05, mue: float = MUE_ID, identifiable: bool = True,
                    tol: float | None = None) -> dict:
    """The design's claim of selective invariance for arm x against the natural arm N (v2, section 8), seeds paired:
      id_vs_N       ID_x - ID_N < 0                    less inappropriate dependence than N
      gain_noninf   G_x - G_N > -margin_gain           task gain (legitimate use) not worse than N's by the margin
      gain_vs_match G_x - G_M > 0                      more task gain than the non-selective arm M whose dose was
                                                       matched to x's dependence (a direct paired comparison; review
                                                       C2(b)), valid only if ID_x and ID_M are equivalent within tol
      id_vs_DUP     ID_x - ID_DUP < 0                  (copy arms) the reduction needs the redrawn lines, not only the
                                                       extra exposure to settled steps
    Size condition (not a test): mean reduction against N at least `mue`.
    Preconditions of the comparator (otherwise it is 'not determined' and the claim cannot hold):
      identifiable  global AND local identifiability from `comparator_preconditions` (v2.1);
      match_check   the 90% interval of ID_x - ID_M lies inside +-tol (v2.1: the gain-unit tolerance from
                    `comparator_preconditions`; v2's share-of-reduction rule if tol is None)."""
    comp = {"id_vs_N": (d_id_vs_n, "less", 0.0), "gain_noninf": (d_gain_vs_n, "greater", -margin_gain),
            "gain_vs_match": (d_gain_vs_matched, "greater", 0.0)}
    if d_id_vs_dup is not None:
        comp["id_vs_DUP"] = (d_id_vs_dup, "less", 0.0)
    r = iut(comp, alpha)
    if tol is None:                       # v2 rule; v2.1 passes the gain-unit tolerance from comparator_preconditions
        tol = match_tolerance(float(np.mean(d_id_vs_n)))
    r["match_check"] = {**equivalent(d_id_vs_matched, tol), "tol": tol}
    r["identifiable"] = bool(identifiable)
    r["claim"] = bool(r["claim"] and r["match_check"]["equivalent"] and identifiable)
    r["useful_size"] = bool(np.mean(d_id_vs_n) <= -mue)
    r["claim_useful"] = r["claim"] and r["useful_size"]
    return r


GAIN_TOL_SHARE = 0.25    # the dependence-match tolerance may cost at most a quarter of a margin of task gain


def comparator_preconditions(doses, pilot_ids, pilot_gains, target_id: float, id_n: float, delta: float,
                             se_gap: float | None = None) -> dict:
    """Preconditions of the matched comparator, read from the pilot (v2.1; confirming review B5). pilot_ids and
    pilot_gains are (seeds x doses) arrays of the non-selective arm's dependence and task gain, doses ascending;
    target_id is the tested arm's pilot mean dependence; id_n is N's. Returns the matched dose and:
      global_ident  N's dependence minus that at the top dose is at least the minimum useful effect;
      local_ident   the matched dose is interpolated (not clipped at a grid end), and the two bracketing doses'
                    mean dependences differ by at least 2 standard errors of that difference and by at least the
                    tolerance (where dependence is flat in dose, matching on it cannot pin the dose down);
      tol           the dependence-equivalence tolerance, in gain units: GAIN_TOL_SHARE * delta divided by the local
                    slope of gain on dependence between the bracketing doses, capped at a quarter of the claimed
                    reduction (so that a dependence mismatch inside the tolerance can move the expected gain by at
                    most a quarter of a margin).
    se_gap: if given (the pooled seed-by-arm residual SD times sqrt(2/S)), used for the 2-SE condition; otherwise
    the SD of the per-seed differences over sqrt(S)."""
    I_ = np.asarray(pilot_ids, float)
    G_ = np.asarray(pilot_gains, float)
    mi, mg = I_.mean(0), G_.mean(0)
    m = match_dose(doses, mi, target_id)
    out = {"dose": m["dose"], "where": m["where"], "global_ident": bool(id_n - mi[-1] >= MUE_ID)}
    red = abs(target_id - id_n)
    if m["where"] != "interpolated":
        out.update({"local_ident": False, "tol": ID_MATCH_TOL_SHARE * red, "why": "matched dose not interpolated"})
        return out
    x = np.log2(np.asarray(doses, float))
    j = int(np.searchsorted(x, np.log2(m["dose"])))
    j = min(max(j, 1), len(doses) - 1)
    gap = float(mi[j - 1] - mi[j])
    if se_gap is None:
        dd = I_[:, j - 1] - I_[:, j]
        se_gap = float(dd.std(ddof=1) / np.sqrt(dd.size)) if dd.size > 1 else float("inf")
    slope = (mg[j - 1] - mg[j]) / gap if gap != 0 else float("inf")
    tol_gain = GAIN_TOL_SHARE * delta / abs(slope) if slope != 0 else float("inf")
    tol = float(min(ID_MATCH_TOL_SHARE * red, tol_gain))
    out.update({"bracket": [float(doses[j - 1]), float(doses[j])], "gap": gap, "se_gap": float(se_gap),
                "gain_slope_per_id": float(slope), "tol": tol, "tol_gain": float(tol_gain),
                "local_ident": bool(abs(gap) >= 2 * se_gap and abs(gap) >= tol)})
    return out


def match_dose(doses, ids, target: float) -> dict:
    """Dose of the non-selective arm whose dependence matches `target`, by linear interpolation of mean dependence in
    log2(dose) between the two grid doses that bracket it. Reads dependence only, never legitimate use (review
    C2(b)). Outside the grid the nearest end is returned and flagged."""
    d = np.log2(np.asarray(doses, dtype=float))
    v = np.asarray(ids, dtype=float)
    order = np.argsort(d)
    d, v = d[order], v[order]
    # dependence falls with dose; interpolate on the decreasing sequence
    if target >= v[0]:
        return {"dose": float(2 ** d[0]), "where": "above_grid"}
    if target <= v[-1]:
        return {"dose": float(2 ** d[-1]), "where": "below_grid"}
    for i in range(len(d) - 1):
        lo, hi = v[i + 1], v[i]
        if lo <= target <= hi:
            f = 0.0 if hi == lo else (hi - target) / (hi - lo)
            return {"dose": float(2 ** (d[i] + f * (d[i + 1] - d[i]))), "where": "interpolated"}
    return {"dose": float(2 ** d[int(np.argmin(np.abs(v - target)))]), "where": "non_monotone_nearest"}


def pooled_paired_sd(table: np.ndarray, level: float = 0.80) -> dict:
    """Seed-by-arm table (seeds x arms) of one per-run metric. Fits the additive model seed + arm; returns the
    residual SD, its degrees of freedom ((S-1)(A-1)), the SD of a paired difference between two arms (sqrt(2) times
    the residual SD, assuming equal residual variance across arms), and its one-sided `level` upper confidence limit
    (review M2: pooling gives 14 degrees of freedom with 8 arms and 3 seeds, factor about 1.22, instead of 2 and 2.12)."""
    t = np.asarray(table, dtype=float)
    S, A = t.shape
    resid = t - t.mean(1, keepdims=True) - t.mean(0, keepdims=True) + t.mean()
    df = (S - 1) * (A - 1)
    sd = float(np.sqrt((resid ** 2).sum() / df))
    up = float(np.sqrt(df / stats.chi2.ppf(1 - level, df)))
    return {"resid_sd": sd, "df": df, "paired_sd": sd * np.sqrt(2), "upper_factor": up,
            "paired_sd_upper": sd * np.sqrt(2) * up,
            "per_arm_resid_sd": [float(np.sqrt((resid[:, j] ** 2).sum() / max(S - 1, 1))) for j in range(A)]}


def existence_check(id_tv: np.ndarray, id_signed: np.ndarray, threshold: float = 0.03, lower: float = 0.015) -> dict:
    """Existence gate on the natural arm across seeds: mean |dependence| at least `threshold` with one-sided 90% lower
    bound at least `lower`, AND the signed mean positive with one-sided 90% lower bound above 0, so that symmetric
    line-specific noise (which gives a positive mean absolute difference) cannot pass (review minor point)."""
    a, s = np.asarray(id_tv, float), np.asarray(id_signed, float)
    n = a.size
    q = stats.t.ppf(0.90, n - 1)
    lb_a = a.mean() - q * a.std(ddof=1) / np.sqrt(n)
    lb_s = s.mean() - q * s.std(ddof=1) / np.sqrt(n)
    return {"tv_mean": float(a.mean()), "tv_lb90": float(lb_a), "signed_mean": float(s.mean()),
            "signed_lb90": float(lb_s),
            "pass": bool(a.mean() >= threshold and lb_a >= lower and s.mean() > 0 and lb_s > 0)}


def use_slopes_by_template(P: np.ndarray, PI: np.ndarray, mask: np.ndarray) -> dict:
    """On informative unsettled probes:
      code_slope  the direct code-reading slope (gated; confirming review B2): the model's aligned-line prediction
                  under template I minus under template U, regressed through the origin on the oracle's same
                  difference. A model that reads the code moves like the oracle (1); one that ignores it, 0.
      slope_I     the model's aligned-minus-other change under template I on the oracle's (the use slope);
      slope_U     the same change under template U lines on the oracle's template-I change; this is inappropriate
                  dependence on unsettled probes, part of the phenomenon, so the ratio slope_U / slope_I is a
                  diagnostic only (it differs between logging policies for a learner that reads the code equally
                  well)."""
    dq = PI[mask, LI["al_I"]] - PI[mask, LI["ot_I"]]
    dI = P[mask, LI["al_I"]] - P[mask, LI["ot_I"]]
    dU = P[mask, LI["al_U"]] - P[mask, LI["ot_U"]]
    cq = PI[mask, LI["al_I"]] - PI[mask, LI["al_U"]]
    cm = P[mask, LI["al_I"]] - P[mask, LI["al_U"]]
    den = (dq ** 2).sum()
    return {"slope_I": float((dq * dI).sum() / den), "slope_U": float((dq * dU).sum() / den),
            "code_slope": float((cq * cm).sum() / (cq ** 2).sum())}


CODE_SLOPE_MIN = 0.5


def template_check(code_slopes, ratio_u_over_i=None) -> dict:
    """Pre-set rule on the natural arm's seeds (v2.1): the code is 'learned' if the mean direct code-reading slope is
    at least 0.5 and its one-sided 90% lower bound (t over seeds) is above 0. The U-to-I slope ratio is reported as a
    diagnostic of dependence under template U, not gated."""
    c = np.asarray(code_slopes, float)
    n = c.size
    lb = c.mean() - stats.t.ppf(0.90, n - 1) * c.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    out = {"code_slope_mean": float(c.mean()), "code_slope_lb90": float(lb), "per_seed": [float(x) for x in c],
           "learned": bool(c.mean() >= CODE_SLOPE_MIN and lb > 0)}
    if ratio_u_over_i is not None:
        out["ratio_U_over_I_diagnostic"] = [float(x) for x in ratio_u_over_i]
    return out


def claim_probability(n: int, sd_id: float, sd_gain: float, delta: float, true_reduction: float = 0.03,
                      true_advantage: float | None = None, reps: int = 4000, seed: int = 0,
                      tol: float | None = None) -> float:
    """Simulated probability that the full claim (four components, the dependence-matching check and the useful
    size) holds with n confirmatory seeds, given paired SDs of the dependence and the task-gain differences. True
    values: dependence reduction `true_reduction` (also against DUP and 0 against the matched arm), no change in gain
    against N, gain advantage over the matched arm `true_advantage` (default: one margin, the minimum useful
    advantage)."""
    rng = np.random.default_rng(seed)
    adv = delta if true_advantage is None else true_advantage
    tc = stats.t.ppf(0.95, n - 1)
    q = tc

    def rej(v, thr, side):
        m, se = v.mean(1), v.std(1, ddof=1) / np.sqrt(n)
        return (m - thr) / se < -tc if side == "less" else (m - thr) / se > tc
    x1 = rng.normal(-true_reduction, sd_id, (reps, n))
    xm = rng.normal(0.0, sd_id, (reps, n))
    if tol is None:
        tol = np.maximum(ID_MATCH_TOL_FLOOR, ID_MATCH_TOL_SHARE * np.abs(x1.mean(1)))
    eq = (xm.mean(1) - q * xm.std(1, ddof=1) / np.sqrt(n) > -tol) & \
         (xm.mean(1) + q * xm.std(1, ddof=1) / np.sqrt(n) < tol)
    ok = (rej(x1, 0, "less") & rej(rng.normal(0, sd_gain, (reps, n)), -delta, "greater")
          & rej(rng.normal(adv, sd_gain, (reps, n)), 0, "greater") & eq
          & rej(rng.normal(-true_reduction, sd_id, (reps, n)), 0, "less") & (x1.mean(1) <= -MUE_ID))
    return float(ok.mean())


SIZING_REDUCTION = 0.03      # the true reduction the sizing rule assumes (1.5 times the minimum useful effect)


def sizing_tolerance(pre: dict) -> float:
    """The dependence-match tolerance used for SIZING (reviewer's addendum f17f23c): a quarter of the assumed reduction
    (0.03), or the gain-unit tolerance if smaller. The pilot's observed reduction must not enter sizing; it is used
    only in the confirmatory claim's own tolerance (`comparator_preconditions`' tol)."""
    return float(min(ID_MATCH_TOL_SHARE * SIZING_REDUCTION, pre.get("tol_gain", float("inf"))))


def sizing_rule(pooled_id: dict, pooled_gain: dict, delta: float, grid=(5, 8, 12, 16), target: float = 0.8,
                tol: float | None = None) -> dict:
    """The v2 confirmatory sizing rule (fixed before any GPU run; review M2): take the pooled paired SDs of the
    dependence and of the task gain from the pilot (seed-by-arm residuals over all pilot arms) at their one-sided
    80% upper confidence limits, and choose the smallest n in `grid` whose simulated probability of a useful claim
    is at least `target`; None means the confirmatory stage is not run as designed. Reads spreads only, never
    effect sizes."""
    sid, sg = pooled_id["paired_sd_upper"], pooled_gain["paired_sd_upper"]
    probs = {n: claim_probability(n, max(sid, 1e-4), max(sg, 1e-9), delta, tol=tol) for n in grid}
    pick = next((n for n in grid if probs[n] >= target), None)
    return {"sd_id_used": sid, "sd_gain_used": sg, "sd_gain_over_delta": sg / delta, "probabilities": probs,
            "tol": tol, "n": pick}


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
