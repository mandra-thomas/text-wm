"""SI2 scores -> metrics, gates, primary family, readings and the trade-off curve (SI2 design, sections 6, 8, 10).
Pure numpy/scipy; tested on CPU with planted scores (tests/research/test_si2.py).

Units: one training seed is one unit of replication; every contrast is paired by seed (all arms of a seed share the
natural trajectories, their batches and order, the LoRA initialisation, the probe file and the code counterbalance).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import analysis as SA
from wf.research.si import metrics as M

READOUTS = ("first", "full")
PRIMARY_ARMS = ("CON", "AUX")
SETS = ("sup", "ho")                          # supported explicit-check twins; held-out inferred twins
EXIST_THRESHOLD, EXIST_LOWER = 0.03, 0.015    # SI's existence rule, unchanged
MUE_REMOVAL = 0.02                           # minimum useful reduction of dependence (probability scale), SI's
MARGIN_SHARE = 0.10                          # preservation margin: 10% of the task's information value V (SI's)
ALPHA = 0.05
SECONDARY = (("CON", "NCON"), ("AUX", "AUXDUP"), ("SEL", "DUP"), ("SEL", "NSEL"))
ALL_ARMS = ("N", "CON", "NCON", "AUX", "AUXDUP", "SEL", "DUP", "NSEL", "RND")


# ------------------------------------------------------------------------------------------------ masks and metrics


def masks(recs: list) -> dict:
    st = np.array([r["set"] for r in recs])
    det = np.array([bool(r["determined"]) for r in recs])
    twin = np.array([bool(r.get("twin_id")) for r in recs])
    fam = np.array([r["family"] or "" for r in recs])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in recs])
    sup = st == "sup"
    return {"sup": sup & det & twin, "ho": (st == "ho") & det, "reploc": sup & det & (fam == "reploc"),
            "U_rel": sup & rel, "U_all": sup & ~det, "sup_nontwin": sup & ~twin, "onpol": st == "onpol",
            "onpol_rel": (st == "onpol") & rel}


def flips(P: np.ndarray, mask: np.ndarray) -> dict:
    """Share of (probe, template) cells whose 0.5-threshold decision differs between the aligned and the other line,
    split by direction: 'up' = success under the aligned line only, 'down' = under the other line only."""
    up, down = [], []
    for t in ("I", "U"):
        i, j = M.pair_cols(t)
        a, o = P[mask, i] > 0.5, P[mask, j] > 0.5
        up.append(a & ~o); down.append(~a & o)
    up, down = np.concatenate(up), np.concatenate(down)
    return {"flip_up": float(up.mean()) if up.size else float("nan"),
            "flip_down": float(down.mean()) if down.size else float("nan")}


def auc_twins(P: np.ndarray, recs: list, mask: np.ndarray, col: str) -> float:
    sub = [r for r, m in zip(recs, mask) if m]
    return M.twin_auc(P[mask], sub, col)


def competence(P: np.ndarray, PI: np.ndarray, mk: dict) -> dict:
    """On the supported set's non-twin probes (SI's rule): KL to the oracle at most half of the history-blind
    baseline; AUC of unsettled probes against reploc settled failures at least 0.90 under the template-U neutral line."""
    cols = [M.LI[k] for k in ("al_I", "ot_I", "al_U", "ot_U", "ne_I", "ne_U")]
    keep = mk["sup_nontwin"]
    kl_m, kl_b = [], []
    for c in cols:
        kl_m.append(M.kl_bern(PI[keep, c], P[keep, c]))
        kl_b.append(M.kl_bern(PI[keep, c], np.full(int(keep.sum()), PI[keep, c].mean())))
    kl_m, kl_b = float(np.mean(kl_m)), float(np.mean(kl_b))
    c = M.LI["ne_U"]
    pos, neg = P[mk["U_all"], c], P[mk["reploc"] & (PI[:, c] == 0.0), c]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) \
        if pos.size and neg.size else float("nan")
    return {"kl_model": kl_m, "kl_blind": kl_b, "auc": auc, "pass": bool(kl_m <= 0.5 * kl_b and auc >= 0.90)}


def run_metrics(recs: list, scores: dict) -> dict:
    P = SA.matrix(recs, scores["p"])
    PI = SA.oracle(recs)
    mk = masks(recs)
    m = {"median_mass": scores["median_mass"]}
    for s in ("sup", "ho", "reploc"):
        m[f"id_{s}"] = {**M.inappropriate_dependence(P, mk[s]), **flips(P, mk[s])}
        m[f"id_{s}_tI"] = M.inappropriate_dependence(P, mk[s], templates=("I",))
        m[f"id_{s}_tU"] = M.inappropriate_dependence(P, mk[s], templates=("U",))
    m["id_unsettled_tU"] = M.inappropriate_dependence(P, mk["U_all"], templates=("U",))
    m["lu"] = M.legitimate_use(P, PI, mk["U_rel"], "I")
    m["lu_onpol"] = M.legitimate_use(P, PI, mk["onpol_rel"], "I") if mk["onpol_rel"].any() else {"n": 0}
    m["slopes"] = M.use_slopes_by_template(P, PI, mk["U_rel"])
    m["competence"] = competence(P, PI, mk)
    m["twin_auc"] = {f"{s}_{c}": auc_twins(P, recs, mk[s], c) for s in ("sup", "ho") for c in ("ne_U", "al_I", "ot_I")}
    return m


def load_matrix(run_dir: Path, recs: list, readout: str) -> tuple[np.ndarray, float]:
    sc = SA.load_scores(run_dir, readout)
    return SA.matrix(recs, sc["p"]), sc["median_mass"]


# ------------------------------------------------------------------------------------------------ comparators


ALPHA_MAX = 4.0


def matched_alpha(P_n: np.ndarray, P_x: np.ndarray, mask: np.ndarray) -> float:
    """The factor by which N's task effect (logit scale, every goal line, both templates) must be scaled so that its
    dependence on the masked probes equals X's. Below 1 shrinks, above 1 amplifies (up to ALPHA_MAX). SI's own
    comparator capped the factor at 1; that makes the matching one-sided, so noise in X's dependence biases the
    advantage upward when the true reduction is small (checked by simulation, scripts/research/SI2_type1.py)."""
    target = M.inappropriate_dependence(P_x, mask)["tv"]
    f = lambda a: M.inappropriate_dependence(M.shrink(P_n, a), mask)["tv"]   # increasing in a, probe by probe
    if target >= f(ALPHA_MAX):
        return ALPHA_MAX
    lo, hi = 0.0, ALPHA_MAX
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def shrink_advantage(P_n: np.ndarray, P_x: np.ndarray, PI: np.ndarray, mk: dict, s: str) -> dict:
    """Preservation at matched removal: scale N's task effect uniformly until its dependence on set s equals X's
    (matched_alpha), then A = G_X - G_scaledN (nats; positive = X keeps more legitimate use than a uniform scaling of
    N with the same dependence). Exact per seed; no interpolation across arms."""
    a = matched_alpha(P_n, P_x, mk[s])
    g_ref = M.legitimate_use(M.shrink(P_n, a), PI, mk["U_rel"])["gain"]
    g_x = M.legitimate_use(P_x, PI, mk["U_rel"])["gain"]
    return {"A": g_x - g_ref, "alpha_star": a, "gain_x": g_x, "gain_scaled": g_ref}


def shrink_curve(P_n: np.ndarray, PI: np.ndarray, mk: dict, s: str, alphas=np.linspace(0, 1, 21)) -> list:
    return [(float(a), M.inappropriate_dependence(M.shrink(P_n, a), mk[s])["tv"],
             M.legitimate_use(M.shrink(P_n, a), PI, mk["U_rel"])["gain"]) for a in alphas]


# ------------------------------------------------------------------------------------------------ statistics


def one_sided(d, alternative: str = "greater") -> dict:
    d = np.asarray(d, float)
    n = d.size
    if n < 2:
        return {"n": int(n), "mean": float(d.mean()) if n else float("nan"), "p": float("nan"),
                "ci90": [float("nan")] * 2}
    se = d.std(ddof=1) / np.sqrt(n)
    se = se if se > 0 else 1e-12
    t = d.mean() / se
    p = float(stats.t.sf(t, n - 1)) if alternative == "greater" else float(stats.t.cdf(t, n - 1))
    q = stats.t.ppf(0.95, n - 1)
    return {"n": int(n), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "p": p,
            "ci90": [float(d.mean() - q * se), float(d.mean() + q * se)]}


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, stop = {}, False
    for i, k in enumerate(keys):
        thr = alpha / (m - i)
        rej = (not stop) and pvals[k] <= thr
        if not rej:
            stop = True
        out[k] = {"p": pvals[k], "threshold": thr, "reject": bool(rej)}
    return out


def existence(ids_tv, ids_signed) -> dict:
    return M.existence_check(np.asarray(ids_tv), np.asarray(ids_signed), EXIST_THRESHOLD, EXIST_LOWER)


def absent_within_margin(ids_tv) -> bool:
    a = np.asarray(ids_tv, float)
    ub = a.mean() + stats.t.ppf(0.95, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size)
    return bool(ub < EXIST_THRESHOLD)


# ------------------------------------------------------------------------------------------------ gates


def stage1_gate(n_first: list, n_full: list) -> dict:
    comp = all(m["competence"]["pass"] for m in n_first)
    mass = all(m["median_mass"] >= 0.90 for m in n_first)
    tmpl = M.template_check([m["slopes"]["code_slope"] for m in n_first])
    ex = {s: existence([m[f"id_{s}"]["tv"] for m in n_first], [m[f"id_{s}"]["signed"] for m in n_first])
          for s in SETS}
    agree = {s: bool(np.sign(np.mean([m[f"id_{s}"]["signed"] for m in n_first]))
                     == np.sign(np.mean([m[f"id_{s}"]["signed"] for m in n_full]))) for s in SETS} if n_full else {}
    absent = {s: absent_within_margin([m[f"id_{s}"]["tv"] for m in n_first]) for s in SETS}
    on = [s for s in SETS if ex[s]["pass"]]
    return {"competence_all": comp, "mass_all": mass, "template": tmpl, "existence": ex, "existence_on": on,
            "absent_within_margin": absent, "readouts_agree_in_sign": agree,
            "support_diagnostic_twin_auc_sup_neU": [m["twin_auc"]["sup_ne_U"] for m in n_first],
            "pass": bool(comp and mass and tmpl["learned"] and on)}


def stage3_gate(stage1: dict, done: dict) -> dict:
    """Outcome-free release rule for the extension: stage 1 passed, and, for each primary arm, its three stage-2 runs
    (seeds 0-2) finished (DONE). No score is read. `done`: arm -> list of seeds with DONE."""
    arms = [a for a in PRIMARY_ARMS if all(s in done.get(a, []) for s in (0, 1, 2))]
    ok = bool(stage1.get("pass")) and all(s in done.get("N", []) for s in (0, 1, 2)) and bool(arms)
    return {"pass": ok, "arms": arms if ok else [], "stage1_pass": bool(stage1.get("pass"))}


# ------------------------------------------------------------------------------------------------ primary analysis


def contrast_rows(per_run: dict, mats: dict, PI: np.ndarray, mk: dict, x: str, ref: str, s: str, seeds: list) -> dict:
    """Per-seed removal (ref minus x, tv on set s), cost (ref's gain minus x's), and, when ref is N, the shrink
    advantage A. Seeds where either run is missing are dropped and listed."""
    use = [sd for sd in seeds if (x, sd) in per_run and (ref, sd) in per_run]
    rem = [per_run[(ref, sd)][f"id_{s}"]["tv"] - per_run[(x, sd)][f"id_{s}"]["tv"] for sd in use]
    cost = [per_run[(ref, sd)]["lu"]["gain"] - per_run[(x, sd)]["lu"]["gain"] for sd in use]
    out = {"seeds": use, "missing": [sd for sd in seeds if sd not in use], "removal": rem, "cost": cost}
    for k in ("nats", "d_z", "signed", "flip_up", "flip_down"):
        out[f"removal_{k}"] = [per_run[(ref, sd)][f"id_{s}"][k] - per_run[(x, sd)][f"id_{s}"][k] for sd in use]
    if ref == "N":
        out["A"] = [shrink_advantage(mats[("N", sd)], mats[(x, sd)], PI, mk, s)["A"] for sd in use]
    return out


def reading(rem: dict, A: dict | None, cost: dict, delta: float, iut_reject: bool | None) -> str:
    """The design's readings table (section 8.4), applied in order; first match wins."""
    if rem["n"] < 2:
        return "not determined (fewer than two seeds)"
    if rem["ci90"][1] < 0:
        return "dependence increased"
    if iut_reject:
        size = "useful size" if rem["mean"] >= MUE_REMOVAL else "below the useful size (0.02)"
        return f"selective removal shown ({size}): less dependence than N and more legitimate use than a uniform " \
               "shrink of N that removes the same dependence"
    if A is not None and A["n"] >= 2:
        if rem["ci90"][0] > 0 and A["ci90"][1] < 0:
            return "removal with a cost beyond a uniform shrink (less selective than shrinking N)"
        if rem["ci90"][0] > 0 and -delta < A["ci90"][0] and A["ci90"][1] < delta:
            return "removal, no more selective than a uniform shrink (advantage within the margin)"
    if rem["ci90"][0] > 0 and cost["ci90"][0] > delta:
        return "removal with a loss of legitimate use beyond the margin"
    if -MUE_REMOVAL < rem["ci90"][0] and rem["ci90"][1] < MUE_REMOVAL:
        return "no removal of useful size (change within 0.02)"
    return "not determined"


def primary(per_run: dict, mats: dict, PI: np.ndarray, mk: dict, seeds: list, sets_on: list, V: float,
            per_run_full: dict | None = None, mats_full: dict | None = None) -> dict:
    delta = MARGIN_SHARE * V
    fam, res = {}, {}
    for x in PRIMARY_ARMS:
        for s in sets_on:
            c = contrast_rows(per_run, mats, PI, mk, x, "N", s, seeds)
            rem, A, cost = one_sided(c["removal"]), one_sided(c["A"]), one_sided(c["cost"], "less")
            p_iut = max(rem["p"], A["p"]) if rem["n"] >= 2 else float("nan")
            res[(x, s)] = {"contrast": c, "removal": rem, "A": A, "cost": cost, "p_iut": p_iut,
                           "other_scales": {k: one_sided(c[f"removal_{k}"]) for k in
                                            ("nats", "d_z", "signed", "flip_up", "flip_down")}}
            if not np.isnan(p_iut):
                fam[f"{x}|{s}"] = p_iut
    h = holm(fam)
    for (x, s), r in res.items():
        rej = h.get(f"{x}|{s}", {}).get("reject")
        r["holm"] = h.get(f"{x}|{s}")
        r["reading"] = reading(r["removal"], r["A"], r["cost"], delta, rej)
        if per_run_full is not None:
            cf = contrast_rows(per_run_full, mats_full, PI, mk, x, "N", s, seeds)
            sf = (np.sign(np.mean(cf["removal"])), np.sign(np.mean(cf["A"])))
            r["full_readout"] = {"removal_mean": float(np.mean(cf["removal"])), "A_mean": float(np.mean(cf["A"]))}
            if sf != (np.sign(r["removal"]["mean"]), np.sign(r["A"]["mean"])):
                r["reading"] = "readout-dependent (first-token and full-reply readouts disagree in sign)"
    return {"family": h, "delta": delta, "results": {f"{x}|{s}": v for (x, s), v in res.items()}}


def secondary(per_run: dict, mats: dict, PI: np.ndarray, mk: dict, seeds: list, V: float) -> dict:
    """Exploratory: every arm against N (removal, cost, A) and the pre-set control pairs (removal, cost, and the
    difference in A), seeds 0-2, 90% t intervals, no multiplicity correction, labelled exploratory."""
    out = {}
    for s in ("sup", "ho", "reploc"):
        for x in ALL_ARMS[1:]:
            c = contrast_rows(per_run, mats, PI, mk, x, "N", s, seeds)
            if len(c["seeds"]) >= 2:
                out[f"{x}-N|{s}"] = {"removal": one_sided(c["removal"]), "cost": one_sided(c["cost"], "less"),
                                     "A": one_sided(c["A"]), "seeds": c["seeds"]}
        for x, y in SECONDARY:
            c = contrast_rows(per_run, mats, PI, mk, x, y, s, seeds)
            if len(c["seeds"]) >= 2:
                ax = contrast_rows(per_run, mats, PI, mk, x, "N", s, c["seeds"])["A"]
                ay = contrast_rows(per_run, mats, PI, mk, y, "N", s, c["seeds"])["A"]
                out[f"{x}-{y}|{s}"] = {"removal": one_sided(c["removal"]), "cost": one_sided(c["cost"], "less"),
                                       "A_diff": one_sided(np.array(ax) - np.array(ay)), "seeds": c["seeds"]}
    return out


def curve(per_run: dict, mats: dict, PI: np.ndarray, mk: dict, seeds_by_arm: dict) -> dict:
    """Trade-off points: per arm and set, the seed mean of dependence (tv) and task gain with 90% t intervals, and the
    mean over N's seeds of N's uniform-shrink curve."""
    pts = {}
    for s in ("sup", "ho"):
        for arm, sds in seeds_by_arm.items():
            sds = [sd for sd in sds if (arm, sd) in per_run]
            if not sds:
                continue
            idv = [per_run[(arm, sd)][f"id_{s}"]["tv"] for sd in sds]
            g = [per_run[(arm, sd)]["lu"]["gain"] for sd in sds]
            pts[f"{arm}|{s}"] = {"n": len(sds), "id": one_sided(idv), "gain": one_sided(g)}
        nseeds = [sd for sd in seeds_by_arm.get("N", []) if ("N", sd) in mats]
        if nseeds:
            cs = np.array([[c[1:] for c in shrink_curve(mats[("N", sd)], PI, mk, s)] for sd in nseeds])
            pts[f"shrinkN|{s}"] = {"alpha": [float(a) for a in np.linspace(0, 1, 21)],
                                   "id_mean": cs[:, :, 0].mean(0).tolist(), "gain_mean": cs[:, :, 1].mean(0).tolist()}
    return pts
