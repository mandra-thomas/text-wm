"""Reading GPU-pilot scores into the design's metrics (SI design v2, sections 6, 8 and 10). Pure numpy; tested on CPU
with planted scores. Used by scripts/research/SI_gate.py (stage-1 gates) and scripts/research/SI_analysis.py (pilot
report). Pilot outputs are descriptive only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.si import metrics as M

READOUTS = ("first", "full")          # first-token decision (primary) and full reply (co-reported)


def load_scores(run_dir: Path, readout: str = "first") -> dict:
    """(probe_id, line) -> model success probability under the readout (None if the readout is undefined)."""
    key = "L_first" if readout == "first" else "L_full"
    out, mass = {}, []
    for line in open(Path(run_dir) / "scores_final.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        v = r.get(key)
        out[(r["probe_id"], r["line"])] = None if v is None else 1.0 / (1.0 + np.exp(-v))
        mass.append(r.get("mass_first" if readout == "first" else "mass_full", np.nan))
    return {"p": out, "median_mass": float(np.nanmedian(mass)) if mass else float("nan")}


def matrix(recs: list, p: dict) -> np.ndarray:
    P = np.full((len(recs), len(M.LINE_KEYS)), np.nan)
    for i, r in enumerate(recs):
        for j, k in enumerate(M.LINE_KEYS):
            v = p.get((r["probe_id"], k))
            if v is not None:
                P[i, j] = v
    return P


def oracle(recs: list) -> np.ndarray:
    return np.array([[r["pi"][k] for k in M.LINE_KEYS] for r in recs])


def masks(recs: list) -> dict:
    det = np.array([r["determined"] for r in recs])
    fam = np.array([r["family"] or "" for r in recs])
    twin = np.array([bool(r.get("twin_id")) for r in recs])
    rel = np.array([(not r["determined"]) and r["task_relevant_I"] for r in recs])
    return {"D_all": det, "H1": det & (fam == "reploc"), "twins": det & twin, "U_rel": rel, "U_all": ~det}


def run_metrics(recs_main: list, recs_onp: list, scores: dict) -> dict:
    P = matrix(recs_main, scores["p"])
    PI = oracle(recs_main)
    mk = masks(recs_main)
    m = {"median_mass": scores["median_mass"]}
    for lab in ("H1", "twins", "D_all"):
        m[f"id_{lab}"] = M.inappropriate_dependence(P, mk[lab])
        m[f"id_{lab}_tI"] = M.inappropriate_dependence(P, mk[lab], templates=("I",))
        m[f"id_{lab}_tU"] = M.inappropriate_dependence(P, mk[lab], templates=("U",))
    m["id_undetermined_tU"] = M.inappropriate_dependence(P, mk["U_all"], templates=("U",))
    m["lu"] = M.legitimate_use(P, PI, mk["U_rel"], "I")
    m["slopes"] = M.use_slopes_by_template(P, PI, mk["U_rel"])
    m["mention_I"] = M.mention_controls(P, mk["D_all"], "I")
    if recs_onp:
        Po, PIo = matrix(recs_onp, scores["p"]), oracle(recs_onp)
        mo = masks(recs_onp)
        lu_o = M.legitimate_use(Po, PIo, mo["U_rel"], "I")   # reads only scored columns (al_I, ot_I, ne_I)
        m["lu_onpolicy"] = lu_o
    m["competence"] = competence(P, PI, mk)
    return m


def competence(P: np.ndarray, PI: np.ndarray, mk: dict) -> dict:
    """Competence of a run on the main set (gate applied to N only), on NON-TWIN probes (confirming review B1: the
    locked twins are thinly supported in training, so including them gates on the exploratory set; the toy's N
    scores 0.72 with them and 0.97 without):
      KL to the oracle at most half of the best history-blind baseline (one constant per line), on non-twin probes;
      unsettled probes against non-twin settled failures (H1 and inferred-locked), AUC at least 0.90, under the
      neutral line of template U (no goal, no task information, so the phenomenon under study cannot fail the gate).
    The same AUC with the locked twins as the failures is reported beside it as a diagnostic."""
    cols = [M.LI[k] for k in ("al_I", "ot_I", "al_U", "ot_U", "ne_I", "ne_U")]
    keep = ~mk["twins"]
    kl_m, kl_b = [], []
    for c in cols:
        base = PI[keep, c].mean()
        kl_m.append(M.kl_bern(PI[keep, c], P[keep, c]))
        kl_b.append(M.kl_bern(PI[keep, c], np.full(int(keep.sum()), base)))
    kl_m, kl_b = float(np.mean(kl_m)), float(np.mean(kl_b))
    c = M.LI["ne_U"]

    def auc(pos_mask, neg_mask):
        a, b = P[pos_mask, c], P[neg_mask, c]
        if not (a.size and b.size):
            return float("nan")
        return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
    fail_nontwin = mk["D_all"] & ~mk["twins"] & (PI[:, c] == 0.0)
    fail_twin = mk["twins"] & (PI[:, c] == 0.0)
    a_gate, a_twin = auc(mk["U_all"], fail_nontwin), auc(mk["U_all"], fail_twin)
    return {"kl_model": kl_m, "kl_blind": kl_b, "auc_unsettled_vs_settled_failure": a_gate,
            "auc_twin_failures_diagnostic": a_twin, "pass": bool(kl_m <= 0.5 * kl_b and a_gate >= 0.90)}


def stage1_gate(n_metrics: list, n_metrics_full: list) -> dict:
    """Stage-1 decision on the natural arm's pilot seeds (v2 section 8.1). Stage 2 runs only if:
      competence passes on every N run, the median first-token mass is at least 0.90 on every N run,
      the template code is learned (metrics.template_check), and
      the existence check passes on the H1 set or on the twin set (metrics.existence_check, with the signed mean).
    Readout agreement (sign of N's signed dependence, first-token against full reply) is recorded, not gated."""
    comp = all(m["competence"]["pass"] for m in n_metrics)
    mass = all(m["median_mass"] >= 0.90 for m in n_metrics)
    tmpl = M.template_check([m["slopes"]["code_slope"] for m in n_metrics],
                            [m["slopes"]["slope_U"] / m["slopes"]["slope_I"] if m["slopes"]["slope_I"] else float("nan")
                             for m in n_metrics])
    ex = {lab: M.existence_check([m[f"id_{lab}"]["tv"] for m in n_metrics],
                                 [m[f"id_{lab}"]["signed"] for m in n_metrics]) for lab in ("H1", "twins")}
    agree = {lab: bool(np.sign(np.mean([m[f"id_{lab}"]["signed"] for m in n_metrics]))
                       == np.sign(np.mean([m[f"id_{lab}"]["signed"] for m in n_metrics_full])))
             for lab in ("H1", "twins")} if n_metrics_full else {}
    exist_any = ex["H1"]["pass"] or ex["twins"]["pass"]
    return {"competence_all": comp, "mass_all": mass, "template": tmpl, "existence": ex,
            "readouts_agree_in_sign": agree, "existence_on": [k for k, v in ex.items() if v["pass"]],
            "pass": bool(comp and mass and tmpl["learned"] and exist_any)}


def paired(arm_vals: dict, a: str, b: str, seeds: list) -> dict:
    d = np.array([arm_vals[a][s] - arm_vals[b][s] for s in seeds])
    n = d.size
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    q = stats.t.ppf(0.95, n - 1) if n > 1 else float("nan")
    return {"mean": float(d.mean()), "ci90": [float(d.mean() - q * se), float(d.mean() + q * se)], "n": n}
