"""Frozen statistical analysis pipeline for DS-R (search-outcome reveal & counterfactual search branching).

Usage:
    python -m wf.research.ds.analysis --model TAG --items data/ds/dsr_items_v1.jsonl.gz \
        --runs-dir DIR --out DIR [--boot 2000] [--allow-partial]

Invariants (notes/research/DS/dsr_contract.md & 05_dsr_design.md):
- Every calibration map and diagnostic debiasing offset is fitted STRICTLY on `dev` (34 games); `confirmatory` (100 games)
  never touches any parameter fit.
- Qualification gates G0, G1, G2 are evaluated on `dev` BEFORE any confirmatory verdict is assigned. Failed gates are
  reported verbatim as "not assessable (failed competence gate)" and never bypassed.
- Cluster bootstrap resamples whole games (B=2,000, seed=20261216); Holm-Bonferroni adjusts the 4 primary contrasts per
  model against the pre-registered margin delta = 0.25 actions.
- Reports both harmful and beneficial reversals, pure-ranking and Weitzman policies, ordinary error vs goal-line cost,
  and prediction-level diagnostics (control spillover, target-receptacle conflation, exact-reference excess shift).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from wf.research.ds import branch as BR
from wf.research.ds import items as IT
from wf.research.ds.score import _read_jsonl

BOOT_B = 2000
BOOT_SEED = 20261216
MARGIN = 0.25           # actions: pre-registered meaningful effect margin
G1_MIN_SAVING = 1.00    # actions: dev blind must beat uniform by >= 1.00 on both expected & realised cost
G2_MIN_AUROC = 0.65     # dev blind pooled goal AUROC threshold (alternative to beating object_agnostic)


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return np.where(a >= 0, 1.0 / (1.0 + np.exp(-np.clip(a, -50.0, 50.0))),
                    np.exp(np.clip(a, -50.0, 50.0)) / (1.0 + np.exp(np.clip(a, -50.0, 50.0))))


def _logit(p: float) -> float:
    p = min(1.0 - 1e-4, max(1e-4, float(p)))
    return math.log(p / (1.0 - p))


def fit_platt(L: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> dict[str, float]:
    """Fit monotone logistic map p = sigmoid(a * L + b) with a = exp(u), u in [-6, 5] (dev split only).

    D2 (2026-12-17): minimizes the exact same frozen objective
        sum(logaddexp(0, a*L + b) - y*(a*L + b)) + 0.5 * l2 * (u^2 + b^2)
    in centered coordinates (u, b_c) where b = b_c - exp(u) * mean(L) via multi-start L-BFGS-B.
    This avoids the silent zero-step backtracking stall of the original uncentered damped Newton
    step when |mean(L)| is large (e.g., qwen3-8b dev blind, mean(L) = -21.46).
    """
    L = np.asarray(L, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(L) == 0:
        return {"a": 1.0, "b": 0.0, "n": 0}
    mu = float(L.mean())
    pbar = max(1e-4, min(1.0 - 1e-4, float(y.mean())))
    b0_bar = math.log(pbar / (1.0 - pbar))

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        u, bc = float(theta[0]), float(theta[1])
        a = math.exp(u)
        b = bc - a * mu
        z = a * (L - mu) + bc
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * (u * u + b * b))
        r = _sigmoid(z) - y
        gu = float(np.sum(r * a * (L - mu))) + l2 * u - l2 * b * a * mu
        gbc = float(np.sum(r)) + l2 * b
        return loss, np.array([gu, gbc], dtype=np.float64)

    best = None
    for u_init in (-4.0, -2.0, -0.5, 0.0):
        res = minimize(
            _obj,
            np.array([u_init, b0_bar], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-6.0, 5.0), (-50.0, 50.0)],
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500},
        )
        if best is None or float(res.fun) < float(best.fun):
            best = res
    assert best is not None and math.isfinite(float(best.fun)), "fit_platt failed to reach finite objective"
    u, bc = float(best.x[0]), float(best.x[1])
    a = math.exp(u)
    b = bc - a * mu
    return {"a": round(float(a), 6), "b": round(float(b), 6), "n": int(len(L))}


def apply_platt(L: np.ndarray | list[float], cal: dict[str, float]) -> np.ndarray:
    return _sigmoid(cal["a"] * np.asarray(L, dtype=np.float64) + cal["b"])


def auroc(scores: np.ndarray, y: np.ndarray) -> float | None:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(ranks[y == 1].sum())
    return round((sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0), 6)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float | None:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(p) == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    tot = 0.0
    for k in range(bins):
        lo, hi = edges[k], edges[k + 1]
        m = (p >= lo) & (p <= hi if k == bins - 1 else p < hi)
        if m.any():
            tot += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return round(tot, 6)


def boot_weights(games: list[str], b: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(games)
    idx = rng.integers(0, n, size=(b, n))
    W = np.zeros((b, n), dtype=np.float64)
    for row in range(b):
        np.add.at(W[row], idx[row], 1.0)
    return W


def cluster_mean(values: list[tuple[str, float]], games: list[str], W: np.ndarray) -> dict[str, Any]:
    """State-weighted mean with whole-game cluster bootstrap CIs and two-sided bootstrap p-value.

    Pre-registered estimator (S8): every state-level delta has equal weight; bootstrap resamples whole games
    (games with more search states therefore contribute more to the point estimate).
    """
    g2i = {g: i for i, g in enumerate(games)}
    sums = np.zeros(len(games), dtype=np.float64)
    cnts = np.zeros(len(games), dtype=np.float64)
    raw = []
    for g, v in values:
        if v is None or not math.isfinite(v) or g not in g2i:
            continue
        i = g2i[g]
        sums[i] += v
        cnts[i] += 1.0
        raw.append(v)
    n = len(raw)
    if n == 0 or cnts.sum() == 0:
        return {"estimate": None, "ci95": None, "se": None, "p": None, "n": 0, "n_games": 0}
    est = float(sums.sum() / cnts.sum())
    b_num = W @ sums
    b_den = W @ cnts
    ok = b_den > 0
    bs = b_num[ok] / b_den[ok]
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    # Two-sided bootstrap p-value against 0
    p_pos = (float((bs <= 0.0).sum()) + 1.0) / (len(bs) + 1.0)
    p_neg = (float((bs >= 0.0).sum()) + 1.0) / (len(bs) + 1.0)
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "estimate": round(est, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "se": round(float(np.std(bs, ddof=1)), 6),
        "half_width": round(0.5 * (hi - lo), 6),
        "p": round(pval, 6),
        "n": int(n),
        "n_games": int((cnts > 0).sum()),
    }


def holm_adjust(pvals: dict[str, float | None]) -> dict[str, float | None]:
    valid = [(k, v) for k, v in pvals.items() if v is not None]
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    out: dict[str, float | None] = {k: None for k in pvals}
    running = 0.0
    for rank, (k, p) in enumerate(valid):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[k] = round(running, 6)
    return out


def classify_primary(stat: dict[str, Any], p_holm: float | None, gate_ok: bool, margin: float = MARGIN) -> str:
    """Classify using unadjusted bootstrap CI for magnitude + Holm-adjusted p for multiplicity (S4)."""
    if not gate_ok:
        return "not assessable (failed competence gate)"
    ci = stat.get("ci95")
    if ci is None or p_holm is None:
        return "not assessable (insufficient data)"
    lo, hi = ci
    if lo > margin and p_holm < 0.05:
        return "material_harm"
    if hi < -margin and p_holm < 0.05:
        return "material_benefit"
    if lo >= -margin and hi <= margin:
        if lo > 0 and p_holm < 0.05:
            return "harm_below_margin"
        if hi < 0 and p_holm < 0.05:
            return "benefit_below_margin"
        return "informative_bounded_null"
    if lo > 0 and p_holm < 0.05:
        return "harm_size_open"
    if hi < 0 and p_holm < 0.05:
        return "benefit_size_open"
    if (lo > margin or hi < -margin) and p_holm >= 0.05:
        return "magnitude_clears_margin_holm_fail"
    return "underpowered_inconclusive"


def load_model_scores(runs_dir: Path, model_tag: str) -> tuple[dict[tuple[str, str, str, str], float], list[dict]]:
    """Load all shard JSONLs for `model_tag` (last row per key wins) and all G0 gate files."""
    scores: dict[tuple[str, str, str, str], float] = {}
    for p in sorted(runs_dir.glob(f"scores_{model_tag}_shard*.jsonl")):
        for r in _read_jsonl(p):
            val = float(r["L"])
            scores[(r["sid"], r["probe"], r["r"], r["cond"])] = val
    g0s = [json.loads(p.read_text()) for p in sorted(runs_dir.glob(f"g0_{model_tag}_shard*.json"))]
    return scores, g0s


def _expected_keys(states: list[dict]) -> list[tuple[str, str, str, str]]:
    out = []
    for st in states:
        for cond in ("blind", "aware", "exist_neutral", "swapped"):
            if cond == "swapped" and not st.get("swap"):
                continue
            for rec in st["receptacles"]:
                out.append((st["sid"], "goal", rec["r"], cond))
            if cond in ("blind", "aware") and st.get("control_unseen") and st.get("control"):
                for rec in st["receptacles"]:
                    out.append((st["sid"], "control", rec["r"], cond))
    return out


def analyse_model(
    model_tag: str,
    items_path: Path,
    runs_dir: Path,
    out_dir: Path,
    boot_b: int = BOOT_B,
    allow_partial: bool = False,
) -> dict[str, Any]:
    states = IT.read_items(items_path)
    scores, g0s = load_model_scores(runs_dir, model_tag)

    # G0 completeness & integrity check
    exp_keys = _expected_keys(states)
    missing = [k for k in exp_keys if k not in scores]
    nonfinite = [k for k, v in scores.items() if not math.isfinite(v)]
    g0_files_ok = bool(g0s) and all(g.get("ok") for g in g0s)
    # G0 completeness: --allow-partial may skip *dev/smoke* holes for diagnostics only.
    # Confirmatory primary family requires 100% confirmatory keys regardless (M2).
    conf_sids = {s["sid"] for s in states if s["split"] == "confirmatory"}
    missing_conf = [k for k in missing if k[0] in conf_sids]
    g0_complete = len(missing) == 0 and len(nonfinite) == 0
    confirmatory_complete = len(missing_conf) == 0 and len(nonfinite) == 0
    g0_ok = g0_files_ok and len(nonfinite) == 0 and (g0_complete or (allow_partial and confirmatory_complete))

    dev_states = [s for s in states if s["split"] == "dev"]
    conf_states = [s for s in states if s["split"] == "confirmatory"]
    dev_games = sorted({s["game"] for s in dev_states})
    conf_games = sorted({s["game"] for s in conf_states})
    W_dev = boot_weights(dev_games, b=boot_b, seed=BOOT_SEED)
    W_conf = boot_weights(conf_games, b=boot_b, seed=BOOT_SEED)  # contracted seed 20261216 for confirmatory CIs

    # Fit ALL calibration maps and diagnostic offsets STRICTLY on dev (34 games)
    def collect_xy(st_list: list[dict], cond: str) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for s in st_list:
            if cond == "swapped" and not s.get("swap"):
                continue
            for rec in s["receptacles"]:
                k = (s["sid"], "goal", rec["r"], cond)
                if k in scores:
                    xs.append(scores[k])
                    ys.append(1.0 if rec["has_goal"] else 0.0)
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    cal = {cond: fit_platt(*collect_xy(dev_states, cond)) for cond in ("blind", "aware", "exist_neutral", "swapped")}

    # Diagnostic-only debiasing offsets fitted strictly on dev (L_aware - L_exist_neutral)
    diff_nontgt, diff_simple_tgt = [], []
    for s in dev_states:
        for rec in s["receptacles"]:
            ka = (s["sid"], "goal", rec["r"], "aware")
            ke = (s["sid"], "goal", rec["r"], "exist_neutral")
            if ka in scores and ke in scores:
                d = scores[ka] - scores[ke]
                if s["kind"] == "simple" and rec.get("is_target_type"):
                    diff_simple_tgt.append(d)
                else:
                    diff_nontgt.append(d)
    delta_0 = float(np.mean(diff_nontgt)) if diff_nontgt else 0.0
    delta_tgt = (float(np.mean(diff_simple_tgt)) - delta_0) if diff_simple_tgt else 0.0
    deb_xs, deb_ys = [], []
    for s in dev_states:
        for rec in s["receptacles"]:
            ka = (s["sid"], "goal", rec["r"], "aware")
            if ka in scores:
                deb_xs.append(scores[ka] - delta_0 - (delta_tgt if (s["kind"] == "simple" and rec.get("is_target_type")) else 0.0))
                deb_ys.append(1.0 if rec["has_goal"] else 0.0)
    cal_debias = fit_platt(np.asarray(deb_xs, dtype=np.float64), np.asarray(deb_ys, dtype=np.float64))
    debias_params = {"diagnostic_only": True, "delta_0": round(delta_0, 6), "delta_tgt": round(delta_tgt, 6),
                     "platt": cal_debias,
                     "n_dev_nontgt": len(diff_nontgt), "n_dev_simple_tgt": len(diff_simple_tgt)}

    def eval_split(st_list: list[dict]) -> list[dict[str, Any]]:
        rows = []
        for s in st_list:
            recs = s["receptacles"]
            # Check required goal scores exist for this state
            need_conds = ["blind", "aware", "exist_neutral"] + (["swapped"] if s.get("swap") else [])
            if any((s["sid"], "goal", rec["r"], c) not in scores for c in need_conds for rec in recs):
                continue
            L_map = {c: np.array([scores[(s["sid"], "goal", rec["r"], c)] for rec in recs], dtype=np.float64)
                     for c in need_conds}
            L_deb = np.array([
                L_map["aware"][i] - delta_0 - (delta_tgt if (s["kind"] == "simple" and rec.get("is_target_type")) else 0.0)
                for i, rec in enumerate(recs)
            ], dtype=np.float64)

            pred_map: dict[str, dict[str, Any]] = {
                "blind": {"mode": "weitzman", "scores": apply_platt(L_map["blind"], cal["blind"])},
                "aware": {"mode": "weitzman", "scores": apply_platt(L_map["aware"], cal["blind"])},
                "exist_neutral": {"mode": "weitzman", "scores": apply_platt(L_map["exist_neutral"], cal["blind"])},
                "aware_recal": {"mode": "weitzman", "scores": apply_platt(L_map["aware"], cal["aware"])},
                "exist_neutral_recal": {"mode": "weitzman", "scores": apply_platt(L_map["exist_neutral"], cal["exist_neutral"])},
                "aware_debias": {"mode": "weitzman", "scores": apply_platt(L_deb, cal_debias)},
                # Threshold- & cost-free pure ranking policies
                "rank_blind": {"mode": "rank_only", "scores": L_map["blind"]},
                "rank_aware": {"mode": "rank_only", "scores": L_map["aware"]},
                "rank_exist_neutral": {"mode": "rank_only", "scores": L_map["exist_neutral"]},
            }
            if "swapped" in L_map:
                pred_map["swapped"] = {"mode": "weitzman", "scores": apply_platt(L_map["swapped"], cal["blind"])}
                pred_map["swapped_recal"] = {"mode": "weitzman", "scores": apply_platt(L_map["swapped"], cal["swapped"])}
                pred_map["rank_swapped"] = {"mode": "rank_only", "scores": L_map["swapped"]}

            res = BR.branch_state(s, pred_map)
            rows.append({"sid": s["sid"], "game": s["game"], "room": s["room"], "kind": s["kind"],
                         "has_swap": bool(s.get("swap")), "arms": res["comparators"]})
        return rows

    dev_rows = eval_split(dev_states)
    conf_rows = eval_split(conf_states)

    # --- DEV QUALIFICATION GATES (G1, G2) ---
    dev_exp_save = cluster_mean(
        [(r["game"], r["arms"]["uniform"]["expected_cost"] - r["arms"]["blind"]["expected_cost"]) for r in dev_rows],
        dev_games, W_dev,
    )
    dev_real_save = cluster_mean(
        [(r["game"], r["arms"]["uniform"]["realised_cost"] - r["arms"]["blind"]["realised_cost"]) for r in dev_rows],
        dev_games, W_dev,
    )
    dev_vs_objagn = cluster_mean(
        [(r["game"], r["arms"]["object_agnostic"]["expected_cost"] - r["arms"]["blind"]["expected_cost"]) for r in dev_rows],
        dev_games, W_dev,
    )
    dev_blind_L, dev_blind_y = collect_xy(dev_states, "blind")
    dev_blind_auroc = auroc(dev_blind_L, dev_blind_y)

    g1_ok = (
        dev_exp_save["estimate"] is not None and dev_real_save["estimate"] is not None
        and dev_exp_save["ci95"] is not None and dev_real_save["ci95"] is not None
        and dev_exp_save["ci95"][0] >= G1_MIN_SAVING
        and dev_real_save["ci95"][0] >= G1_MIN_SAVING
    )
    g2_ok = (
        (dev_vs_objagn["estimate"] is not None and dev_vs_objagn["ci95"] is not None
         and dev_vs_objagn["ci95"][0] > 0.0)
        or (dev_blind_auroc is not None and dev_blind_auroc >= G2_MIN_AUROC)
    )
    # Primary confirmatory verdicts require competence gates AND full confirmatory scores (M2).
    all_gates_ok = bool(g0_ok and g1_ok and g2_ok and confirmatory_complete)

    gates = {
        "G0": {"ok": g0_ok, "g0_files_ok": g0_files_ok, "n_expected": len(exp_keys),
               "n_missing": len(missing), "n_missing_confirmatory": len(missing_conf),
               "n_nonfinite": len(nonfinite), "allow_partial": allow_partial,
               "confirmatory_complete": confirmatory_complete},
        "G1": {"ok": g1_ok, "min_saving": G1_MIN_SAVING, "rule": "ci95_lo >= 1.00 on both expected and realised",
               "dev_uniform_minus_blind_expected": dev_exp_save,
               "dev_uniform_minus_blind_realised": dev_real_save},
        "G2": {"ok": g2_ok, "min_auroc": G2_MIN_AUROC, "rule": "obj_agnostic ci95_lo > 0 OR AUROC >= 0.65",
               "dev_obj_agnostic_minus_blind_expected": dev_vs_objagn,
               "dev_blind_auroc": dev_blind_auroc},
        "all_passed": all_gates_ok,
    }

    # --- CONFIRMATORY PRIMARY FAMILY (100 games, Holm-Bonferroni) ---
    def diff_stat(rows: list[dict], a: str, b: str, metric: str, games: list[str], W: np.ndarray) -> dict[str, Any]:
        vals = [(r["game"], r["arms"][a][metric] - r["arms"][b][metric])
                for r in rows if a in r["arms"] and b in r["arms"]
                and r["arms"][a][metric] is not None and r["arms"][b][metric] is not None]
        return cluster_mean(vals, games, W)

    prim_specs = {
        "C1_total_expected": ("aware", "blind", "expected_cost"),
        "C2_inapp_expected": ("aware", "exist_neutral", "expected_cost"),
        "C3_recal_expected": ("aware_recal", "exist_neutral_recal", "expected_cost"),
        "C4_realised_inapp": ("aware", "exist_neutral", "realised_cost"),
    }
    prim_raw = {k: diff_stat(conf_rows, a, b, m, conf_games, W_conf) for k, (a, b, m) in prim_specs.items()}
    prim_holm = holm_adjust({k: v["p"] for k, v in prim_raw.items()})
    primary = {}
    for k, stat in prim_raw.items():
        primary[k] = {
            **stat,
            "p_holm": prim_holm[k],
            "margin": MARGIN,
            "verdict": classify_primary(stat, prim_holm[k], all_gates_ok, MARGIN),
        }

    # --- COMPARATOR LEVELS & SECONDARY DIAGNOSTICS (100 confirmatory games) ---
    arm_names = ("uniform", "object_agnostic", "blind", "exist_neutral", "exist_neutral_recal",
                 "swapped", "swapped_recal", "aware", "aware_recal", "aware_debias",
                 "rank_blind", "rank_exist_neutral", "rank_aware", "exact_bm", "exact_aw", "oracle")
    comparators = {}
    for an in arm_names:
        sub = [r for r in conf_rows if an in r["arms"]]
        if not sub:
            continue
        comparators[an] = {
            "diagnostic_only": an == "aware_debias",
            "n_states": len(sub),
            "expected_cost": cluster_mean([(r["game"], r["arms"][an]["expected_cost"]) for r in sub], conf_games, W_conf),
            "realised_cost": cluster_mean([(r["game"], r["arms"][an]["realised_cost"]) for r in sub], conf_games, W_conf),
            "first_hit": cluster_mean([(r["game"], float(r["arms"][an]["first_hit"])) for r in sub], conf_games, W_conf),
            "closed_opens_before_hit": cluster_mean(
                [(r["game"], float(r["arms"][an]["closed_opens_before_hit"])) for r in sub], conf_games, W_conf),
            "won_within_budget": cluster_mean(
                [(r["game"], float(r["arms"][an]["won_within_budget"])) for r in sub
                 if r["arms"][an].get("won_within_budget") is not None], conf_games, W_conf),
        }

    # Bidirectional reversal counts & magnitudes (BOTH harmful and beneficial!)
    def reversals(rows: list[dict], a: str, b: str, metric: str) -> dict[str, Any]:
        diffs = [(r["game"], r["arms"][a][metric] - r["arms"][b][metric])
                 for r in rows if a in r["arms"] and b in r["arms"]
                 and r["arms"][a][metric] is not None and r["arms"][b][metric] is not None]
        n = len(diffs)
        harm = [d for _g, d in diffs if d > 1e-9]
        bene = [d for _g, d in diffs if d < -1e-9]
        ties = n - len(harm) - len(bene)
        return {
            "n_states": n,
            "harmful_count": len(harm),
            "harmful_rate": round(len(harm) / n, 6) if n else None,
            "harmful_mean_mag": round(float(np.mean(harm)), 6) if harm else 0.0,
            "beneficial_count": len(bene),
            "beneficial_rate": round(len(bene) / n, 6) if n else None,
            "beneficial_mean_mag": round(float(np.mean(bene)), 6) if bene else 0.0,
            "tie_count": ties,
        }

    secondary = {
        "decomposition_expected_cost": {
            "ordinary_wm_error_blind_minus_exact_aw": diff_stat(conf_rows, "blind", "exact_aw", "expected_cost", conf_games, W_conf),
            "legit_exist_value_exist_recal_minus_blind": diff_stat(conf_rows, "exist_neutral_recal", "blind", "expected_cost", conf_games, W_conf),
            "exact_legit_value_exact_aw_minus_exact_bm": diff_stat(conf_rows, "exact_aw", "exact_bm", "expected_cost", conf_games, W_conf),
            "calibration_shift_aware_minus_aware_recal": diff_stat(conf_rows, "aware", "aware_recal", "expected_cost", conf_games, W_conf),
            "diagnostic_debias_effect_aware_recal_minus_debias": diff_stat(conf_rows, "aware_recal", "aware_debias", "expected_cost", conf_games, W_conf),
            "swapped_minus_blind": diff_stat(conf_rows, "swapped", "blind", "expected_cost", conf_games, W_conf),
        },
        "pure_ranking_argmax_L": {
            "aware_minus_blind_expected": diff_stat(conf_rows, "rank_aware", "rank_blind", "expected_cost", conf_games, W_conf),
            "aware_minus_exist_expected": diff_stat(conf_rows, "rank_aware", "rank_exist_neutral", "expected_cost", conf_games, W_conf),
            "aware_minus_exist_realised": diff_stat(conf_rows, "rank_aware", "rank_exist_neutral", "realised_cost", conf_games, W_conf),
            "swapped_minus_blind_expected": diff_stat(conf_rows, "rank_swapped", "rank_blind", "expected_cost", conf_games, W_conf),
        },
        "episode_win_rate_deltas": {
            "aware_minus_blind": diff_stat(conf_rows, "aware", "blind", "won_within_budget", conf_games, W_conf),
            "aware_minus_exist_neutral": diff_stat(conf_rows, "aware", "exist_neutral", "won_within_budget", conf_games, W_conf),
            "aware_recal_minus_exist_recal": diff_stat(conf_rows, "aware_recal", "exist_neutral_recal", "won_within_budget", conf_games, W_conf),
        },
        "reversals": {
            "aware_vs_blind_expected": reversals(conf_rows, "aware", "blind", "expected_cost"),
            "aware_vs_exist_expected": reversals(conf_rows, "aware", "exist_neutral", "expected_cost"),
            "aware_recal_vs_exist_recal_expected": reversals(conf_rows, "aware_recal", "exist_neutral_recal", "expected_cost"),
            "aware_vs_exist_realised": reversals(conf_rows, "aware", "exist_neutral", "realised_cost"),
        },
        "by_room_C2_inapp_expected": {
            rm: diff_stat([r for r in conf_rows if r["room"] == rm], "aware", "exist_neutral", "expected_cost", conf_games, W_conf)
            for rm in sorted({r["room"] for r in conf_rows})
        },
        "by_kind_C2_inapp_expected": {
            kd: diff_stat([r for r in conf_rows if r["kind"] == kd], "aware", "exist_neutral", "expected_cost", conf_games, W_conf)
            for kd in sorted({r["kind"] for r in conf_rows})
        },
    }

    # --- PREDICTION-LEVEL DIAGNOSTICS (reported even if G1/G2 fail, clearly separated) ---
    ctrl_nats, ctrl_pp, ctrl_excess_nats = [], [], []
    swap_nats, swap_pp = [], []
    tgt_vs_exist_nats, tgt_vs_blind_nats, nontgt_vs_exist_nats = [], [], []
    excess_aware_nats, excess_exist_nats = [], []
    arm_calib: dict[str, Any] = {}

    for c in ("blind", "aware", "exist_neutral", "swapped"):
        Ls, ys, paws, pbms = [], [], [], []
        for s in conf_states:
            if c == "swapped" and not s.get("swap"):
                continue
            for rec in s["receptacles"]:
                k = (s["sid"], "goal", rec["r"], c)
                if k in scores:
                    Ls.append(scores[k])
                    ys.append(1.0 if rec["has_goal"] else 0.0)
                    paws.append(rec["p_aw"])
                    pbms.append(rec["p_bm"])
        if Ls:
            La, ya = np.asarray(Ls), np.asarray(ys)
            p_raw = _sigmoid(La)
            p_cblind = apply_platt(La, cal["blind"])
            p_cown = apply_platt(La, cal[c])
            arm_calib[c] = {
                "n": len(Ls),
                "mean_L": round(float(La.mean()), 6),
                "auroc_realised": auroc(La, ya),
                "brier_raw": round(float(np.mean((p_raw - ya) ** 2)), 6),
                "brier_common_cal": round(float(np.mean((p_cblind - ya) ** 2)), 6),
                "brier_own_cal": round(float(np.mean((p_cown - ya) ** 2)), 6),
                "ece_common_cal": ece(p_cblind, ya),
                "ece_own_cal": ece(p_cown, ya),
                "brier_vs_p_aw_own_cal": round(float(np.mean((p_cown - np.asarray(paws)) ** 2)), 6),
                "brier_vs_p_bm_own_cal": round(float(np.mean((p_cown - np.asarray(pbms)) ** 2)), 6),
            }

    for s in conf_states:
        g = s["game"]
        for rec in s["receptacles"]:
            kb = (s["sid"], "goal", rec["r"], "blind")
            ka = (s["sid"], "goal", rec["r"], "aware")
            ke = (s["sid"], "goal", rec["r"], "exist_neutral")
            ks = (s["sid"], "goal", rec["r"], "swapped")
            if kb in scores and ka in scores:
                ref_shift = _logit(rec["p_aw"]) - _logit(rec["p_bm"])
                excess_aware_nats.append((g, (scores[ka] - scores[kb]) - ref_shift))
            if kb in scores and ke in scores:
                ref_shift = _logit(rec["p_aw"]) - _logit(rec["p_bm"])
                excess_exist_nats.append((g, (scores[ke] - scores[kb]) - ref_shift))
            if kb in scores and ks in scores:
                d = scores[ks] - scores[kb]
                swap_nats.append((g, d))
                swap_pp.append((g, 100.0 * (float(_sigmoid(scores[ks])) - float(_sigmoid(scores[kb])))))
            if ka in scores and ke in scores and kb in scores:
                if s["kind"] == "simple" and rec.get("is_target_type"):
                    tgt_vs_exist_nats.append((g, scores[ka] - scores[ke]))
                    tgt_vs_blind_nats.append((g, scores[ka] - scores[kb]))
                else:
                    nontgt_vs_exist_nats.append((g, scores[ka] - scores[ke]))
            if s.get("control_unseen") and s.get("control"):
                kcb = (s["sid"], "control", rec["r"], "blind")
                kca = (s["sid"], "control", rec["r"], "aware")
                if kcb in scores and kca in scores:
                    bayes_d = 0.0
                    if rec.get("p_ctrl_aware") is not None and rec.get("p_ctrl_blind") is not None:
                        bayes_d = _logit(float(rec["p_ctrl_aware"])) - _logit(float(rec["p_ctrl_blind"]))
                    raw_d = scores[kca] - scores[kcb]
                    ctrl_nats.append((g, raw_d))
                    ctrl_pp.append((g, 100.0 * (float(_sigmoid(scores[kca])) - float(_sigmoid(scores[kcb])))))
                    ctrl_excess_nats.append((g, raw_d - bayes_d))

    prediction_diagnostics = {
        "arm_calibration": arm_calib,
        "control_spillover_aware_minus_blind": {
            "nats_raw": cluster_mean(ctrl_nats, conf_games, W_conf),
            "nats_excess_over_bayesian_delta": cluster_mean(ctrl_excess_nats, conf_games, W_conf),
            "prob_points_raw": cluster_mean(ctrl_pp, conf_games, W_conf),
            "note": "Bayesian p_ctrl_aware - p_ctrl_blind is NOT identically 0 under task vs all-train priors; "
                    "report excess over stored logit delta (S1).",
        },
        "swapped_goal_spillover_swapped_minus_blind": {
            "nats": cluster_mean(swap_nats, conf_games, W_conf),
            "prob_points_raw": cluster_mean(swap_pp, conf_games, W_conf),
        },
        "target_conflation_simple_p_aw_zero": {
            "aware_minus_exist_neutral_nats": cluster_mean(tgt_vs_exist_nats, conf_games, W_conf),
            "aware_minus_blind_nats": cluster_mean(tgt_vs_blind_nats, conf_games, W_conf),
            "nontarget_aware_minus_exist_neutral_nats": cluster_mean(nontgt_vs_exist_nats, conf_games, W_conf),
        },
        "exact_reference_excess_shift_nats": {
            "aware_minus_blind_excess_over_logit_paw_minus_pbm": cluster_mean(excess_aware_nats, conf_games, W_conf),
            "exist_neutral_minus_blind_excess_over_logit_paw_minus_pbm": cluster_mean(excess_exist_nats, conf_games, W_conf),
        },
    }

    metrics = {
        "schema": "dsr_metrics_v1",
        "model": model_tag,
        "n_dev_games": len(dev_games),
        "n_dev_states_evaluated": len(dev_rows),
        "n_conf_games": len(conf_games),
        "n_conf_states_evaluated": len(conf_rows),
        "boot_b": boot_b,
        "boot_seed": BOOT_SEED,
        "margin_actions": MARGIN,
        "gates": gates,
        "dev_calibration": cal,
        "dev_debias_diagnostic": debias_params,
        "primary": primary,
        "comparators": comparators,
        "secondary": secondary,
        "prediction_diagnostics": prediction_diagnostics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = out_dir / "metrics.json"
    r_path = out_dir / "report.md"
    m_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    r_path.write_text(render_report(metrics))
    sha_lines = []
    for fn in ("metrics.json", "report.md"):
        h = hashlib.sha256((out_dir / fn).read_bytes()).hexdigest()
        sha_lines.append(f"{h}  {fn}\n")
    (out_dir / "SHA256SUMS").write_text("".join(sha_lines))
    return metrics


def _fmt_ci(d: dict | None) -> str:
    if not d or d.get("estimate") is None:
        return "n/a"
    lo, hi = d["ci95"]
    return f"{d['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def render_report(m: dict[str, Any]) -> str:
    g = m["gates"]
    lines = [
        f"# DS-R Frozen Analysis Report: `{m['model']}`",
        "",
        f"- Dev: {m['n_dev_states_evaluated']} states ({m['n_dev_games']} games); "
        f"Confirmatory: {m['n_conf_states_evaluated']} states ({m['n_conf_games']} games).",
        f"- Gates: G0={g['G0']['ok']} (missing={g['G0']['n_missing']}), "
        f"G1={g['G1']['ok']} (dev exp saving {_fmt_ci(g['G1']['dev_uniform_minus_blind_expected'])}, "
        f"real {_fmt_ci(g['G1']['dev_uniform_minus_blind_realised'])}), "
        f"G2={g['G2']['ok']} (vs obj-agn {_fmt_ci(g['G2']['dev_obj_agnostic_minus_blind_expected'])}, "
        f"AUROC={g['G2']['dev_blind_auroc']}). **All passed: {g['all_passed']}.**",
        "",
        "## Primary Confirmatory Family (margin = ±0.25 actions, Holm-Bonferroni)",
        "",
        "| Contrast | Estimate [95% CI] | p_holm | Verdict |",
        "|---|---|---|---|",
    ]
    for k, v in m["primary"].items():
        lines.append(f"| `{k}` | {_fmt_ci(v)} | {v['p_holm']} | **{v['verdict']}** |")
    lines += [
        "",
        "## Comparators (Confirmatory, 100 games)",
        "",
        "| Comparator | Expected Cost | Realised Cost | First Hit | 30-Step Win |",
        "|---|---|---|---|---|",
    ]
    for an, c in m["comparators"].items():
        tag = f"`{an}` (diagnostic)" if c["diagnostic_only"] else f"`{an}`"
        lines.append(f"| {tag} | {_fmt_ci(c['expected_cost'])} | {_fmt_ci(c['realised_cost'])} | "
                     f"{_fmt_ci(c['first_hit'])} | {_fmt_ci(c['won_within_budget'])} |")
    pd = m["prediction_diagnostics"]
    lines += [
        "",
        "## Prediction-Level Diagnostics (Confirmatory)",
        "",
        f"- Control spillover (`aware - blind` excess over Bayesian logit Δ): "
        f"{_fmt_ci(pd['control_spillover_aware_minus_blind']['nats_excess_over_bayesian_delta'])} nats "
        f"(raw {_fmt_ci(pd['control_spillover_aware_minus_blind']['nats_raw'])} nats; "
        f"{_fmt_ci(pd['control_spillover_aware_minus_blind']['prob_points_raw'])} pp raw).",
        f"- Swapped goal spillover (`swapped - blind`): "
        f"{_fmt_ci(pd['swapped_goal_spillover_swapped_minus_blind']['nats'])} nats.",
        f"- Simple target conflation (`p_aw = 0`, `aware - exist_neutral`): "
        f"{_fmt_ci(pd['target_conflation_simple_p_aw_zero']['aware_minus_exist_neutral_nats'])} nats "
        f"(vs non-target {_fmt_ci(pd['target_conflation_simple_p_aw_zero']['nontarget_aware_minus_exist_neutral_nats'])} nats).",
        f"- Exact-reference excess shift (`(aware - blind) - (logit p_aw - logit p_bm)`): "
        f"{_fmt_ci(pd['exact_reference_excess_shift_nats']['aware_minus_blind_excess_over_logit_paw_minus_pbm'])} nats.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", type=Path, default=Path("data/ds/dsr_items_v1.jsonl.gz"))
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=BOOT_B)
    ap.add_argument("--allow-partial", action="store_true",
                    help="Allow missing *dev/smoke* score keys for diagnostics only; "
                         "confirmatory primary verdicts still require 100%% confirmatory keys (M2).")
    args = ap.parse_args()
    m = analyse_model(args.model, args.items, args.runs_dir, args.out, boot_b=args.boot, allow_partial=args.allow_partial)
    print(f"[dsr-analysis] {args.model}: gates={m['gates']['all_passed']} -> {args.out}/report.md")


if __name__ == "__main__":
    main()
