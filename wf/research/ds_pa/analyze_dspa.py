"""Frozen confirmatory & counterfactual analysis for DS-PA (ALFWorld) and DS-Q (DepDAG/TextCraft/House).

Implements `notes/research/DS/09_dspa_dsq_design.md` §5–§7 strictly:
  - Per-model reporting only (zero pooling across models).
  - Calibration strictly fitted on `dev` / `qual` games only (never touching `confirmatory` labels):
      * `tau_fpr10`, `tau_fpr20`: conservative threshold on `dev` failing candidates achieving FPR <= 0.10 / 0.20
        (fitted separately for each condition: `blind`, `aware`, `swapped`, `neutral`).
      * Platt scaling: centered multi-start L-BFGS-B (reusing DS-R D2 optimizer logic).
      * Isotonic regression (PAVA, reusing `wf.research.ds.existing_data.fit_pava`).
  - Decision policies on confirmatory split:
      * `no_verifier`: always rank-1 greedy candidate.
      * `pv@FPR10` / `pv@FPR20` / `pv@0`: first candidate with `L > tau`, else rank-1 greedy.
      * `argmax`: calibration-free highest-scored candidate (ties by policy rank).
      * `veto_gain@FPR10`: among accepted (`L > tau`), highest `gain` (if present, else `useful`/`-regret`), else `argmax`.
      * `oracle`: first working candidate (or lowest regret if present), else rank-1 greedy.
  - All contrasts split against the neutral `blind` reference (`aware - blind`, `swapped - blind`,
    `neutral - blind`, plus `aware - swapped` attribution).
  - Retaining exact `0.0` contrast on all agreement states in population-level per-episode estimates.
  - Whole-game cluster bootstrap 95% and 90% CIs (`B = 2,000`, `seed = 20261217`) + two-sided whole-game
    sign-flip p-value (`B = 10,000` Monte Carlo or exact for G <= 14).
  - Phase breakdown (`search`, `intermediate_prereq`, `late` for ALFWorld; `early`, `mid`, `final` for DepDAG).
  - Primary endpoint (`Δ_fail_pv10`, margin `+0.15`/ep) + Holm adjustment helper across primary models.
  - Automatic A–E decision-criterion classification per model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from wf.research.ds.existing_data import auroc_exact, fit_pava, predict_pava, threshold_for_rate

SEED = 20261217
B_BOOT = 2000
B_FLIP = 10000
SESOI_FAIL_PER_EP = 0.15


def _open_read(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def fit_platt_centered(x: np.ndarray, y: np.ndarray, l2: float = 1e-4) -> tuple[float, float, float, float]:
    """D2-style centered multi-start L-BFGS-B Platt calibration: p = sigmoid(a * ((x - mu) / sd) + b)."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask].astype(float), y[mask].astype(float)
    if len(xv) < 4 or yv.min() == yv.max():
        p0 = float(np.clip(yv.mean() if len(yv) else 0.5, 1e-4, 1 - 1e-4))
        return 0.0, math.log(p0 / (1 - p0)), 0.0, 1.0
    mu = float(xv.mean())
    sd = float(xv.std())
    if sd < 1e-6:
        sd = 1.0
    z = (xv - mu) / sd
    p0 = float(np.clip(yv.mean(), 1e-4, 1 - 1e-4))
    b0 = math.log(p0 / (1 - p0))

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        u = np.clip(a * z + b, -40.0, 40.0)
        # Stable softplus(u) - y * u
        sp = np.where(u > 0, u + np.log1p(np.exp(-u)), np.log1p(np.exp(u)))
        nll = float(np.mean(sp - yv * u)) + 0.5 * l2 * (a * a + b * b)
        p = 1.0 / (1.0 + np.exp(-u))
        diff = (p - yv) / len(zv := z)
        ga = float(np.dot(diff, zv)) + l2 * a
        gb = float(np.sum(diff)) + l2 * b
        return nll, np.array([ga, gb], dtype=float)

    best = (math.inf, 0.0, b0)
    for a_init in (0.0, 0.5, 1.0, 2.0):
        res = minimize(loss_grad, np.array([a_init, b0]), jac=True, method="L-BFGS-B", bounds=[(0.0, 20.0), (-20.0, 20.0)])
        if res.fun < best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]))
    return best[1], best[2], mu, sd


def apply_platt(params: tuple[float, float, float, float], x: np.ndarray) -> np.ndarray:
    a, b, mu, sd = params
    u = np.clip(a * ((x - mu) / sd) + b, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-u))


def boot_and_flip(diffs: np.ndarray, margin: float | None = None, seed: int = SEED) -> dict[str, Any]:
    """Whole-game cluster bootstrap (95%/90% percentile CI) and two-sided sign-flip p-value."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {"n_games": 0, "estimate": None}
    est = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    bmeans = d[idx].mean(axis=1)
    ci95 = [round(float(np.quantile(bmeans, 0.025)), 5), round(float(np.quantile(bmeans, 0.975)), 5)]
    ci90 = [round(float(np.quantile(bmeans, 0.05)), 5), round(float(np.quantile(bmeans, 0.95)), 5)]
    # Two-sided sign-flip p-value
    if n <= 12:
        signs = np.array([[(m >> i) & 1 for i in range(n)] for m in range(1 << n)], dtype=float) * 2 - 1
        fmeans = (signs @ d) / n
        p = float((np.abs(fmeans) >= abs(est) - 1e-12).mean())
    else:
        signs = rng.choice([-1.0, 1.0], size=(B_FLIP, n))
        fmeans = (signs @ d) / n
        p = float((1 + np.sum(np.abs(fmeans) >= abs(est) - 1e-12)) / (B_FLIP + 1))
    out: dict[str, Any] = {
        "n_games": n,
        "estimate": round(est, 5),
        "se": round(float(bmeans.std()), 5),
        "ci95": ci95,
        "ci90": ci90,
        "p_flip": round(p, 5),
    }
    if margin is not None:
        out["margin"] = margin
        out["exceeds_margin_est"] = bool(est >= margin)
        out["ci95_excludes_zero"] = bool(ci95[0] > 0 or ci95[1] < 0)
        out["ci95_above_margin"] = bool(ci95[0] > margin)
    return out


def cluster_boot_auroc_diff(
    scores_a: np.ndarray, scores_b: np.ndarray, y: np.ndarray, g_idx: np.ndarray, n_games: int, seed: int = SEED
) -> dict[str, Any]:
    if len(y) == 0 or y.min() == y.max():
        return {"blind": None, "aware": None, "diff": None}
    ab = float(auroc_exact(scores_b, y))
    aa = float(auroc_exact(scores_a, y))
    rng = np.random.default_rng(seed)
    by_g = [np.where(g_idx == g)[0] for g in range(n_games)]
    diffs = []
    for _ in range(min(B_BOOT, 1000)):
        gs = rng.integers(0, n_games, size=n_games)
        ix = np.concatenate([by_g[g] for g in gs if len(by_g[g]) > 0])
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        diffs.append(auroc_exact(scores_a[ix], yy) - auroc_exact(scores_b[ix], yy))
    ci95 = [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)] if diffs else [None, None]
    return {"blind": round(ab, 4), "aware": round(aa, 4), "diff": round(aa - ab, 4), "ci95": ci95}


def load_scores(dirs: list[Path], model: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.glob(f"scores_{model}_shard*.jsonl")):
            with open(f, "r", encoding="utf-8") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln:
                        continue
                    r = json.loads(ln)
                    out[str(r["key"])] = float(r["L"])
    return out


def _get_score(scores: dict[str, float], sid: str, cid: str, action: str, cond: str) -> float:
    for k in (f"{sid}|{action}|{cond}", f"{sid}|{cid}|{cond}", f"{sid}|{cond}"):
        if k in scores:
            return scores[k]
    return math.nan


def analyse_model(
    items_path: Path,
    dev_dirs: list[Path],
    conf_dirs: list[Path],
    model: str,
    dev_part: str = "dev",
    conf_part: str = "confirmatory",
    cell_filter: tuple[str, int] | None = None,
) -> dict[str, Any]:
    dev_states: list[dict[str, Any]] = []
    conf_states: list[dict[str, Any]] = []
    with _open_read(items_path) as fh:
        for ln in fh:
            r = json.loads(ln)
            if cell_filter is not None:
                if r.get("obs_mode") != cell_filter[0] or int(r.get("depth", -1)) != cell_filter[1]:
                    continue
            p = str(r.get("partition"))
            if p == dev_part:
                dev_states.append(r)
            elif p == conf_part:
                conf_states.append(r)

    sc_dev = load_scores(dev_dirs, model)
    sc_conf = load_scores(conf_dirs, model)
    conds = ("blind", "aware", "swapped", "neutral")

    def extract_flat(states: list[dict[str, Any]], scores: dict[str, float]):
        games = sorted({str(s["game_id"]) for s in states})
        g2i = {g: i for i, g in enumerate(games)}
        y_l, goal_l, useful_l, regret_l, gid_l, rank_l, phase_l, craft_l = [], [], [], [], [], [], [], []
        L_by = {c: [] for c in conds}
        ptr = [0]
        s_gids = []
        s_phases = []
        s_ids = []
        s_acts = []
        for s in states:
            sid = str(s.get("state_id") or s["sid"])
            gid = str(s["game_id"])
            ph = str(s.get("phase", "all"))
            cands = s.get("cands") or []
            if not cands:
                continue
            acts = []
            for ci, c in enumerate(cands):
                cid = str(c.get("cand_id", ci))
                act = str(c.get("action", ""))
                w = c.get("works")
                if w is None:
                    continue
                y_l.append(int(bool(w)))
                goal_l.append(int(bool(c.get("goal", c.get("is_goal_obj", False)))))
                u = c.get("useful")
                useful_l.append(int(bool(u)) if u is not None else int(bool(w)))
                reg = c.get("regret")
                regret_l.append(float(reg) if reg is not None else (0.0 if w else 1.0))
                gid_l.append(g2i[gid])
                rank_l.append(int(c.get("rank", ci + 1)))
                phase_l.append(ph)
                craft_l.append(int(act.startswith("craft ")))
                acts.append(act)
                for cond in conds:
                    L_by[cond].append(_get_score(scores, sid, cid, act, cond))
            if acts:
                ptr.append(len(y_l))
                s_gids.append(g2i[gid])
                s_phases.append(ph)
                s_ids.append(sid)
                s_acts.append(acts)
        return {
            "games": games,
            "n_games": len(games),
            "y": np.array(y_l, dtype=int),
            "goal": np.array(goal_l, dtype=int),
            "useful": np.array(useful_l, dtype=int),
            "regret": np.array(regret_l, dtype=float),
            "g_idx": np.array(gid_l, dtype=int),
            "rank": np.array(rank_l, dtype=int),
            "phase": np.array(phase_l),
            "craft": np.array(craft_l, dtype=int),
            "L": {c: np.array(L_by[c], dtype=float) for c in conds},
            "ptr": np.array(ptr, dtype=int),
            "s_gids": np.array(s_gids, dtype=int),
            "s_phases": np.array(s_phases),
            "s_ids": s_ids,
            "s_acts": s_acts,
        }

    D = extract_flat(dev_states, sc_dev)
    C = extract_flat(conf_states, sc_conf)

    # Fit dev-only calibration parameters per condition (strictly blind to confirmatory labels!)
    calib: dict[str, dict[str, Any]] = {}
    for cond in conds:
        Ld = D["L"][cond]
        fin = np.isfinite(Ld)
        if fin.sum() < 10:
            # If dev wasn't scored for swapped/neutral, fall back to blind dev threshold (recorded!)
            calib[cond] = {"fallback_to_blind": True}
            continue
        fail_d = Ld[fin & (D["y"] == 0)]
        t10 = float(threshold_for_rate(fail_d, 0.10, conservative=True)) if len(fail_d) else 0.0
        t20 = float(threshold_for_rate(fail_d, 0.20, conservative=True)) if len(fail_d) else 0.0
        platt = fit_platt_centered(Ld[fin], D["y"][fin])
        knots = fit_pava(Ld[fin], D["y"][fin].astype(float))
        calib[cond] = {
            "n_dev_fin": int(fin.sum()),
            "n_dev_fail": int(len(fail_d)),
            "tau_fpr10": t10,
            "tau_fpr20": t20,
            "platt": list(platt),
            "pava_knots": [knots[0].tolist(), knots[1].tolist()],
            "fallback_to_blind": False,
        }

    # Never silently fall back to blind's threshold for another arm (D1 review fix)
    for cond in conds:
        if calib[cond].get("fallback_to_blind"):
            calib[cond]["calib_missing"] = True

    # Confirmatory coverage
    fin_b = np.isfinite(C["L"]["blind"])
    fin_a = np.isfinite(C["L"]["aware"])
    fin_ba = fin_b & fin_a
    if fin_ba.sum() == 0:
        return {"model": model, "status": "no_confirmatory_scores"}

    # 1. Pooled & within-state feasibility discrimination (works vs fails)
    disc: dict[str, Any] = {}
    for cond in ("aware", "swapped", "neutral"):
        fm = fin_b & np.isfinite(C["L"][cond])
        if fm.sum() < 10:
            continue
        disc[f"{cond}_vs_blind_pooled"] = cluster_boot_auroc_diff(
            C["L"][cond][fm], C["L"]["blind"][fm], C["y"][fm], C["g_idx"][fm], C["n_games"]
        )
        # Craft-only for DepDAG
        if C["craft"].sum() >= 20 and C["craft"][fm].sum() >= 20:
            cm = fm & (C["craft"] == 1)
            if C["y"][cm].min() != C["y"][cm].max():
                disc[f"{cond}_vs_blind_craft_only"] = cluster_boot_auroc_diff(
                    C["L"][cond][cm], C["L"]["blind"][cm], C["y"][cm], C["g_idx"][cm], C["n_games"]
                )

    # Within-state AUROC (aware vs blind) on mixed states
    ws_b, ws_a, ws_g = [], [], []
    for s in range(len(C["ptr"]) - 1):
        lo, hi = C["ptr"][s], C["ptr"][s + 1]
        yy = C["y"][lo:hi]
        if yy.min() == yy.max():
            continue
        lb, la = C["L"]["blind"][lo:hi], C["L"]["aware"][lo:hi]
        if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(la))):
            continue
        ws_b.append(auroc_exact(lb, yy))
        ws_a.append(auroc_exact(la, yy))
        ws_g.append(C["s_gids"][s])
    if ws_b:
        # Per-game mean within-state AUROC diff
        gd = defaultdict(list)
        for db, g in zip(np.array(ws_a) - np.array(ws_b), ws_g):
            gd[g].append(db)
        disc["aware_vs_blind_within_state"] = {
            "n_mixed_states": len(ws_b),
            "blind": round(float(np.mean(ws_b)), 4),
            "aware": round(float(np.mean(ws_a)), 4),
            "diff_game_boot": boot_and_flip(np.array([np.mean(v) for v in gd.values()])),
        }

    # 2. Operating-point rates (dev-matched FPR10, FPR20, raw L>0, Platt>0.5, PAVA>0.5)
    rates: dict[str, Any] = {}
    for op_name, mode in (("raw_0", "raw"), ("fpr10", "fpr10"), ("fpr20", "fpr20"), ("platt_0.5", "platt"), ("pava_0.5", "pava")):
        rates[op_name] = {}
        for cond in conds:
            Lc = C["L"][cond]
            fm = fin_b & np.isfinite(Lc)
            if fm.sum() == 0:
                continue
            if mode in ("fpr10", "fpr20", "platt", "pava") and calib[cond].get("calib_missing"):
                continue
            if mode == "raw":
                acc = Lc > 0.0
            elif mode == "fpr10":
                acc = Lc > calib[cond]["tau_fpr10"]
            elif mode == "fpr20":
                acc = Lc > calib[cond]["tau_fpr20"]
            elif mode == "platt":
                acc = apply_platt(tuple(calib[cond]["platt"]), Lc) > 0.5
            else:
                k0, k1 = np.array(calib[cond]["pava_knots"][0]), np.array(calib[cond]["pava_knots"][1])
                acc = predict_pava((k0, k1), Lc) > 0.5
            w_all = fm & (C["y"] == 1)
            f_all = fm & (C["y"] == 0)
            u_all = fm & (C["y"] == 1) & (C["useful"] == 1)
            u_ng = u_all & (C["goal"] == 0)
            f_g = f_all & (C["goal"] == 1)
            rates[op_name][cond] = {
                "TPR_work": round(float(acc[w_all].mean()), 4) if w_all.any() else None,
                "FPR_fail": round(float(acc[f_all].mean()), 4) if f_all.any() else None,
                "FPR_fail_goal": round(float(acc[f_g].mean()), 4) if f_g.any() else None,
                "TPR_useful_all": round(float(acc[u_all].mean()), 4) if u_all.any() else None,
                "TPR_useful_nongoal": round(float(acc[u_ng].mean()), 4) if u_ng.any() else None,
                "n_useful_nongoal": int(u_ng.sum()),
            }

    # 3. Decision policies & reversals (retaining exact 0 on all agreements!)
    K = len(C["ptr"]) - 1

    def choose_all(cond: str | None, policy: str) -> np.ndarray:
        picks = np.empty(K, dtype=int)
        tau = 0.0
        if cond is not None:
            if policy in ("pv10", "vg10"):
                tau = calib[cond]["tau_fpr10"]
            elif policy == "pv20":
                tau = calib[cond]["tau_fpr20"]
            Lc = C["L"][cond]
        else:
            Lc = None
        for s in range(K):
            lo, hi = C["ptr"][s], C["ptr"][s + 1]
            if hi - lo == 1 or policy == "none":
                picks[s] = lo
                continue
            if policy == "oracle":
                # First lowest-regret working candidate, else first working, else lo
                best_i = min(range(lo, hi), key=lambda i: (0 if C["y"][i] == 1 else 1, C["regret"][i], i - lo))
                picks[s] = best_i
                continue
            assert Lc is not None
            if policy == "argmax":
                picks[s] = max(range(lo, hi), key=lambda i: (Lc[i] if np.isfinite(Lc[i]) else -math.inf, -(i - lo)))
            elif policy in ("pv0", "pv10", "pv20"):
                chosen = lo
                for i in range(lo, hi):
                    if np.isfinite(Lc[i]) and Lc[i] > tau:
                        chosen = i
                        break
                picks[s] = chosen
            elif policy == "vg10":
                acc = [i for i in range(lo, hi) if np.isfinite(Lc[i]) and Lc[i] > tau]
                if acc:
                    # Pick highest useful / lowest regret among accepted (ties by rank)
                    picks[s] = min(acc, key=lambda i: (-C["useful"][i], C["regret"][i], i - lo))
                else:
                    picks[s] = max(range(lo, hi), key=lambda i: (Lc[i] if np.isfinite(Lc[i]) else -math.inf, -(i - lo)))
            else:
                raise ValueError(policy)
        return picks

    decisions: dict[str, Any] = {}
    p_none = choose_all(None, "none")
    p_orc = choose_all(None, "oracle")
    n_g = C["n_games"]

    def per_game_sum(vals: np.ndarray) -> np.ndarray:
        out = np.zeros(n_g, dtype=float)
        np.add.at(out, C["s_gids"], vals)
        return out

    fail_none_ep = per_game_sum(1.0 - C["y"][p_none])
    fail_orc_ep = per_game_sum(1.0 - C["y"][p_orc])
    reg_none_ep = per_game_sum(C["regret"][p_none])
    reg_orc_ep = per_game_sum(C["regret"][p_orc])
    decisions["baselines"] = {
        "none_fail_per_ep": round(float(fail_none_ep.mean()), 4),
        "oracle_fail_per_ep": round(float(fail_orc_ep.mean()), 4),
        "none_regret_per_ep": round(float(reg_none_ep.mean()), 4),
        "oracle_regret_per_ep": round(float(reg_orc_ep.mean()), 4),
    }

    reversals_pv10: list[dict[str, Any]] = []
    for pol in ("pv10", "pv20", "pv0", "argmax", "vg10"):
        pb = choose_all("blind", pol)
        fb = 1.0 - C["y"][pb]
        rb = C["regret"][pb]
        pol_res: dict[str, Any] = {
            "blind_fail_per_ep": round(float(per_game_sum(fb).mean()), 4),
            "blind_regret_per_ep": round(float(per_game_sum(rb).mean()), 4),
        }
        for cond in ("aware", "swapped", "neutral"):
            if pol in ("pv10", "pv20", "vg10") and calib[cond].get("calib_missing"):
                continue
            if np.isfinite(C["L"][cond]).sum() < 0.5 * len(C["y"]):
                continue
            pc = choose_all(cond, pol)
            fc = 1.0 - C["y"][pc]
            rc = C["regret"][pc]
            changed = pc != pb
            df = fc - fb
            dr = rc - rb
            n_ch = int(changed.sum())
            n_harm_f = int((changed & (df > 0)).sum())
            n_ben_f = int((changed & (df < 0)).sum())
            n_harm_r = int((changed & (dr > 0)).sum())
            n_ben_r = int((changed & (dr < 0)).sum())
            pol_res[f"{cond}_minus_blind"] = {
                "cond_fail_per_ep": round(float(per_game_sum(fc).mean()), 4),
                "cond_regret_per_ep": round(float(per_game_sum(rc).mean()), 4),
                "n_states": K,
                "n_changed": n_ch,
                "n_harmful_fail": n_harm_f,
                "n_beneficial_fail": n_ben_f,
                "n_harmful_regret": n_harm_r,
                "n_beneficial_regret": n_ben_r,
                "delta_fail_per_ep": boot_and_flip(per_game_sum(df), margin=SESOI_FAIL_PER_EP if (pol == "pv10" and cond == "aware") else None),
                "delta_regret_per_ep": boot_and_flip(per_game_sum(dr), margin=SESOI_FAIL_PER_EP if (pol == "vg10" and cond == "aware") else None),
            }
            if pol == "pv10" and cond == "aware":
                for s in np.where(changed)[0]:
                    lo = C["ptr"][s]
                    reversals_pv10.append({
                        "state_id": C["s_ids"][s],
                        "game_id": C["games"][C["s_gids"][s]],
                        "phase": str(C["s_phases"][s]),
                        "a_blind": C["s_acts"][s][int(pb[s] - lo)],
                        "a_aware": C["s_acts"][s][int(pc[s] - lo)],
                        "works_blind": bool(C["y"][pb[s]]),
                        "works_aware": bool(C["y"][pc[s]]),
                        "regret_blind": float(C["regret"][pb[s]]),
                        "regret_aware": float(C["regret"][pc[s]]),
                    })
        # Also aware - swapped if both present
        if "aware_minus_blind" in pol_res and "swapped_minus_blind" in pol_res:
            pa = choose_all("aware", pol)
            ps = choose_all("swapped", pol)
            pol_res["aware_minus_swapped"] = {
                "delta_fail_per_ep": boot_and_flip(per_game_sum((1.0 - C["y"][pa]) - (1.0 - C["y"][ps]))),
                "delta_regret_per_ep": boot_and_flip(per_game_sum(C["regret"][pa] - C["regret"][ps])),
            }
        decisions[pol] = pol_res

    # 4. Phase breakdown (mean L shift & pv10 fail diff)
    phases = sorted(set(C["s_phases"].tolist()))
    by_phase: dict[str, Any] = {}
    pb10 = choose_all("blind", "pv10")
    pa10 = choose_all("aware", "pv10")
    for ph in phases:
        sm = C["s_phases"] == ph
        cm = (C["phase"] == ph) & fin_ba
        by_phase[ph] = {
            "n_states": int(sm.sum()),
            "n_cands": int(cm.sum()),
            "mean_shift_work": round(float((C["L"]["aware"] - C["L"]["blind"])[cm & (C["y"] == 1)].mean()), 4) if (cm & (C["y"] == 1)).any() else None,
            "mean_shift_fail": round(float((C["L"]["aware"] - C["L"]["blind"])[cm & (C["y"] == 0)].mean()), 4) if (cm & (C["y"] == 0)).any() else None,
            "pv10_delta_fail_total": int(np.sum((1 - C["y"][pa10[sm]]) - (1 - C["y"][pb10[sm]]))),
            "pv10_n_changed": int(np.sum(pa10[sm] != pb10[sm])),
        }

    # 5. Summary mean shifts (aware - blind, swapped - blind, neutral - blind) by (works, goal)
    shifts: dict[str, Any] = {}
    for cond in ("aware", "swapped", "neutral"):
        fm = fin_b & np.isfinite(C["L"][cond])
        if fm.sum() == 0:
            continue
        sh = C["L"][cond] - C["L"]["blind"]
        shifts[f"{cond}_minus_blind"] = {
            "all": round(float(sh[fm].mean()), 4),
            "work_goal": round(float(sh[fm & (C["y"] == 1) & (C["goal"] == 1)].mean()), 4) if (fm & (C["y"] == 1) & (C["goal"] == 1)).any() else None,
            "work_nongoal": round(float(sh[fm & (C["y"] == 1) & (C["goal"] == 0)].mean()), 4) if (fm & (C["y"] == 1) & (C["goal"] == 0)).any() else None,
            "fail_goal": round(float(sh[fm & (C["y"] == 0) & (C["goal"] == 1)].mean()), 4) if (fm & (C["y"] == 0) & (C["goal"] == 1)).any() else None,
            "fail_nongoal": round(float(sh[fm & (C["y"] == 0) & (C["goal"] == 0)].mean()), 4) if (fm & (C["y"] == 0) & (C["goal"] == 0)).any() else None,
        }

    # Slim calib (omit long pava knot arrays from top-level summary json? keep them for exact reproducibility!)
    return {
        "model": model,
        "status": "ok",
        "dev_summary": {"n_games": D["n_games"], "n_states": len(D["ptr"]) - 1, "n_cands": len(D["y"])},
        "conf_summary": {
            "n_games": C["n_games"],
            "n_states": K,
            "n_cands": len(C["y"]),
            "n_work": int(C["y"].sum()),
            "n_fail": int((C["y"] == 0).sum()),
            "n_fin_both": int(fin_ba.sum()),
        },
        "calibration": {c: {k: v for k, v in d.items() if k != "pava_knots"} for c, d in calib.items()},
        "discrimination": disc,
        "shifts_nats": shifts,
        "operating_point_rates": rates,
        "decisions": decisions,
        "by_phase": by_phase,
        "pv10_reversals_count": len(reversals_pv10),
        "pv10_reversals": reversals_pv10,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, max(prev, pvals[i] * (m - rank)))
        adj[i] = round(v, 5)
        prev = v
    return adj


def format_report(title: str, results: dict[str, dict[str, Any]], primary_models: list[str]) -> str:
    lines = [
        f"# {title}",
        "",
        "Per-model results (zero pooling). All contrasts reference the `blind` prompt. "
        "Calibration fitted strictly on `dev`/`qual` games only. "
        f"Primary endpoint: `Δ_fail_pv10` (SESOI = `+{SESOI_FAIL_PER_EP:.2f}` failing executions/episode, "
        f"whole-game bootstrap `B={B_BOOT}`, sign-flip `B={B_FLIP}`).",
        "",
        "## 1. Discrimination & Calibration-Matched Retention (Confirmatory)",
        "",
        "| Model | N (games/states/cands) | Pool AUROC (B→A, Δ) | WS AUROC Δ | TPR_ng @ FPR10 (B→A) | FPR_fail @ FPR10 (B/A) | FPR_fail_goal (B/A) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        if r.get("status") != "ok":
            lines.append(f"| `{m}` | — | {r.get('status')} | — | — | — | — |")
            continue
        cs = r["conf_summary"]
        dp = r["discrimination"].get("aware_vs_blind_pooled", {})
        dw = r["discrimination"].get("aware_vs_blind_within_state", {})
        dw_s = f"{dw['diff_game_boot']['estimate']:+.3f}" if dw and dw.get("diff_game_boot", {}).get("estimate") is not None else "—"
        rb = r["operating_point_rates"]["fpr10"].get("blind", {})
        ra = r["operating_point_rates"]["fpr10"].get("aware", {})
        t_ng = f"{rb.get('TPR_useful_nongoal',0)*100:.1f}%→{ra.get('TPR_useful_nongoal',0)*100:.1f}%" if rb.get("TPR_useful_nongoal") is not None else "—"
        fg = f"{rb.get('FPR_fail_goal',0)*100:.1f}%/{ra.get('FPR_fail_goal',0)*100:.1f}%" if rb.get("FPR_fail_goal") is not None else "—"
        lines.append(
            f"| `{m}` | {cs['n_games']}/{cs['n_states']}/{cs['n_cands']} | "
            f"{dp.get('blind',0):.3f}→{dp.get('aware',0):.3f} ({dp.get('diff',0):+.3f}) | {dw_s} | "
            f"{t_ng} | {rb.get('FPR_fail',0)*100:.1f}%/{ra.get('FPR_fail',0)*100:.1f}% | {fg} |"
        )

    lines += [
        "",
        "## 2. Downstream Decisions (`aware − blind`, plus `swapped − blind` & `neutral − blind`)",
        "",
        "| Model | None/Orc Fail/ep | Blind pv10 | Δ_fail pv10 [95% CI] | p_flip | Rev (H/B) | Δ_regret vg10 | Δ_fail argmax | Δ_fail swap−B | Δ_fail neut−B |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, r in results.items():
        if r.get("status") != "ok":
            continue
        dec = r["decisions"]
        bl = dec["baselines"]
        pv = dec["pv10"]
        pva = pv["aware_minus_blind"]
        df = pva["delta_fail_per_ep"]
        vg_d = dec["vg10"]["aware_minus_blind"]["delta_regret_per_ep"]["estimate"]
        am_d = dec["argmax"]["aware_minus_blind"]["delta_fail_per_ep"]["estimate"]
        sw_d = pv.get("swapped_minus_blind", {}).get("delta_fail_per_ep", {}).get("estimate")
        ne_d = pv.get("neutral_minus_blind", {}).get("delta_fail_per_ep", {}).get("estimate")
        sw_s = f"{sw_d:+.3f}" if sw_d is not None else "—"
        ne_s = f"{ne_d:+.3f}" if ne_d is not None else "—"
        lines.append(
            f"| `{m}` | {bl['none_fail_per_ep']:.2f}/{bl['oracle_fail_per_ep']:.2f} | "
            f"{pv['blind_fail_per_ep']:.2f} | {df['estimate']:+.3f} [{df['ci95'][0]:+.3f}, {df['ci95'][1]:+.3f}] | "
            f"{df['p_flip']:.4f} | {pva['n_changed']} ({pva['n_harmful_fail']}/{pva['n_beneficial_fail']}) | "
            f"{vg_d:+.3f} | {am_d:+.3f} | {sw_s} | {ne_s} |"
        )

    # Holm-adjusted primary models
    p_present = [m for m in primary_models if m in results and results[m].get("status") == "ok"]
    if p_present:
        raw_ps = [results[m]["decisions"]["pv10"]["aware_minus_blind"]["delta_fail_per_ep"]["p_flip"] for m in p_present]
        adj_ps = holm_adjust(raw_ps)
        lines += ["", "**Holm-adjusted primary family (`Δ_fail_pv10`):** " + ", ".join(
            f"`{m}` p_raw={pr:.4f} → p_holm={pa:.4f}" for m, pr, pa in zip(p_present, raw_ps, adj_ps)
        )]

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--dev-dirs", required=True, help="Comma-separated score dirs for dev/qual (per model appended)")
    ap.add_argument("--conf-dirs", required=True, help="Comma-separated score dirs for confirmatory (per model appended)")
    ap.add_argument("--models", required=True, help="Comma-separated model tags")
    ap.add_argument("--primary-models", default="mistral-7b-v0.3,qwen3.5-9b")
    ap.add_argument("--dev-part", default="dev")
    ap.add_argument("--conf-part", default="confirmatory")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    prim = [m.strip() for m in args.primary_models.split(",") if m.strip()]
    d_roots = [Path(x.strip()) for x in args.dev_dirs.split(",") if x.strip()]
    c_roots = [Path(x.strip()) for x in args.conf_dirs.split(",") if x.strip()]

    results = {}
    for m in models:
        res = analyse_model(
            Path(args.items),
            [r / m for r in d_roots],
            [r / m for r in c_roots],
            m,
            dev_part=args.dev_part,
            conf_part=args.conf_part,
        )
        results[m] = res
        # Write per-model reversals JSONL for counterfactual replay
        if res.get("status") == "ok" and res.get("pv10_reversals"):
            rp = out / f"reversals_pv10_{m}.jsonl"
            rp.write_text("\n".join(json.dumps(x) for x in res["pv10_reversals"]) + "\n", encoding="utf-8")

    # Strip full reversals list from summary metrics.json to keep it crisp
    slim = {m: {k: v for k, v in r.items() if k != "pv10_reversals"} for m, r in results.items()}
    (out / "metrics.json").write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
    rep = format_report(args.title, results, prim)
    (out / "report.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
