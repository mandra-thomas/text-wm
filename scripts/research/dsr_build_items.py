"""Build DS-R items dataset (data/ds/dsr_items_v1.jsonl.gz + .sha256) and run CPU power simulation.

Usage:
    PYTHONPATH=. .venv/bin/python scripts/research/dsr_build_items.py [--archive ../text-wm-runs-archive]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from wf.research.ds import branch as BR
from wf.research.ds import items as IT
from wf.research.natcons import archive as NA

POWER_OUT = Path("notes/research/DS/dsr_power.json")
BOOT_B = 2000
BOOT_SEED = 20261216
MARGIN = 0.25
SKILL_TARGETS = (1.5, 2.5, 3.5)
DELTAS = (0.0, 0.3, 0.6, 1.0)
MECHANISMS = ("uniform", "receptacle_specific", "target_conflation")
Z_ALPHA05 = 1.959963984540054
Z_HOLM4 = 2.497705474412399  # two-sided alpha = 0.05 / 4 = 0.0125
Z_80 = 0.8416212335729143


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc) - np.log1p(-pc)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit monotone Platt/logistic calibration p_hat = sigmoid(a * L + b), a >= 1e-4, on dev."""
    x = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        z = np.clip(a * x + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # stable binary cross-entropy: log(1 + exp(z)) - y * z
        loss = float(np.mean(np.logaddexp(0.0, z) - yv * z))
        diff = (p - yv) / len(x)
        return loss, np.array([float(np.dot(diff, x)), float(np.sum(diff))], dtype=np.float64)

    res = minimize(
        nll_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-4, 20.0), (-20.0, 20.0)],
    )
    return float(res.x[0]), float(res.x[1])


def _boot_weights(n_games: int, b: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_games, size=(b, n_games))
    W = np.zeros((b, n_games), dtype=np.float64)
    for i in range(b):
        np.add.at(W[i], idx[i], 1.0)
    return W


def _prepack_states(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pack state arrays once for fast CPU simulation."""
    games = sorted({r["game"] for r in rows})
    gi = {g: i for i, g in enumerate(games)}
    packed = []
    uni_exp = []
    uni_real = []
    for r in rows:
        recs = r["receptacles"]
        q_aw = np.array([float(x["q_aw"]) for x in recs], dtype=np.float64)
        p_aw = np.array([float(x["p_aw"]) for x in recs], dtype=np.float64)
        c = np.array([float(x["cost"]) for x in recs], dtype=np.float64)
        has_g = np.array([bool(x["has_goal"]) for x in recs], dtype=bool)
        is_tgt = np.array([bool(x["is_target_type"]) for x in recs], dtype=bool)
        is_open_here = np.array([str(x["action"]).startswith("open ") for x in recs], dtype=bool)
        names = [str(x["r"]) for x in recs]
        rtypes = [str(x["rtype"]) for x in recs]
        z_true = _logit(p_aw)
        ord_u = BR.plan_order(recs, None, mode="uniform", seed_key=f"{r['game']}|{r['t']}")
        ev_u = BR.evaluate_order(r, ord_u)
        uni_exp.append(ev_u["expected_cost"])
        uni_real.append(ev_u["realised_cost"])
        packed.append(
            {
                "game": r["game"],
                "gi": gi[r["game"]],
                "need": int(r["need"]),
                "q_aw": q_aw,
                "c": c,
                "has_g": has_g,
                "is_tgt": is_tgt,
                "is_open_here": is_open_here,
                "names": names,
                "rtypes": rtypes,
                "z_true": z_true,
                "n": len(recs),
            }
        )
    return {
        "games": games,
        "states": packed,
        "uniform_expected_mean": float(np.mean(uni_exp)),
        "uniform_realised_mean": float(np.mean(uni_real)),
    }


def _eval_packed_order(st: dict[str, Any], order: list[int]) -> tuple[float, float]:
    """Fast (expected_cost, realised_cost) matching BR.evaluate_order exactly."""
    exp_c = BR.expected_search_cost(order, st["q_aw"], st["c"], st["need"])
    cum = 0.0
    has_g = st["has_g"]
    c = st["c"]
    is_open = st["is_open_here"]
    for pos, idx in enumerate(order):
        cum += (1.0 if pos == 0 else 2.0) if is_open[idx] else c[idx]
        if has_g[idx]:
            return exp_c, cum
    return exp_c, float("nan")


def _order_from_probs(probs: np.ndarray, c: np.ndarray, names: list[str]) -> np.ndarray:
    # `names` are already strictly sorted alphabetically, so stable argsort breaks ties lexicographically.
    return np.argsort(-(probs / c), kind="stable")


def _sample_base_logits(
    pack: dict[str, Any],
    sigma: float,
    rng: np.random.Generator,
    rho_game_rtype: float = 0.5,
) -> list[np.ndarray]:
    """Generate realistic noisy WM logits with game x receptacle-type clustering + item noise."""
    w_g = math.sqrt(rho_game_rtype)
    w_i = math.sqrt(1.0 - rho_game_rtype)
    g_rt_noise: dict[tuple[str, str], float] = {}
    out: list[np.ndarray] = []
    for st in pack["states"]:
        g = st["game"]
        g_vec = np.empty(st["n"], dtype=np.float64)
        for j, rt in enumerate(st["rtypes"]):
            key = (g, rt)
            if key not in g_rt_noise:
                g_rt_noise[key] = float(rng.standard_normal())
            g_vec[j] = g_rt_noise[key]
        i_vec = rng.standard_normal(st["n"])
        out.append(st["z_true"] + sigma * (w_g * g_vec + w_i * i_vec))
    return out


def _apply_shift(
    pack: dict[str, Any],
    base_logits: list[np.ndarray],
    mechanism: str,
    delta: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    if delta == 0.0:
        return [arr.copy() for arr in base_logits]
    if mechanism == "uniform":
        return [arr + delta for arr in base_logits]
    if mechanism == "target_conflation":
        return [arr + delta * st["is_tgt"].astype(np.float64) for st, arr in zip(pack["states"], base_logits)]
    if mechanism == "receptacle_specific":
        xi: dict[tuple[str, str], float] = {}
        out: list[np.ndarray] = []
        for st, arr in zip(pack["states"], base_logits):
            g = st["game"]
            sh = np.empty(st["n"], dtype=np.float64)
            for j, rt in enumerate(st["rtypes"]):
                key = (g, rt)
                if key not in xi:
                    xi[key] = float(rng.standard_normal())
                sh[j] = delta * xi[key]
            out.append(arr + sh)
        return out
    raise ValueError(f"unknown shift mechanism {mechanism!r}")


def _dev_gain_for_sigma(dev_pack: dict[str, Any], sigma: float, seeds: tuple[int, ...] = (11, 22, 33)) -> float:
    gains = []
    y_dev = np.concatenate([st["has_g"].astype(np.float64) for st in dev_pack["states"]])
    for sd in seeds:
        rng = np.random.default_rng(sd)
        Ls = _sample_base_logits(dev_pack, sigma, rng)
        a, b = fit_platt(np.concatenate(Ls), y_dev)
        exps = []
        for st, L in zip(dev_pack["states"], Ls):
            p = _sigmoid(a * L + b)
            ord_p = _order_from_probs(p, st["c"], st["names"])
            exps.append(BR.expected_search_cost(ord_p, st["q_aw"], st["c"], st["need"]))
        gains.append(dev_pack["uniform_expected_mean"] - float(np.mean(exps)))
    return float(np.mean(gains))


def _calibrate_sigma(dev_pack: dict[str, Any], target_gain: float) -> tuple[float, float]:
    """Bisect noise scale ``sigma`` so dev expected gain over uniform matches ``target_gain``."""
    lo, hi = 0.05, 8.0
    g_lo = _dev_gain_for_sigma(dev_pack, lo)
    if target_gain >= g_lo:
        return lo, g_lo
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        g_mid = _dev_gain_for_sigma(dev_pack, mid)
        if g_mid > target_gain:
            lo = mid
        else:
            hi = mid
    sig = 0.5 * (lo + hi)
    return sig, _dev_gain_for_sigma(dev_pack, sig)


def _cluster_boot_stats(diffs: np.ndarray, game_ix: np.ndarray, W: np.ndarray) -> dict[str, float]:
    n_games = W.shape[1]
    s = np.bincount(game_ix, weights=diffs, minlength=n_games)
    n = np.bincount(game_ix, minlength=n_games).astype(np.float64)
    est = float(s.sum() / n.sum())
    bs = (W @ s) / (W @ n)
    lo = float(np.quantile(bs, 0.025))
    hi = float(np.quantile(bs, 0.975))
    se = float(np.std(bs, ddof=1))
    hw = 0.5 * (hi - lo)
    p05 = _norm_cdf(MARGIN / se - Z_ALPHA05) if se > 1e-12 else 1.0
    ph4 = _norm_cdf(MARGIN / se - Z_HOLM4) if se > 1e-12 else 1.0
    return {
        "est": est,
        "se": se,
        "ci_lo": lo,
        "ci_hi": hi,
        "half_width": hw,
        "power_025_alpha05": p05,
        "power_025_holm4": ph4,
        "reject_alpha05": float(lo > 1e-12 or hi < -1e-12),
        "bounded_null": float(lo >= -MARGIN and hi <= MARGIN),
    }


def run_power_simulation(
    rows: list[dict[str, Any]],
    n_reps: int = 8,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Run CPU power & sensitivity simulation across skill tiers, shift mechanisms, and shift magnitudes."""
    dev_rows = [r for r in rows if r["split"] == "dev"]
    conf_rows = [r for r in rows if r["split"] == "confirmatory"]
    dev_pack = _prepack_states(dev_rows)
    conf_pack = _prepack_states(conf_rows)
    W = _boot_weights(len(conf_pack["games"]), b=BOOT_B, seed=seed)
    conf_gix = np.array([st["gi"] for st in conf_pack["states"]], dtype=np.int64)
    y_dev = np.concatenate([st["has_g"].astype(np.float64) for st in dev_pack["states"]])

    # Reference baselines on confirmatory split
    ref_summary = {}
    for mode in ("uniform", "object_agnostic", "exact_bm", "exact_aw", "oracle"):
        evs = [BR.evaluate_order(r, BR.plan_order(r["receptacles"], None, mode=mode, seed_key=f"{r['game']}|{r['t']}"))
               for r in conf_rows]
        ref_summary[mode] = {
            "expected_cost": round(float(np.mean([e["expected_cost"] for e in evs])), 4),
            "realised_cost": round(float(np.mean([e["realised_cost"] for e in evs])), 4),
            "first_hit": round(float(np.mean([e["first_hit"] for e in evs])), 4),
            "won_within_budget": round(float(np.mean([e["won_within_budget"] for e in evs])), 4),
        }

    skills_out: dict[str, Any] = {}
    rng = np.random.default_rng(seed + 101)

    for target_gain in SKILL_TARGETS:
        sigma, achieved_gain = _calibrate_sigma(dev_pack, target_gain)
        skill_key = f"dev_gain_{target_gain:.1f}"

        # Pre-sample n_reps noisy WM draws for dev & conf once per skill tier
        rep_bases = []
        for _ in range(n_reps):
            L_dev_ex = _sample_base_logits(dev_pack, sigma, rng)
            L_conf_ex = _sample_base_logits(conf_pack, sigma, rng)
            a_ex, b_ex = fit_platt(np.concatenate(L_dev_ex), y_dev)
            # Precompute exist_neutral costs on conf under (a_ex, b_ex)
            ex_exp = np.empty(len(conf_pack["states"]), dtype=np.float64)
            ex_real = np.empty(len(conf_pack["states"]), dtype=np.float64)
            for idx, (st, L) in enumerate(zip(conf_pack["states"], L_conf_ex)):
                p = _sigmoid(a_ex * L + b_ex)
                ord_p = _order_from_probs(p, st["c"], st["names"])
                ex_exp[idx], ex_real[idx] = _eval_packed_order(st, ord_p)
            rep_bases.append((L_dev_ex, L_conf_ex, a_ex, b_ex, ex_exp, ex_real))

        mech_out: dict[str, Any] = {}
        for mech in MECHANISMS:
            delta_out: dict[str, Any] = {}
            for delta in DELTAS:
                per_contrast: dict[str, list[dict[str, float]]] = defaultdict(list)
                for L_dev_ex, L_conf_ex, a_ex, b_ex, ex_exp, ex_real in rep_bases:
                    L_dev_aw = _apply_shift(dev_pack, L_dev_ex, mech, delta, rng)
                    L_conf_aw = _apply_shift(conf_pack, L_conf_ex, mech, delta, rng)
                    a_aw, b_aw = fit_platt(np.concatenate(L_dev_aw), y_dev)

                    aw_common_exp = np.empty(len(conf_pack["states"]), dtype=np.float64)
                    aw_common_real = np.empty(len(conf_pack["states"]), dtype=np.float64)
                    aw_recal_exp = np.empty(len(conf_pack["states"]), dtype=np.float64)

                    for idx, (st, L_aw) in enumerate(zip(conf_pack["states"], L_conf_aw)):
                        p_com = _sigmoid(a_ex * L_aw + b_ex)
                        ord_com = _order_from_probs(p_com, st["c"], st["names"])
                        aw_common_exp[idx], aw_common_real[idx] = _eval_packed_order(st, ord_com)

                        p_rec = _sigmoid(a_aw * L_aw + b_aw)
                        ord_rec = _order_from_probs(p_rec, st["c"], st["names"])
                        aw_recal_exp[idx] = BR.expected_search_cost(ord_rec, st["q_aw"], st["c"], st["need"])

                    per_contrast["C2_inapp_expected"].append(_cluster_boot_stats(aw_common_exp - ex_exp, conf_gix, W))
                    per_contrast["C3_recal_expected"].append(_cluster_boot_stats(aw_recal_exp - ex_exp, conf_gix, W))
                    per_contrast["C4_realised_inapp"].append(_cluster_boot_stats(aw_common_real - ex_real, conf_gix, W))

                cell = {}
                for cname, stats_list in per_contrast.items():
                    se_m = float(np.mean([x["se"] for x in stats_list]))
                    cell[cname] = {
                        "mean_effect": round(float(np.mean([x["est"] for x in stats_list])), 4),
                        "mean_cluster_se": round(se_m, 4),
                        "ci95_half_width": round(float(np.mean([x["half_width"] for x in stats_list])), 4),
                        "mde80_alpha05": round(float((Z_ALPHA05 + Z_80) * se_m), 4),
                        "mde80_holm4": round(float((Z_HOLM4 + Z_80) * se_m), 4),
                        "power_025_alpha05": round(float(np.mean([x["power_025_alpha05"] for x in stats_list])), 4),
                        "power_025_holm4": round(float(np.mean([x["power_025_holm4"] for x in stats_list])), 4),
                        "empirical_reject_rate_alpha05": round(
                            float(np.mean([x["reject_alpha05"] for x in stats_list])), 4
                        ),
                        "bounded_null_rate": round(float(np.mean([x["bounded_null"] for x in stats_list])), 4),
                    }
                delta_out[f"{delta:.1f}"] = cell
            mech_out[mech] = delta_out

        skills_out[skill_key] = {
            "target_dev_gain_vs_uniform": target_gain,
            "achieved_dev_gain_vs_uniform": round(achieved_gain, 4),
            "calibrated_sigma": round(sigma, 4),
            "mechanisms": mech_out,
        }

    return {
        "meta": {
            "dev_games": len(dev_pack["games"]),
            "dev_states": len(dev_pack["states"]),
            "confirmatory_games": len(conf_pack["games"]),
            "confirmatory_states": len(conf_pack["states"]),
            "bootstrap_draws": BOOT_B,
            "bootstrap_seed": seed,
            "margin_actions": MARGIN,
            "n_mc_reps": n_reps,
            "rho_game_rtype": 0.5,
        },
        "confirmatory_reference_baselines": ref_summary,
        "skills": skills_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DS-R items dataset and run CPU power simulation.")
    ap.add_argument("--archive", default=str(NA.ARCHIVE_DEFAULT))
    ap.add_argument("--out", default=str(IT.ITEMS_PATH))
    ap.add_argument("--power-out", default=str(POWER_OUT))
    ap.add_argument("--n-reps", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    rows = IT.build_items(Path(args.archive))
    digest = IT.write_items(rows, Path(args.out))
    summary = IT.split_summary(rows)
    t1 = time.time()

    power = run_power_simulation(rows, n_reps=args.n_reps)
    power["items_sha256"] = digest
    power["split_summary"] = summary
    p_out = Path(args.power_out)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(power, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    t2 = time.time()

    print(
        json.dumps(
            {
                "items_path": str(args.out),
                "items_sha256": digest,
                "power_path": str(p_out),
                "build_seconds": round(t1 - t0, 2),
                "power_seconds": round(t2 - t1, 2),
                "split_summary": summary,
                "confirmatory_reference_baselines": power["confirmatory_reference_baselines"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
