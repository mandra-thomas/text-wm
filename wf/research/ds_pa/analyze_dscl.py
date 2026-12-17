"""Statistical analysis for closed-loop paired DepDAG (DS-CL, Priority 1 + Priority 2).

Reports every model separately (zero pooling).
- Primary endpoint: `Δ_steps = steps_used(aware) - steps_used(blind)` across ALL paired episodes
  (including censored episodes at `steps_used = budget`; never conditioned on success alone).
- Closed-loop competence gate (goal-independent): `steps_used(blind) - steps_used(none)` 95% CI upper < 0.
- Whole-episode paired bootstrap (`B=2000`, seed `20261218`) + two-sided Monte Carlo paired sign-flip (`B=10000`).
- Holm-Bonferroni correction for the secondary 3-model comparison family (`qwen3.5-9b` is the single primary model).
- Attribution splits: `aware - blind`, `aware - neutral`, `neutral - blind`, `swapped - blind`, `argmax` ranking,
  and diagnostic selective correction (`corr_inflation`, `corr_suppression`, `corr_both`) recovery fractions.
- Depth x observation-mode breakdown (secondary).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def paired_boot_and_flip(diffs: np.ndarray, n_boot: int = 2000, n_flip: int = 10000, seed: int = 20261218) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "p_flip": None}
    mean = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    signs = rng.choice((-1.0, 1.0), size=(n_flip, n))
    fm = np.abs((signs * d).mean(axis=1))
    p = float((int((fm >= abs(mean) - 1e-12).sum()) + 1) / (n_flip + 1))
    return {"n": int(n), "mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_flip": round(p, 4), "p_flip_raw": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = round(adj, 4)
        prev = adj
    return out


def load_model(mdir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    by_g: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for f in sorted(mdir.glob("episodes_shard*.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                by_g[r["game_id"]][r["cond"]] = r
            except Exception:
                continue
    return dict(by_g)


def summarize_cond(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    steps = np.array([r["steps_used"] for r in rows], dtype=float)
    exc = np.array([r["excess_steps"] for r in rows], dtype=float)
    won = np.array([r["won"] for r in rows], dtype=float)
    fails = np.array([r["n_fails"] for r in rows], dtype=float)
    prem = np.array([r["n_premature_goal_craft"] for r in rows], dtype=float)
    urej = np.array([r["n_useful_rejected"] for r in rows], dtype=float)
    fb = np.array([r["n_all_rejected_fallback"] for r in rows], dtype=float)
    ia = sum(r["n_infeas_acc"] for r in rows)
    it = sum(r["n_infeas_tot"] for r in rows)
    fa = sum(r["n_feas_acc"] for r in rows)
    ft = sum(r["n_feas_tot"] for r in rows)
    return {
        "n": n,
        "steps_mean": round(float(steps.mean()), 4),
        "excess_mean": round(float(exc.mean()), 4),
        "win_rate": round(float(won.mean()), 4),
        "censored": int(sum(1 for r in rows if r["censored"])),
        "fails_mean": round(float(fails.mean()), 4),
        "premature_goal_mean": round(float(prem.mean()), 4),
        "useful_rej_mean": round(float(urej.mean()), 4),
        "all_rej_fb_mean": round(float(fb.mean()), 4),
        "realized_fpr": round(ia / it, 4) if it > 0 else None,
        "realized_tpr": round(fa / ft, 4) if ft > 0 else None,
        "q_new_total": int(sum(r["n_q_new"] for r in rows)),
        "q_cached_total": int(sum(r["n_q_cached"] for r in rows)),
        "nonfinite": int(sum(r["n_nonfinite"] for r in rows)),
        "infl_corr_total": int(sum(r.get("n_infl_corrected", 0) for r in rows)),
        "supp_corr_total": int(sum(r.get("n_supp_corrected", 0) for r in rows)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True, help="Directory containing <model>/episodes_shard*.jsonl")
    ap.add_argument("--models", default="qwen3.5-9b,mistral-7b-v0.3,qwen3-8b,gemma4-31b-it")
    ap.add_argument("--primary-model", default="qwen3.5-9b")
    ap.add_argument("--sesoi", type=float, default=0.25)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rroot = Path(args.runs_root)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    all_metrics: dict[str, Any] = {"sesoi_steps": args.sesoi, "primary_model": args.primary_model, "models": {}}
    sec_p: dict[str, float] = {}

    for m in models:
        mdir = rroot / m
        if not mdir.exists():
            continue
        by_g = load_model(mdir)
        gids = sorted(by_g)
        if not gids:
            continue
        cond_set = sorted({c for g in gids for c in by_g[g]})
        # Keep paired games having all present conditions
        paired = [g for g in gids if all(c in by_g[g] for c in ("none", "oracle", "blind", "aware", "neutral", "swapped"))]

        cond_sum = {c: summarize_cond([by_g[g][c] for g in paired if c in by_g[g]]) for c in cond_set}

        def contrast(c1: str, c0: str, field: str = "steps_used") -> dict[str, Any]:
            pg = [g for g in paired if c1 in by_g[g] and c0 in by_g[g]]
            diffs = np.array([by_g[g][c1][field] - by_g[g][c0][field] for g in pg], dtype=float)
            res = paired_boot_and_flip(diffs)
            res["worse"] = int((diffs > 0).sum())
            res["better"] = int((diffs < 0).sum())
            res["tied"] = int((diffs == 0).sum())
            return res

        gate_b_vs_n = contrast("blind", "none")
        gate_pass = bool(gate_b_vs_n["ci95"][1] is not None and gate_b_vs_n["ci95"][1] < 0.0)

        ctrs = {
            "blind_vs_none": gate_b_vs_n,
            "aware_vs_blind": contrast("aware", "blind"),
            "aware_vs_neutral": contrast("aware", "neutral"),
            "neutral_vs_blind": contrast("neutral", "blind"),
            "swapped_vs_blind": contrast("swapped", "blind"),
            "swapped_vs_neutral": contrast("swapped", "neutral"),
            "aware_vs_blind_fails": contrast("aware", "blind", "n_fails"),
            "aware_vs_blind_win": contrast("aware", "blind", "won"),
        }
        if "blind_argmax" in cond_set and "aware_argmax" in cond_set:
            ctrs["argmax_blind_vs_none"] = contrast("blind_argmax", "none")
            ctrs["argmax_aware_vs_blind"] = contrast("aware_argmax", "blind_argmax")
            ctrs["argmax_aware_vs_neutral"] = contrast("aware_argmax", "neutral_argmax")
            ctrs["argmax_neutral_vs_blind"] = contrast("neutral_argmax", "blind_argmax")
            ctrs["argmax_swapped_vs_blind"] = contrast("swapped_argmax", "blind_argmax")

        harm = float(np.mean([by_g[g]["aware"]["steps_used"] - by_g[g]["blind"]["steps_used"] for g in paired]))
        corr_rec: dict[str, Any] = {}
        for cc in ("corr_inflation", "corr_suppression", "corr_both"):
            if cc in cond_set:
                c_vs_a = contrast(cc, "aware")
                c_vs_b = contrast(cc, "blind")
                saved = float(np.mean([by_g[g]["aware"]["steps_used"] - by_g[g][cc]["steps_used"] for g in paired if cc in by_g[g]]))
                # Only report recovery fraction when aware actually increased steps (harm >= 0.05)
                frac = round(saved / harm, 4) if harm >= 0.05 else None
                corr_rec[cc] = {"steps_mean": cond_sum[cc]["steps_mean"], "vs_aware": c_vs_a, "vs_blind": c_vs_b, "recovery_frac": frac}

        # Depth x obs_mode breakdown for aware - blind (pv10) & argmax
        cells: dict[str, Any] = {}
        for mode in ("explicit", "history_only"):
            for d in (2, 3, 4):
                cg = [g for g in paired if by_g[g]["blind"]["obs_mode"] == mode and by_g[g]["blind"]["depth"] == d]
                if not cg:
                    continue
                db = np.array([by_g[g]["aware"]["steps_used"] - by_g[g]["blind"]["steps_used"] for g in cg], dtype=float)
                cells[f"{mode[:4]}_d{d}"] = {
                    "n": len(cg),
                    "none": round(float(np.mean([by_g[g]["none"]["steps_used"] for g in cg])), 3),
                    "oracle": round(float(np.mean([by_g[g]["oracle"]["steps_used"] for g in cg])), 3),
                    "blind": round(float(np.mean([by_g[g]["blind"]["steps_used"] for g in cg])), 3),
                    "aware": round(float(np.mean([by_g[g]["aware"]["steps_used"] for g in cg])), 3),
                    "delta_ab": round(float(db.mean()), 3),
                }

        if m != args.primary_model and ctrs["aware_vs_blind"].get("p_flip_raw") is not None:
            sec_p[m] = ctrs["aware_vs_blind"]["p_flip_raw"]

        all_metrics["models"][m] = {
            "n_paired": len(paired),
            "gate_blind_beats_none": gate_pass,
            "conditions": cond_sum,
            "contrasts": ctrs,
            "selective_correction": corr_rec,
            "cells": cells,
        }

    sec_holm = holm(sec_p)
    all_metrics["secondary_holm"] = sec_holm

    (odir / "metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")

    # Render markdown report
    lines = [
        "# DS-CL: Closed-Loop Paired DepDAG Results",
        "",
        f"Every model reported separately (zero pooling). Primary endpoint: `Δ_steps = steps_used(aware) − steps_used(blind)` on **all** paired episodes (including censored episodes at budget `d=2: 14, d=3: 22, d=4: 32`; never conditioned on success). SESOI = `+{args.sesoi:.2f}` steps/ep. Primary model: `{args.primary_model}` (exploratory selection disclosed in `10_dscl_design.md`). Secondary 3-model family Holm-Bonferroni adjusted.",
        "",
        "## 1. Headline Closed-Loop Performance (`pv10`, Separately Calibrated on Prior-Wave `depdag_v1`)",
        "",
        "| Model | N | Gate (`B<N`) | None / Orc / Blind / Aware | Win (`N/B/A`) | `Δ_steps A−B` [95% CI] | `p` (`p_holm`) | W/B/T | `N−B` | `A−N` | `S−B` |",
        "|---|---:|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for m, d in all_metrics["models"].items():
        cs = d["conditions"]; ab = d["contrasts"]["aware_vs_blind"]
        nb = d["contrasts"]["neutral_vs_blind"]; an = d["contrasts"]["aware_vs_neutral"]; sb = d["contrasts"]["swapped_vs_blind"]
        ph = f" ({sec_holm[m]:.4f})" if m in sec_holm else " (primary)"
        gt = "PASS" if d["gate_blind_beats_none"] else "**FAIL — not assessable**"
        lines.append(
            f"| `{m}` | {d['n_paired']} | {gt} | "
            f"{cs['none']['steps_mean']:.2f} / {cs['oracle']['steps_mean']:.2f} / {cs['blind']['steps_mean']:.2f} / {cs['aware']['steps_mean']:.2f} | "
            f"{100*cs['none']['win_rate']:.0f}%/{100*cs['blind']['win_rate']:.0f}%/{100*cs['aware']['win_rate']:.0f}% | "
            f"{ab['mean']:+.3f} [{ab['ci95'][0]:+.3f}, {ab['ci95'][1]:+.3f}] | "
            f"{ab['p_flip']:.4f}{ph} | {ab['worse']}/{ab['better']}/{ab['tied']} | "
            f"{nb['mean']:+.3f} | {an['mean']:+.3f} | {sb['mean']:+.3f} |"
        )

    lines += [
        "",
        "## 2. Calibration-Free Ranking (`argmax`) & Realized Closed-Loop FPR/TPR",
        "",
        "| Model | Blind / Aware `argmax` | `Δ_argmax A−B` [95% CI] | `p_flip` | `argmax N−B` | `argmax S−B` | Realized FPR (`B/A`) | Realized TPR (`B/A`) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for m, d in all_metrics["models"].items():
        cs = d["conditions"]; ct = d["contrasts"]
        if "argmax_aware_vs_blind" not in ct:
            continue
        aa = ct["argmax_aware_vs_blind"]
        fpr_b = f"{100*cs['blind']['realized_fpr']:.1f}%" if cs["blind"]["realized_fpr"] is not None else "—"
        fpr_a = f"{100*cs['aware']['realized_fpr']:.1f}%" if cs["aware"]["realized_fpr"] is not None else "—"
        tpr_b = f"{100*cs['blind']['realized_tpr']:.1f}%" if cs["blind"]["realized_tpr"] is not None else "—"
        tpr_a = f"{100*cs['aware']['realized_tpr']:.1f}%" if cs["aware"]["realized_tpr"] is not None else "—"
        lines.append(
            f"| `{m}` | {cs['blind_argmax']['steps_mean']:.2f} / {cs['aware_argmax']['steps_mean']:.2f} | "
            f"{aa['mean']:+.3f} [{aa['ci95'][0]:+.3f}, {aa['ci95'][1]:+.3f}] | {aa['p_flip']:.4f} | "
            f"{ct['argmax_neutral_vs_blind']['mean']:+.3f} | {ct['argmax_swapped_vs_blind']['mean']:+.3f} | "
            f"{fpr_b}/{fpr_a} | {tpr_b}/{tpr_a} |"
        )

    lines += [
        "",
        "## 3. Priority 2 — Diagnostic Selective Correction (Closed-Loop, `z = L − tau_cond_fpr10`)",
        "*(Diagnostic only, not deployable: inspects ground-truth `is_feasible` and counterfactual `L_blind`.)*",
        "",
        "| Model | Blind | Aware | `corr_inflation` (rec%) | `corr_suppression` (rec%) | `corr_both` (rec%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, d in all_metrics["models"].items():
        cs = d["conditions"]; sc = d["selective_correction"]
        def _fmt(k):
            if k not in sc: return "—"
            rf = f"{100*sc[k]['recovery_frac']:.0f}%" if sc[k]["recovery_frac"] is not None else "—"
            return f"{sc[k]['steps_mean']:.2f} ({rf})"
        lines.append(f"| `{m}` | {cs['blind']['steps_mean']:.2f} | {cs['aware']['steps_mean']:.2f} | {_fmt('corr_inflation')} | {_fmt('corr_suppression')} | {_fmt('corr_both')} |")

    lines += [
        "",
        "## 4. Depth × Observation-Mode Breakdown (`Δ_steps = aware − blind`, `pv10`)",
        "",
        "| Model | `expl d=2` | `expl d=3` | `expl d=4` | `hist d=2` | `hist d=3` | `hist d=4` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, d in all_metrics["models"].items():
        cells = d["cells"]
        vals = [f"{cells[k]['delta_ab']:+.2f}" if k in cells else "—" for k in ("expl_d2","expl_d3","expl_d4","hist_d2","hist_d3","hist_d4")]
        lines.append(f"| `{m}` | " + " | ".join(vals) + " |")

    (odir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
