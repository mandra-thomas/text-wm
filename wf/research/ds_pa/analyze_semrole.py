"""Analyze semantic-role vs lexical-salience probe (`semrole_alf_v1`).

Compares feasibility log-odds `L` and discrimination (AUROC, Δ vs `blind`,
and `note_goal` vs `aware` decomposition) across models separately (no pooling).
Writes `metrics.json`, `report.md`, and `SHA256SUMS`.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds.existing_data import auroc_exact


def _boot_diff_auc(y: np.ndarray, a: np.ndarray, b: np.ndarray, gids: np.ndarray, B: int = 2000, seed: int = 20261217) -> dict[str, Any]:
    obs = float(auroc_exact(a, y) - auroc_exact(b, y))
    ug = sorted(set(gids.tolist()))
    idx_by_g = [np.where(gids == g)[0] for g in ug]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), size=len(ug))
        ii = np.concatenate([idx_by_g[k] for k in pick])
        if len(set(y[ii].tolist())) < 2:
            continue
        diffs.append(float(auroc_exact(a[ii], y[ii]) - auroc_exact(b[ii], y[ii])))
    lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if diffs else (float("nan"), float("nan"))
    return {"mean": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def _boot_diff_mean(a: np.ndarray, b: np.ndarray, gids: np.ndarray, B: int = 2000, seed: int = 20261217) -> dict[str, Any]:
    d = a - b
    obs = float(np.mean(d)) if len(d) else float("nan")
    ug = sorted(set(gids.tolist()))
    idx_by_g = [np.where(gids == g)[0] for g in ug]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), size=len(ug))
        ii = np.concatenate([idx_by_g[k] for k in pick])
        vals.append(float(np.mean(d[ii])))
    lo, hi = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"), float("nan"))
    return {"n": int(len(d)), "mean": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/ds_pa/semrole_alf_v1.jsonl.gz")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    items: dict[str, dict[str, Any]] = {}
    with gzip.open(args.items, "rt") as f:
        for ln in f:
            r = json.loads(ln)
            items[r["state_id"]] = r

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    conds_order = ["blind", "neutral", "note_swap", "swapped", "note_goal", "aware"]
    out: dict[str, Any] = {"dataset": args.items, "n_states": len(items), "models": {}}

    for m in models:
        mdir = Path(args.runs_root) / m
        scores: dict[tuple[str, str, str], float] = {}
        for p in sorted(glob.glob(str(mdir / "scores_*.jsonl"))):
            with open(p) as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    L = r.get("L")
                    if L is None or not np.isfinite(L):
                        continue
                    scores[(r["state_id"], str(r["cand_id"]), r["cond"])] = float(L)

        # Build aligned table over (state_id, cand_id) present in all 6 conds
        rows = []
        for sid, st in items.items():
            for c in st["cands"]:
                if c.get("works") is None:
                    continue
                cid = str(c["cand_id"])
                vals = [scores.get((sid, cid, cond)) for cond in conds_order]
                if any(v is None for v in vals):
                    continue
                rows.append((st["game_id"], sid, cid, int(bool(c["works"])), int(bool(c.get("goal"))), vals))

        gids = np.array([r[0] for r in rows])
        y = np.array([r[3] for r in rows], dtype=int)
        is_goal = np.array([r[4] for r in rows], dtype=int)
        Lmat = {cond: np.array([r[5][i] for r in rows], dtype=float) for i, cond in enumerate(conds_order)}
        m_res: dict[str, Any] = {"n_cands": len(rows), "n_games": int(len(set(gids.tolist()))), "conds": {}, "contrasts": {}}

        for cond in conds_order:
            Ls = Lmat[cond]
            m_res["conds"][cond] = {
                "auroc": round(float(auroc_exact(Ls, y)), 4),
                "mean_feas": round(float(np.mean(Ls[y == 1])), 4),
                "mean_infeas": round(float(np.mean(Ls[y == 0])), 4),
                "mean_feas_ng": round(float(np.mean(Ls[(y == 1) & (is_goal == 0)])), 4),
                "mean_infeas_g": round(float(np.mean(Ls[(y == 0) & (is_goal == 1)])), 4) if np.any((y == 0) & (is_goal == 1)) else None,
            }

        for a, b in [("aware", "blind"), ("note_goal", "blind"), ("aware", "note_goal"),
                     ("neutral", "blind"), ("aware", "neutral"), ("swapped", "blind"),
                     ("note_swap", "blind"), ("swapped", "note_swap"), ("note_goal", "note_swap")]:
            m_res["contrasts"][f"{a}_vs_{b}_auroc"] = _boot_diff_auc(y, Lmat[a], Lmat[b], gids)
            if np.any((y == 0) & (is_goal == 1)):
                mask_ig = (y == 0) & (is_goal == 1)
                m_res["contrasts"][f"{a}_vs_{b}_infeas_g"] = _boot_diff_mean(Lmat[a][mask_ig], Lmat[b][mask_ig], gids[mask_ig])
            mask_fng = (y == 1) & (is_goal == 0)
            m_res["contrasts"][f"{a}_vs_{b}_feas_ng"] = _boot_diff_mean(Lmat[a][mask_fng], Lmat[b][mask_fng], gids[mask_fng])

        # Share of aware-vs-blind AUROC drop already captured by note_goal (when aware < blind by >= 0.01)
        drop_a = float(auroc_exact(Lmat["blind"], y) - auroc_exact(Lmat["aware"], y))
        drop_ng = float(auroc_exact(Lmat["blind"], y) - auroc_exact(Lmat["note_goal"], y))
        m_res["lexical_share_auroc"] = round(drop_ng / drop_a, 4) if drop_a >= 0.01 else None
        out["models"][m] = m_res

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "metrics.json"
    mpath.write_text(json.dumps(out, indent=2) + "\n")

    lines = [
        "# Semantic-Role vs Lexical-Salience Probe (`semrole_alf_v1`)",
        "",
        f"250 mixed ALFWorld states ({len(items)} states; whole-game cluster bootstrap `B=2000`).",
        "Tests whether goal-conditioning AUROC degradation is driven by mere topical mention of the goal object (`note_goal`, non-goal framing) or specifically by agent-objective framing (`aware`). Every model is reported separately.",
        "",
        "## 1. AUROC by Condition (Δ vs `blind`)",
        "",
        "| Model | N (cands/games) | `blind` | `neutral` | `note_swap` | `swapped` | `note_goal` | `aware` | `A−B` [95% CI] | `note_goal−B` [95% CI] | `A−note_goal` [95% CI] | Lexical share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for m, d in out["models"].items():
        cs = d["conds"]
        ct = d["contrasts"]
        def fc(k):
            v = ct[k]
            return f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"
        ls = f"{100*d['lexical_share_auroc']:.1f}%" if d["lexical_share_auroc"] is not None else "n/a"
        lines.append(
            f"| `{m}` | {d['n_cands']}/{d['n_games']} | {cs['blind']['auroc']:.4f} | {cs['neutral']['auroc']:.4f} | "
            f"{cs['note_swap']['auroc']:.4f} | {cs['swapped']['auroc']:.4f} | {cs['note_goal']['auroc']:.4f} | {cs['aware']['auroc']:.4f} | "
            f"{fc('aware_vs_blind_auroc')} | {fc('note_goal_vs_blind_auroc')} | {fc('aware_vs_note_goal_auroc')} | {ls} |"
        )
    lines += [
        "",
        "## 2. Log-Odds Shifts on Infeasible Goal-Related (`infeas_g`) and Feasible Non-Goal (`feas_ng`) Candidates",
        "",
        "| Model | `infeas_g` `A−B` | `infeas_g` `note_goal−B` | `infeas_g` `A−note_goal` | `feas_ng` `A−B` | `feas_ng` `note_goal−B` | `feas_ng` `A−note_goal` |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, d in out["models"].items():
        ct = d["contrasts"]
        def fm(k):
            v = ct.get(k)
            return f"{v['mean']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" if v else "n/a"
        lines.append(
            f"| `{m}` | {fm('aware_vs_blind_infeas_g')} | {fm('note_goal_vs_blind_infeas_g')} | {fm('aware_vs_note_goal_infeas_g')} | "
            f"{fm('aware_vs_blind_feas_ng')} | {fm('note_goal_vs_blind_feas_ng')} | {fm('aware_vs_note_goal_feas_ng')} |"
        )
    rpath = out_dir / "report.md"
    rpath.write_text("\n".join(lines) + "\n")

    sums = []
    for p in (mpath, rpath):
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(rpath.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
