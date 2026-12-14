"""Compare the planning-transplant predictions (theory_planning_transplant.py) with DR3p's observed per-seed values
(DR3p_metrics.json, per_model[arm|seed].<planner>.d and .line_cost), by the rule in
notes/research/theory_ae_prediction_record_2026-12-14_planning.md. CPU, seconds.

    python scripts/research/theory_planning_compare.py --pred notes/research/theory_ae_planning_transplant.json \
        --metrics DR3P_ARCHIVE/run_full/analysis/DR3p_metrics.json --out notes/research/theory_ae_planning_compare.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy import stats

ARMS = ("rm1", "rmh", "rph", "rp1")
QTY = {"d_L": ("d", "L"), "d_T*": ("d", "T*"), "cost_nat": ("line_cost", "natural")}


def ci(v):
    v = np.asarray(v, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    q = float(stats.t.ppf(0.975, len(v) - 1))
    return {"mean": m, "lo": m - q * se, "hi": m + q * se, "n": len(v)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    P = json.load(open(a.pred))
    M = json.load(open(a.metrics))["per_model"]
    seeds = [int(s) for s in P["per_seed"]]
    out = {}
    for planner in ("voi", "thr"):
        for arm in ARMS:
            for q, (f1, f2) in QTY.items():
                obs = [M[f"{arm}|{s}"][planner][f1][f2] - M[f"r0|{s}"][planner][f1][f2] for s in seeds]
                o = ci(obs)
                row = {"observed": o}
                for var in ("L", "U"):
                    pv = [P["per_seed"][str(s)][planner][f"{arm}|{var}"]["vs_r0"][q] for s in seeds]
                    m = float(np.mean(pv))
                    row[var] = {"predicted": m, "agrees": bool(o["lo"] <= m <= o["hi"]),
                                "ratio_pred_obs": (m / o["mean"]) if abs(o["mean"]) > 1e-9 else None}
                out[f"{planner}|{arm}|{q}"] = row
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    for k, v in o.items():
        ob = v["observed"]
        print(f"{k:22s} obs {ob['mean']:+.3f} ({ob['lo']:+.3f},{ob['hi']:+.3f})  L {v['L']['predicted']:+.3f} "
              f"{'agree' if v['L']['agrees'] else 'DISAGREE'}  U {v['U']['predicted']:+.3f} "
              f"{'agree' if v['U']['agrees'] else 'DISAGREE'}")
