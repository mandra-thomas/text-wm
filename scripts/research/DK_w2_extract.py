"""DK (plan section 5.1): W2's per-run checkpoint metrics, recomputed from W2's stored per-item checkpoint files with
W2's own frozen code (wf.research.w2.analysis at research-W2-design-frozen-2026-12-11). Read-only; no training.

Run with W2's checkout on the path, NOT DK's:

    PYTHONPATH=$W2CODE PYTHONDONTWRITEBYTECODE=1 python DK_w2_extract.py --out DIR/w2_curves.json

Writes, per run: arm, seed, last step, and at every checkpoint the natural-line goal effect (nats, d_z, probability
shift) on the 375 curve failures and the competence quantities (AUC, median two-candidate mass, gap); and the untrained
backbone's step-0 values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.w2 import analysis as W
from wf.research.w2 import config as K


def pick(m):
    nat, comp = m.get("natural") or {}, m.get("competence") or {}
    return {"nats": nat.get("nats"), "dz": nat.get("dz"), "prob_shift": nat.get("prob_shift"), "auc": comp.get("auc"),
            "mass": comp.get("median_mass"), "gap": comp.get("gap")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--items", default=None)
    a = ap.parse_args(argv)
    runs_dir = Path(a.runs) if a.runs else K.W2_OUT / "runs"
    items = W.load_items(Path(a.items) if a.items else K.A_IN / "items")
    runs = W.read_runs(runs_dir, items)
    base = W.base_metrics(runs_dir / "olmo2-1b_base", items)
    out = {"note": "DK: W2 per-run checkpoint metrics from W2's frozen analysis code", "base_step0": pick(base["step0"]),
           "runs": {f"{arm}_s{seed}": {"arm": arm, "seed": seed, "n_steps": r["n_steps"],
                                        "ckpts": {str(k): pick(m) for k, m in sorted(r["ckpts"].items())}}
                    for (arm, seed), r in sorted(runs.items())}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.out + ".tmp")
    json.dump(out, open(tmp, "w"), indent=1)
    tmp.replace(a.out)                      # atomic: a killed job never leaves a truncated file
    print("runs", len(out["runs"]), flush=True)


if __name__ == "__main__":
    main()
