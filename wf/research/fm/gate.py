"""FM smoke gate (notes/research/FM_design.md section 10). Machine-readable: writes gate.json with "pass" and every
criterion. It reads only counts, finiteness, tokenization records, timing, run metadata and the base cell's agreement
with X2's stored scores; it computes no aligned-minus-swapped difference.

Criteria (all must hold):
  1. every model of the design has a smoke score file whose run_meta has the freeze tag's commit, the items' SHA-256,
     the design's SHA-256, a clean tree and an L40S or A40;
  2. every (cell, item, line) of the smoke selection is scored with a finite score, for every cell of the model;
  3. the latest tokenization record of each model is ok;
  4. on an L40S, the base cell (X2's format) reproduces X2's stored yes/no scores on the same items within 0.05 nats
     (on an A40 the difference is recorded, not gated: it is the numerical floor between GPU types);
  5. the projected GPU time of the main run, from the smoke's seconds per scored unit and model load times, is at
     most PROJECTION_MAX_GPU_H.

    python -m wf.research.fm.gate --smoke DIR --items F --items-sha S --limit N --commit SHA --x2-runs DIR --out gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from wf.research import x1
from wf.research.fm import design as D
from wf.research.fm.score import scored

PROJECTION_MAX_GPU_H = 4.5   # cap 6 GPU-h, less the smoke and a margin for retries and slower GPUs
IDENTITY_TOL = 0.05
LOAD_S_DEFAULT = 120.0


def main(argv=None) -> int:
    from wf.research.fm.analysis import identity_with_x2

    ap = argparse.ArgumentParser(prog="wf.research.fm.gate")
    ap.add_argument("--smoke", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True); ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--commit", required=True); ap.add_argument("--x2-runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    all_items = x1.load_items(a.items, a.items_sha)
    full, smoke = scored(all_items), scored(all_items, a.limit)
    crit, problems, proj_s = {}, [], 0.0
    for m in D.MODELS:
        d = Path(a.smoke) / m
        c = {}
        meta_p = d / "run_meta.json"
        if not meta_p.exists():
            problems.append(f"{m}: no smoke run"); crit[m] = {"run": False}; continue
        meta = json.loads(meta_p.read_text())
        c["meta_ok"] = (meta.get("commit") == a.commit and meta.get("items_sha256") == a.items_sha
                        and meta.get("design_sha256") == D.design_sha() and meta.get("clean") is True
                        and any(g in meta.get("gpu", "") for g in ("L40S", "A40")))
        c["gpu"] = meta.get("gpu")
        rows = x1._read_jsonl(d / "scores.jsonl") if (d / "scores.jsonl").exists() else []
        have = {(r["cell"], r["id"], r["line"]) for r in rows if math.isfinite(r["L"]) and math.isfinite(r["mass"])}
        want = {(cl["cell"], t["id"], ln) for cl in D.cells_for(m) for t in smoke for ln in D.LINES}
        c["n_expected"], c["n_missing_or_nonfinite"] = len(want), len(want - have)
        toks = sorted(d.glob("tokenization_checks_*.json"))
        c["tokenization_ok"] = bool(toks) and json.loads(toks[-1].read_text()).get("ok") is True
        vals = {}
        for r in rows:
            if r["cell"] == D.base_cell():
                vals[(r["id"], r["line"])] = (r["L"], r["mass"])
        ident = identity_with_x2(smoke, vals, Path(a.x2_runs) / m / "scores.jsonl")
        c["identity_with_x2"] = ident
        on_l40s = "L40S" in (meta.get("gpu") or "")
        c["identity_ok"] = (ident["n_compared"] > 0 and ident["max_abs_diff"] <= IDENTITY_TOL) if on_l40s else True
        c["identity_gated"] = on_l40s
        tim = x1._read_jsonl(d / "timing.jsonl") if (d / "timing.jsonl").exists() else []
        n_sc = sum(r.get("n_scored", 0) for r in tim)
        s_sc = sum(r.get("score_s", 0.0) for r in tim)
        load = max([r.get("load_and_checks_s", 0.0) for r in tim] + [LOAD_S_DEFAULT])
        per = s_sc / n_sc if n_sc else float("inf")
        n_full = len(D.cells_for(m)) * len(full) * len(D.LINES)
        c["seconds_per_unit"], c["n_units_full"] = per, n_full
        c["projected_gpu_h"] = (per * n_full + load) / 3600
        proj_s += per * n_full + load
        for k in ("meta_ok", "tokenization_ok", "identity_ok"):
            if not c[k]:
                problems.append(f"{m}: {k} false")
        if c["n_missing_or_nonfinite"]:
            problems.append(f"{m}: {c['n_missing_or_nonfinite']} units missing or not finite")
        crit[m] = c
    proj_h = proj_s / 3600
    if not proj_h <= PROJECTION_MAX_GPU_H:
        problems.append(f"projected {proj_h:.2f} GPU-h exceeds {PROJECTION_MAX_GPU_H}")
    g = {"pass": not problems, "problems": problems, "commit": a.commit, "items_sha256": a.items_sha,
         "design_sha256": D.design_sha(), "limit": a.limit, "models": list(D.MODELS), "per_model": crit,
         "projected_main_gpu_h": proj_h, "projection_max_gpu_h": PROJECTION_MAX_GPU_H,
         "note": "no aligned-minus-swapped difference was computed"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1, default=str) + "\n")
    print(json.dumps({"pass": g["pass"], "problems": problems, "projected_main_gpu_h": proj_h}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
