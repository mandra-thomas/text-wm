"""FM smoke gate (notes/research/FM_design.md section 10). Machine-readable: writes gate.json with "pass" and every
criterion. It reads only counts, finiteness, tokenization records, timing, run metadata and the base cell's agreement
with X2's stored scores; it computes no aligned-minus-swapped difference.

Criteria (all must hold):
  1. every model of the design has a smoke score file whose run_meta has the freeze tag's commit, the items' SHA-256,
     the design's SHA-256, a clean tree and an L40S;
  2. every (cell, item, line) of the smoke selection is scored with a finite score, for every cell of the model;
  3. the latest tokenization record of each model is ok;
  4. the base cell (X2's format) reproduces X2's stored yes/no scores on every X2 item of the smoke within IDENTITY_TOL
     nats at most and IDENTITY_TOL_MEAN on average (one bfloat16 step, 0.125, on each of the two answer logits: X2's scores sit on that grid, and equality
     across hosts is not guaranteed);
  5. for each later GPU job (stage-1 jobs main1 and main2, the stage-2 job expand), the projected time from the smoke's
     seconds per scored unit and per-model load time is at most PROJECTION_SHARE_MAX of the job's time limit
     (design.JOBS), so no job is expected to hit its limit.

    python -m wf.research.fm.gate --smoke DIR --items F --items-sha S --limit N --commit SHA --x2-runs DIR --out gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from wf.research import x1
from wf.research.fm import design as D
from wf.research.fm.score import GPU, scored

IDENTITY_TOL, IDENTITY_TOL_MEAN = 0.25, 0.10
LOAD_S_MIN = 60.0  # per model; X2 measured 10 to 59 s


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
    crit, problems, per_model_time = {}, [], {}
    for m in D.MODELS:
        d = Path(a.smoke) / m
        c = {}
        meta_p = d / "run_meta.json"
        if not meta_p.exists():
            problems.append(f"{m}: no smoke run"); crit[m] = {"run": False}; continue
        meta = json.loads(meta_p.read_text())
        c["meta_ok"] = (meta.get("commit") == a.commit and meta.get("items_sha256") == a.items_sha
                        and meta.get("design_sha256") == D.design_sha() and meta.get("clean") is True
                        and GPU in (meta.get("gpu") or ""))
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
        n_x2 = sum(t["item_set"] in ("twin", "mfail") for t in smoke) * len(D.LINES)
        c["identity_ok"] = ident["n_compared"] == n_x2 and ident["max_abs_diff"] <= IDENTITY_TOL \
            and ident["mean_abs_diff"] <= IDENTITY_TOL_MEAN
        # for the record only (design section 10): no value of it triggers anything
        c["median_yes_no_mass_by_cell"] = {cl["cell"]: statistics.median([r["mass"] for r in rows if r["cell"] == cl["cell"]]
                                                                         or [float("nan")]) for cl in D.cells_for(m)}
        tim = x1._read_jsonl(d / "timing.jsonl") if (d / "timing.jsonl").exists() else []
        n_sc = sum(r.get("n_scored", 0) for r in tim)
        s_sc = sum(r.get("score_s", 0.0) for r in tim)
        load = max([r.get("load_and_checks_s", 0.0) for r in tim] + [LOAD_S_MIN])
        per = s_sc / n_sc if n_sc else float("inf")
        c["seconds_per_unit"], c["load_s"] = per, load
        for st in (1, 2):
            per_model_time[(m, st)] = per * len(D.cells_for(m, st)) * len(full) * len(D.LINES) + load
        for k in ("meta_ok", "tokenization_ok", "identity_ok"):
            if not c[k]:
                problems.append(f"{m}: {k} false")
        if c["n_missing_or_nonfinite"]:
            problems.append(f"{m}: {c['n_missing_or_nonfinite']} units missing or not finite")
        crit[m] = c
    jobs = {}
    for name, j in D.JOBS.items():
        if j["stage"] == 0:
            continue
        sec = sum(per_model_time.get((m, j["stage"]), float("inf")) for m in j["models"])
        jobs[name] = {"projected_min": sec / 60, "limit_min": j["limit_min"],
                      "ok": sec / 60 <= D.PROJECTION_SHARE_MAX * j["limit_min"]}
        if not jobs[name]["ok"]:
            problems.append(f"{name}: projected {sec / 60:.1f} min over {D.PROJECTION_SHARE_MAX} of its {j['limit_min']} min limit")
    proj_h = sum(v["projected_min"] for v in jobs.values()) / 60
    g = {"pass": not problems, "problems": problems, "commit": a.commit, "items_sha256": a.items_sha,
         "design_sha256": D.design_sha(), "limit": a.limit, "models": list(D.MODELS), "per_model": crit,
         "projected_gpu_h_stage1_and_2": proj_h, "jobs": jobs,
         "note": "no aligned-minus-swapped difference was computed"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1, default=str) + "\n")
    print(json.dumps({"pass": g["pass"], "problems": problems, "jobs": jobs}, indent=1))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
