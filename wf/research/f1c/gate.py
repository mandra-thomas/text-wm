"""F1 smoke gate (notes/research/f1_coherence_design.md, section 12). The only writer of gates/smoke_gate.json.

Reads the smoke's score files, tokenization records and timing, never a task-line contrast. Pass requires:
  1. every expected model: run_meta with the items SHA-256 and the freeze commit; tokenization gate ok; exactly the
     expected arms for every smoke item; every score finite;
  2. the yes/no and task-inference readouts usable: median P(Yes)+P(No) at least 0.5 for each model (X2's mass rule);
  3. cost: for each main job (a group of models), the projected wall time is at most COST_FRACTION of its time limit,
     and the projected GPU-hours of all main jobs are at most the remaining cap.
Projection per model: load_s + checks_s x (main items / smoke items) + score_s x (main records / smoke records).

    python -m wf.research.f1c.gate --smoke-root DIR --items F --items-sha SHA --limit K --groups "a:b,c:d"
        --job-limit-h H --cap-left-h C --commit SHA --out gates/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from wf.research import x1
from wf.research.f1c.score import arms_for, limit_worlds

COST_FRACTION = 0.8
MASS_MIN = 0.5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f1c.gate")
    ap.add_argument("--smoke-root", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--groups", required=True, help="main jobs: models joined by ':' within a job, ',' between jobs")
    ap.add_argument("--job-limit-h", type=float, required=True)
    ap.add_argument("--cap-left-h", type=float, required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    smoke = limit_worlds(items, a.limit)
    groups = [[m for m in g.split(":") if m] for g in a.groups.replace(";", ",").split(",") if g]
    models = [m for g in groups for m in g]
    n_main = sum(len(arms_for(t)) for t in items)
    want = {(t["id"], arm) for t in smoke for arm in arms_for(t)}
    problems, per = [], {}
    for m in models:
        d = Path(a.smoke_root) / "smoke" / "chat" / m
        meta = d / "run_meta.json"
        if not meta.exists():
            problems.append(f"{m}: no run_meta"); continue
        meta = json.loads(meta.read_text())
        if meta.get("items_sha256") != a.items_sha:
            problems.append(f"{m}: items SHA differs")
        if meta.get("commit") != a.commit:
            problems.append(f"{m}: smoke commit {meta.get('commit')} is not the freeze commit")
        if meta.get("synthetic"):
            problems.append(f"{m}: synthetic (mock) scores")
        tc = d / "tokenization_checks.json"
        if not tc.exists() or not json.loads(tc.read_text()).get("ok"):
            problems.append(f"{m}: tokenization gate missing or failed")
        rows = x1._read_jsonl(d / "scores.jsonl")
        have = {(r["transition_id"], r["condition"]) for r in rows}
        nonfinite = sum(not math.isfinite(r["L"]) for r in rows)
        if have != want or len(rows) != len(want) or nonfinite:
            problems.append(f"{m}: {len(have & want)}/{len(want)} expected records, {len(rows)} rows, "
                            f"{nonfinite} non-finite")
        mass = {k: statistics.median([r["first_mass"] for r in rows if r["condition"].startswith(k + "_")] or [0.0])
                for k in ("yn", "ti")}
        for k, v in mass.items():
            if v < MASS_MIN:
                problems.append(f"{m}: median {k} yes-plus-no mass {v:.3f} below {MASS_MIN}")
        tl = x1._read_jsonl(d / "timing.jsonl")
        if not tl:
            problems.append(f"{m}: no timing"); continue
        t = tl[-1]
        proj_s = t["load_s"] + t["checks_s"] * len(items) / max(1, t["n_items_checked"]) + \
            t["score_s"] * n_main / max(1, t["n_scored"])
        per[m] = {"median_mass": mass, "timing": t, "projected_main_s": proj_s, "gpu": t.get("gpu")}
    jobs = []
    for g in groups:
        s = sum(per.get(m, {}).get("projected_main_s", float("inf")) for m in g) + 120 * len(g)
        jobs.append({"models": g, "projected_h": s / 3600, "limit_h": a.job_limit_h,
                     "within": s / 3600 <= COST_FRACTION * a.job_limit_h})
        if not jobs[-1]["within"]:
            problems.append(f"job {g}: projected {s / 3600:.2f} h exceeds {COST_FRACTION} x {a.job_limit_h} h")
    worst = a.job_limit_h * len(groups)
    if worst > a.cap_left_h:
        problems.append(f"main worst case {worst:.2f} GPU-h exceeds the cap left {a.cap_left_h:.2f}")
    gate = {"pass": not problems, "problems": problems, "commit": a.commit, "items_sha256": a.items_sha,
            "chat_models": models, "groups": groups, "per_model": per, "jobs": jobs, "n_main_records_per_model": n_main,
            "n_smoke_records_per_model": len(want), "rule": __doc__}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(gate, indent=1) + "\n")
    print(json.dumps({k: gate[k] for k in ("pass", "problems", "jobs")}, indent=1))
    return 0 if gate["pass"] else 1  # a failed gate exits non-zero, so afterok dependents never start


if __name__ == "__main__":
    sys.exit(main())
