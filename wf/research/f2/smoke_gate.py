"""F2 smoke gate (design section 11). Single writer of gates/smoke_gate.json, which the main GPU jobs require.

Reads only counts, finiteness, neutral-line competence on the smoke items, yes/no masses, token counts and timing; no
aligned-minus-swapped difference is computed. Pass only if:
  * the cue gate passed for these items (same SHA-256);
  * every expected model has exactly (smoke items x 6 arms) records, all finite, against these items, at this commit;
  * the projected GPU time of each main job (the sum of its models' projections: load + s/record x full records)
    is at most MAIN_JOB_LIMIT_H (80% of the main job's 1 h 20 min wall time), so the job is expected to finish inside the
    study's cap. A failure for cost is not a scientific result: nothing further is run and the coordinator decides.

    python -m wf.research.f2.smoke_gate ROOT --items F --items-sha S --cue-gate G --limit N --expect a:b:c:d
        --jobs a:b,c:d --gate OUT
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

from wf.research import x1
from wf.research.f2.score import scored_for

MAIN_WALL_H = 80 / 60  # F2_gpu.sbatch main jobs: -t 1:20
MAIN_JOB_LIMIT_H = 0.8 * MAIN_WALL_H


def _auc(pos, neg):
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f2.smoke_gate")
    ap.add_argument("root")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--cue-gate", required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--jobs", required=True, help="main-job model groups, e.g. qwen3-8b:llama3.1-8b,mistral-7b-v0.3:olmo2-7b-instruct")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--allow-synthetic", action="store_true", help="tests only")
    ap.add_argument("--main-wall-h", type=float, default=MAIN_WALL_H, help="the main jobs' submitted -t, in hours")
    a = ap.parse_args(argv)
    problems = []
    Path(a.gate).unlink(missing_ok=True)
    if not math.isclose(a.main_wall_h, MAIN_WALL_H, rel_tol=1e-3):
        problems.append(f"main jobs' wall time {a.main_wall_h} h is not the designed {MAIN_WALL_H} h")
    cue = json.loads(Path(a.cue_gate).read_text()) if Path(a.cue_gate).exists() else {}
    if not (cue.get("pass") is True and cue.get("items_sha256") == a.items_sha):
        problems.append("cue gate absent, failed, or for other items")
    all_items = x1.load_items(a.items, a.items_sha)
    items = scored_for(all_items, a.limit)
    by_id = {t["id"]: t for t in items}
    n_full = len(all_items) * len(x1.ARMS)
    want = {(t["id"], arm) for t in items for arm in x1.ARMS}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
    models = [m for m in a.expect.split(":") if m]
    out = {}
    for m in models:
        d = Path(a.root) / "smoke" / "chat" / m
        if not (d / "scores.jsonl").exists():
            problems.append(f"{m}: no smoke scores")
            continue
        rows = x1._read_jsonl(d / "scores.jsonl")
        meta = json.loads((d / "run_meta.json").read_text())
        have = {(r["transition_id"], r["condition"]) for r in rows}
        rec = {"n_records": len(rows), "n_expected": len(want), "complete": have == want and len(rows) == len(want),
               "all_finite": all(fin(r["L"]) and fin(r["L_first"]) and fin(r["first_mass"]) for r in rows),
               "items_sha256": meta.get("items_sha256"), "commit": meta.get("commit"), "gpu": meta.get("gpu"),
               "revision": meta.get("revision"), "synthetic": meta.get("synthetic")}
        for cond in ("cuefree", "revealed"):
            for arm, rd in (("absent", "full"), ("yn_absent", "yn")):
                sel = [r for r in rows if r["condition"] == arm and by_id.get(r["transition_id"], {}).get("condition") == cond]
                rec[f"neutral_auc_{cond}_{rd}"] = _auc([r["L"] for r in sel if r["item_set"] == "success"],
                                                       [r["L"] for r in sel if r["item_set"] == "failure"])
        yn = [r["first_mass"] for r in rows if r["condition"] in ("yn_absent", "yn_aligned")]
        rec["yn_mass_median"] = st.median(yn) if yn else None
        two = [r for r in rows if r["condition"] == "absent"]
        rec["success_text_tokens_median"] = st.median(r["n_tokens_plus"] for r in two) if two else None
        tim = x1._read_jsonl(d / "timing.jsonl") if (d / "timing.jsonl").exists() else []
        if tim:
            n_s = sum(t["n_scored"] for t in tim)
            per = sum(t["score_s"] for t in tim) / n_s if n_s else None
            load = max(t["load_and_checks_s"] for t in tim)
            rec["timing"] = {"s_per_record": per, "load_and_checks_s": load, "n_full_records": n_full,
                             "projected_full_h": (load + per * n_full) / 3600 if per else None}
        else:
            rec["timing"] = None
            problems.append(f"{m}: no timing")
        if rec["synthetic"] is not False and not a.allow_synthetic:
            problems.append(f"{m}: mock scores")
        if not (rec["complete"] and rec["all_finite"] and rec["items_sha256"] == a.items_sha and rec["commit"] == commit):
            problems.append(f"{m}: incomplete, non-finite, other items or other commit")
        out[m] = rec
    jobs = [[m for m in g.split(":") if m] for g in a.jobs.split(",") if g]
    if sorted(m for g in jobs for m in g) != sorted(models):
        problems.append("main-job groups do not cover exactly the expected models")
    proj = {}
    for g in jobs:
        hs = [out.get(m, {}).get("timing", {}) or {} for m in g]
        if all(h.get("projected_full_h") is not None for h in hs):
            proj[":".join(g)] = sum(h["projected_full_h"] for h in hs)
            if proj[":".join(g)] > MAIN_JOB_LIMIT_H:
                problems.append(f"cost: main job {':'.join(g)} projected {proj[':'.join(g)]:.2f} h > {MAIN_JOB_LIMIT_H} h")
        else:
            problems.append(f"cost: no projection for main job {':'.join(g)}")
    gate = {"pass": not problems, "problems": problems, "items_sha256": a.items_sha, "commit": commit,
            "chat_models": models, "limit": a.limit, "main_jobs": jobs, "projected_main_job_h": proj,
            "main_job_limit_h": MAIN_JOB_LIMIT_H, "readout": out}
    tmp = Path(a.gate + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(gate, indent=1) + "\n")
    tmp.replace(a.gate)
    print(json.dumps(gate, indent=1))
    return 0 if gate["pass"] else 4  # a failing gate cancels the main jobs (afterok); the analysis still runs


if __name__ == "__main__":
    sys.exit(main())
