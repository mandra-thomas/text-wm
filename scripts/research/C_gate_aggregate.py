"""Workstream C: lineage gate files from the per-checkpoint competence gates (CPU, seconds).

    python scripts/research/C_gate_aggregate.py --out-root /storage/ice1/2/1/gmat3/research/C

Reads <out-root>/runs/gate/<ckpt>__<fmt>/gate.json for every checkpoint and format; a missing file counts as a
failed gate. Recomputes each gate from its scores.jsonl and refuses to go on if the stored gate disagrees. Writes
<out-root>/gates/lineage_<lineage>.json (wf.c_ladder.lineage_gate_decision) and <out-root>/gates/summary.json.
The full and floor jobs read the lineage files and exit without work unless their checkpoint is listed.
With --rule D2 (deviation C-D2) the pass/fail of every checkpoint is recomputed from its stored neutral-task scores
under the D2 rule (full two-candidate score only) and the files go to <out-root>/gates_D2/; gates/ is not touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rule", default="frozen", choices=("frozen", "D2"))
    args = ap.parse_args()

    from wf import c_ladder as C

    root = Path(args.out_root)
    gates: dict = {}
    for ck in C.CHECKPOINTS:
        gates[ck] = {}
        for f in C.FORMATS:
            d = root / "runs" / "gate" / f"{ck}__{f}"
            g = None
            if (d / "gate.json").exists() and (d / "scores.jsonl").exists():
                g = json.loads((d / "gate.json").read_text())
                recs = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
                again = C.compute_gate(recs)
                if any(again[k] != g.get(k) for k in ("pass", "checks", "auc_full", "auc_first", "median_mass")):
                    raise SystemExit(f"{d}: stored gate disagrees with its scores")
                g = {**g, **again}  # the recomputed values (pass_D2 included) over the stored ones
            gates[ck][f] = g
    gdir = root / C.GATES_DIR[args.rule]
    gdir.mkdir(parents=True, exist_ok=True)
    summary = {"per_checkpoint": {}, "lineages": {}}
    for ck, by in gates.items():
        summary["per_checkpoint"][ck] = {
            f: (None if g is None else {k: g.get(k) for k in ("pass", "pass_D2", "auc_full", "auc_first", "median_mass",
                                                          "pos_on_failures_full", "pos_on_successes_full",
                                                          "pos_on_failures_first", "pos_on_successes_first",
                                                          "auc_full_verb_matched", "auc_first_verb_matched",
                                                          "checks", "gpu", "commit")})
            for f, g in by.items()}
    import os
    import subprocess

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    for ln in C.LINEAGES:
        dec = C.lineage_gate_decision(gates, ln, args.rule)
        # the scorer accepts a lineage file only from its own commit (a stale file from another submission is refused)
        dec["commit"] = commit
        dec["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
        (gdir / f"lineage_{ln}.json").write_text(json.dumps(dec, indent=1) + "\n")
        summary["lineages"][ln] = dec
    summary["gate_rule"] = args.rule
    (gdir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for ln, dec in summary["lineages"].items():
        print(ln, "primary:", dec["primary_format"], {f: v["run"] for f, v in dec["formats"].items()})


if __name__ == "__main__":
    main()
