"""Build the DS score-free decision table and natural-exposure metrics JSON (CPU; no model score).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/research/ds_audit.py [--archive ../text-wm-runs-archive]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.ds import audit as A
from wf.research.hcx import table as TB
from wf.research.natcons import archive as NA

OUT_METRICS = Path("notes/research/DS/ds_exposure_metrics.json")


def _clean_keys(obj):
    if isinstance(obj, dict):
        return {("none" if k is None else str(k)): _clean_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_keys(x) for x in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=NA.ARCHIVE_DEFAULT)
    ap.add_argument("--table-out", type=Path, default=A.TABLE)
    ap.add_argument("--metrics-out", type=Path, default=OUT_METRICS)
    ap.add_argument("--boot", type=int, default=A.NB)
    args = ap.parse_args()

    built = A.build(args.archive, table_path=TB.TABLE)
    rows, legit, val, P = built["rows"], built["legit"], built["validation"], built["priors"]
    table_sha = A.write_table(rows, args.table_out)

    metrics = _clean_keys({
        "schema": "ds_exposure_metrics_v1",
        "score_free": True,
        "table_path": str(args.table_out),
        "table_sha256": table_sha,
        "validation": val,
        "exposure": A.exposure(rows, b=args.boot),
        "legitimate_task_info": A.legit_summary(legit, b=args.boot),
        "q_table_summary": A.q_table_summary(P, rows),
        "archived_score_files": A.score_file_map(args.archive),
    })
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.table_out} ({len(rows)} states, sha256={table_sha[:12]}...)")
    print(f"Wrote {args.metrics_out}")
    print("Validation:", json.dumps(val, sort_keys=True))


if __name__ == "__main__":
    main()
