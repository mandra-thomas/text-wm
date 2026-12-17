"""Run all post hoc existing-data analyses on archived HCX and natcons/Stage 1b natural-trajectory scores (CPU).

    .venv/bin/python scripts/research/ds_existing_data.py \
        --archive ../text-wm-runs-archive \
        --out-json notes/research/DS/ds_existing_data_metrics.json

Read-only on archived inputs; never alters frozen original verdicts. Every output is labelled post hoc.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.ds import existing_data as ED  # noqa: E402


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Not JSON serializable: {type(obj)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=Path("../text-wm-runs-archive"))
    ap.add_argument("--out-json", type=Path, default=ROOT / "notes/research/DS/ds_existing_data_metrics.json")
    a = ap.parse_args()

    archive = a.archive if a.archive.is_absolute() else (ROOT / a.archive).resolve()
    out_json = a.out_json if a.out_json.is_absolute() else (ROOT / a.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = ED.run_all(ROOT, archive)
    res["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    out_json.write_text(json.dumps(res, indent=1, default=_json_default) + "\n")
    print(f"Wrote {out_json} in {res['meta']['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
