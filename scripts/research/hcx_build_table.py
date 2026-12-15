"""Build data/hc/hcx_action_table_v1.jsonl.gz (CPU, a few minutes; no model score is read).

    python scripts/research/hcx_build_table.py --archive ../text-wm-runs-archive
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hcx import table as TB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--archive", type=Path, required=True)
ap.add_argument("--out", type=Path, default=ROOT / TB.TABLE)
a = ap.parse_args()
rows = TB.build(a.archive)
h = TB.write(rows, a.out)
acts = [x for r in rows for x in r["actions"]]
print(json.dumps({"states": len(rows), "actions": len(acts), "archived": sum(x[4] for x in acts),
                  "blocked_states": sum(r["blocked"] for r in rows), "no_value": sum(r["value"] is None for r in rows),
                  "unknown": Counter(r["unknown"] for r in rows), "roles": Counter(x[1] for x in acts),
                  "sha256": h}, default=dict))
