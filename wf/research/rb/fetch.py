"""Node-local, manifest-checked weights for the models without shared weights: LS's route (`wf.research.ls.weights.fetch`)
with RB's manifest folder.

    python -m wf.research.rb.fetch --model TAG --cache DIR --out RECORD.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.ls import weights as LW
from wf.research.rb.models import ROSTER

LW_DIR = Path(__file__).resolve().parent / "manifests"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.fetch")
    ap.add_argument("--model", required=True, choices=[t for t, s in ROSTER.items() if s.weights == "local"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    LW.MANIFEST_DIR = LW_DIR
    s = ROSTER[a.model]
    rec = LW.fetch(s.hf_id, s.revision, a.cache)
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"{a.model}: {rec['verify']['n_files']} files verified", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
