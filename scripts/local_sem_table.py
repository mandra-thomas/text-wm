"""One table from the semantic metrics file. No plotting library required."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    doc = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["study", "model", "arm", "stored_success_share", "independent_success_share", "n"])
        for model, entry in doc["pa67"].items():
            ev = entry.get("eval") or {}
            stored = ev.get("stored_cls_success_share") or {}
            indep = ev.get("independent_success_share") or {}
            for arm in sorted(set(stored) | set(indep)):
                writer.writerow([
                    "PA67-composition", model, arm,
                    (stored.get(arm) or {}).get("success_share"),
                    (indep.get(arm) or {}).get("success_share"),
                    (stored.get(arm) or {}).get("n"),
                ])
        for model, ev in doc.get("par", {}).items():
            stored = ev["stored_cls_success_share"]
            indep = ev["independent_success_share"]
            for arm in sorted(set(stored) | set(indep)):
                writer.writerow([
                    "PAR", model, arm,
                    stored[arm]["success_share"], indep[arm]["success_share"], stored[arm]["n"],
                ])


if __name__ == "__main__":
    main()
