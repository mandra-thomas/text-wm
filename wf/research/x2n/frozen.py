"""X2N's expected item and few-shot SHA-256s (review X2N, S6), written at the freeze rebuild into frozen.json and
asserted by the scorer, the GPU job, the smoke readout and the analysis.

    python -m wf.research.x2n.frozen --check ITEMS_DIR      (exit 1 on any mismatch)
    python -m wf.research.x2n.frozen --write ITEMS_DIR      (at the freeze rebuild only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PATH = Path(__file__).with_name("frozen.json")
CONDITIONS = ("a", "b", "c", "d")


def expected() -> dict:
    return json.loads(PATH.read_text())["sha256"]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def actual(d: Path) -> dict:
    return {n: {"items": _sha(d / f"items_x2n_{n}.jsonl"), "fewshot": _sha(d / f"fewshot_x2n_{n}.json")}
            for n in CONDITIONS}


def check_files(d: Path) -> dict:
    """The files' SHA-256s and their .sha256 records must equal frozen.json; returns them."""
    want, got = expected(), actual(Path(d))
    for n in CONDITIONS:
        for k, f in (("items", f"items_x2n_{n}.sha256"), ("fewshot", f"fewshot_x2n_{n}.sha256")):
            rec = (Path(d) / f).read_text().strip()
            if not (got[n][k] == want[n][k] == rec):
                raise SystemExit(f"X2N {n} {k}: file {got[n][k][:12]}, record {rec[:12]}, frozen {want[n][k][:12]}")
    return want


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x2n.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check"); g.add_argument("--write")
    a = ap.parse_args(argv)
    if a.write:
        sha = actual(Path(a.write))
        PATH.write_text(json.dumps({"sha256": sha, "note": "written at the X2N freeze rebuild"}, indent=1) + "\n")
        print(json.dumps(sha, indent=1))
        return 0
    check_files(Path(a.check))
    print("X2N files match frozen.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
