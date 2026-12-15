"""The frozen RB inputs: hashes of every rendered prompt per partition and of the design note's predictions block.

    python -m wf.research.rb.frozen --write     # (author, before the freeze)
    python -m wf.research.rb.frozen --check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.ls.frozen import predictions_sha
from wf.research.rb import items as I

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen.json"
DESIGN = HERE.parents[2] / "notes" / "research" / "RB_design.md"


def current() -> dict:
    return {"items": {p: I.items_sha(p) for p in I.N_ITEMS}, "n_items": I.N_ITEMS,
            "predictions_sha256": predictions_sha(DESIGN.read_text())}


def check() -> dict:
    fz = json.loads(FROZEN.read_text())
    if current() != fz:
        raise SystemExit("the code's items or the design note's predictions differ from frozen.json")
    return fz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        FROZEN.write_text(json.dumps(current(), indent=1, sort_keys=True) + "\n")
    check()
    print("frozen RB inputs check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
