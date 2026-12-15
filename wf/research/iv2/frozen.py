"""IV2's frozen record: the SHA-256 of the predictions block in the design note (hashed before any model run), and
the stimulus hashes the stages check.

    python -m wf.research.iv2.frozen --write    # (before the freeze) record the hashes in frozen.json
    python -m wf.research.iv2.frozen --check    # every GPU and analysis stage runs this first
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wf.research.iv2 import plan as PL

HERE = Path(__file__).resolve()
FROZEN = HERE.with_name("frozen.json")
DESIGN = HERE.parents[3] / "notes" / "research" / "interp_v2_design.md"
BEGIN, END = "<!-- PREDICTIONS BEGIN -->", "<!-- PREDICTIONS END -->"


def predictions_text(path: Path = DESIGN) -> str:
    t = path.read_text()
    a, b = t.index(BEGIN) + len(BEGIN), t.index(END)
    return t[a:b].strip() + "\n"


def current() -> dict:
    from wf.research.ls import build as LB

    ls_sha = json.loads(Path(LB.__file__).with_name("frozen.json").read_text())["items"]["evaluation"]["sha256"]
    return {"predictions_sha256": hashlib.sha256(predictions_text().encode()).hexdigest(),
            "plan_py_sha256": hashlib.sha256(Path(PL.__file__).read_bytes()).hexdigest(),
            "stages_py_sha256": hashlib.sha256(HERE.with_name("stages.py").read_bytes()).hexdigest(),
            "analysis_py_sha256": hashlib.sha256(HERE.with_name("analysis.py").read_bytes()).hexdigest(),
            "ls_items_sha256": ls_sha, "sb_items_sha256": PL.SB_ITEMS_SHA256,
            "sb_practice_sha256": "606f30e5629dbe41f95dfe6435f34e07975734688d0864aea1bb751ace6f333a"}


def frozen() -> dict:
    return json.loads(FROZEN.read_text())


def check() -> dict:
    want, got = frozen(), current()
    bad = [k for k in want if want[k] != got.get(k)]
    if bad:
        raise SystemExit(f"IV2 frozen record does not match the checkout: {bad}")
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.iv2.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        FROZEN.write_text(json.dumps(current(), indent=1, sort_keys=True) + "\n")
        print(FROZEN.read_text())
    else:
        print(json.dumps(check(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
