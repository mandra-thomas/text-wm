"""W3's frozen inputs (notes/research/W3_oracle_info_design.md, section 9): the X2 TextWorld items file, the prompt
design record, a digest of every rendered prompt, and X2's stored yes/no score files that serve as the L0 rung.
Written once before the freeze (`--write`), asserted by the scorer, the gate and the analysis.

    python -m wf.research.w3.frozen --write ITEMS X2_ROOT     (before the freeze only)
    python -m wf.research.w3.frozen --check ITEMS X2_ROOT     (exit 1 on any mismatch)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PATH = Path(__file__).with_name("frozen.json")


def expected() -> dict:
    return json.loads(PATH.read_text())


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prompts_digest(items: list[dict]) -> str:
    """SHA-256 over every scored unit's messages (full run and smoke units), in a fixed order."""
    from wf.research.w3 import prompts as P

    h = hashlib.sha256()
    for t in P.scored(items):
        for u in P.units(t, P.PRIMARY_MODELS[0], smoke=True):  # a superset of the secondary models' units
            h.update(json.dumps([t["id"], P.key(*u), P.messages(t, u[0], u[2], u[1])], sort_keys=True).encode())
    return h.hexdigest()


def x2_score_files(x2_root: Path) -> dict:
    from wf.research.w3.score import MODELS

    return {m: str(Path(x2_root) / "textworld" / "runs" / "chat" / m / "scores.jsonl") for m in MODELS}


def actual(items_path: Path, x2_root: Path) -> dict:
    from wf.research import x1
    from wf.research.w3 import prompts as P

    sha = _sha(items_path)
    items = x1.load_items(str(items_path), sha)
    return {"items_sha256": sha, "design_sha256": P.design_record()["sha256"], "prompts_sha256": prompts_digest(items),
            "x2_scores_sha256": {m: _sha(Path(p)) for m, p in x2_score_files(x2_root).items()}}


def check(items_path: Path, x2_root: Path) -> dict:
    want, got = expected(), actual(items_path, x2_root)
    for k in ("items_sha256", "design_sha256", "prompts_sha256", "x2_scores_sha256"):
        if want[k] != got[k]:
            raise SystemExit(f"W3 frozen input {k} differs: {got[k]} != {want[k]}")
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.w3.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("items")
    ap.add_argument("x2_root")
    a = ap.parse_args(argv)
    if a.write:
        got = actual(Path(a.items), Path(a.x2_root))
        PATH.write_text(json.dumps({**got, "note": "written before the W3 freeze; X2 items and stored scores as on ICE "
                                                   "research/X2 (read only)"}, indent=1) + "\n")
        print(json.dumps(got, indent=1))
        return 0
    check(Path(a.items), Path(a.x2_root))
    print("W3 inputs match frozen.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
