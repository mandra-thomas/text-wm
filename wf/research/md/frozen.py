"""The frozen MD inputs: items and prompts by hash, job groups, hashed predictions (design note, section 11).

    python -m wf.research.md.frozen --write | --materialize DIR | --check DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from wf.research.md import build as B

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen.json"
DESIGN = HERE.parents[2] / "notes" / "research" / "mitigation_decisions_design.md"
BEGIN, END = "<!-- PREDICTIONS BEGIN -->", "<!-- PREDICTIONS END -->"
GROUPS = {   # one job each, models in this order
    "gemma": ["gemma4-31b-it"],
    "pair1": ["qwen3-8b", "llama3.1-8b"],
    "pair2": ["mistral-7b-v0.3", "olmo2-7b-instruct"],
    "q35": ["qwen3.5-9b"],
    "q27": ["qwen3.8-27b"],
}


def predictions_sha() -> str:
    t = DESIGN.read_text()
    if BEGIN not in t or END not in t:
        raise SystemExit("the design note has no predictions block")
    return hashlib.sha256(t.split(BEGIN, 1)[1].split(END, 1)[0].strip().encode()).hexdigest()


def prompts_id() -> str:
    """Short hash of every item and prompt of every partition, as frozen; names the runs folder."""
    it = json.loads(FROZEN.read_text())["items"]
    return hashlib.sha256(json.dumps({k: (v["sha256"], v["prompt_sha256"]) for k, v in sorted(it.items())}).encode()).hexdigest()[:12]


def record() -> dict:
    with tempfile.TemporaryDirectory() as d:
        return {"items": B.write_items(Path(d)), "groups": GROUPS, "predictions_sha256": predictions_sha(), "max_new_tokens": B.MAX_NEW}


def check(d: Path) -> None:
    fz = json.loads(FROZEN.read_text())
    if record() != fz:
        raise SystemExit("items, prompts, groups or predictions differ from frozen.json")
    for r in fz["items"].values():
        B.G.load_items(d / r["file"], r["sha256"])


def materialize(d: Path) -> None:
    if not (d / "items_evaluation.jsonl").exists():
        B.write_items(d)
    check(d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.md.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--materialize")
    g.add_argument("--check")
    a = ap.parse_args(argv)
    if a.write:
        FROZEN.write_text(json.dumps(record(), indent=1, sort_keys=True) + "\n")
    elif a.materialize:
        materialize(Path(a.materialize))
    else:
        check(Path(a.check))
    print("frozen MD inputs: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
