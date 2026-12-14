"""The frozen LS inputs: item files and their hashes, the plans, and the hashed predictions (design note, sections 4,
8 and 10).

    python -m wf.research.ls.frozen --write                 # (author, before the freeze) items -> frozen.json
    python -m wf.research.ls.frozen --materialize DIR       # write the item files into DIR (login node, before jobs)
    python -m wf.research.ls.frozen --check DIR             # DIR's item files equal frozen.json and the code

`frozen.json` also records the SHA-256 of the predictions block of the design note (between the two marker lines), so a
later edit of the predictions is detectable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from wf.research.ls import build as B

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen.json"
DESIGN = HERE.parents[2] / "notes" / "research" / "paperA_legit_semantic_design.md"
BEGIN, END = "<!-- PREDICTIONS BEGIN -->", "<!-- PREDICTIONS END -->"

# Plans (design note, section 8): which models, how many evaluation items, and whether the reasoning condition runs.
PLANS = {
    # the gap audit's minimal tier for experiment C: two models (the project's two reference models)
    "minimal": {"models": ["qwen3-8b", "llama3.1-8b"], "n_eval": 96, "think": False},
    "preferred": {"models": ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b",
                             "qwen3.8-27b", "gemma4-31b-it"], "n_eval": 96, "think": False},
    "expanded": {"models": ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b",
                            "qwen3.8-27b", "gemma4-31b-it"], "n_eval": 128, "think": True},
}
# The smoke of each plan scores only models no earlier smoke covered, all on one L40S.
SMOKE_MODELS = {"minimal": ["qwen3-8b", "llama3.1-8b"],
                "preferred": ["mistral-7b-v0.3", "olmo2-7b-instruct"], "expanded": []}
# Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B need node-local downloads (2.5 to 39 minutes in wave B), which do not fit
# the smoke cap; they are projected at the program's rates (review finding 16).


def predictions_sha(text: str) -> str:
    if BEGIN not in text or END not in text:
        raise SystemExit("the design note has no predictions block")
    block = text.split(BEGIN, 1)[1].split(END, 1)[0]
    return hashlib.sha256(block.strip().encode()).hexdigest()


def write() -> dict:
    with tempfile.TemporaryDirectory() as d:
        items = B.write_items(Path(d))
    rec = {"items": items, "plans": PLANS, "predictions_sha256": predictions_sha(DESIGN.read_text()),
           "n_prompts_per_item": {p: len(B.prompt_types(B.PARTITION_ARMS[p])) for p in B.N_ITEMS}}
    FROZEN.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def check(d: Path) -> None:
    fz = json.loads(FROZEN.read_text())
    with tempfile.TemporaryDirectory() as t:
        fresh = B.write_items(Path(t))
    if fresh != fz["items"]:
        raise SystemExit("the code's items differ from frozen.json")
    for part, rec in fz["items"].items():
        B.load_items(d / rec["file"], rec["sha256"])
    if predictions_sha(DESIGN.read_text()) != fz["predictions_sha256"]:
        raise SystemExit("the design note's predictions block differs from its frozen hash")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ls.frozen")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--materialize")
    g.add_argument("--check")
    a = ap.parse_args(argv)
    if a.write:
        print(json.dumps(write(), indent=1))
    elif a.materialize:
        d = Path(a.materialize)
        if d.exists() and any(d.iterdir()):
            check(d)
            print(f"{d}: items present and equal to frozen.json")
        else:
            B.write_items(d)
            check(d)
            print(f"{d}: items written and checked")
    else:
        check(Path(a.check))
        print("frozen LS inputs check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
