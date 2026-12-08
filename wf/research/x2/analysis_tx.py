"""X2-D1 analysis (notes/research/x2_d1_tx_design.md): X1's analysis (`x1.analyse`) on the raw-transcript scores, one call
per item set, every reading descriptive. Population as X2's primary: the success twin against the mention-matched
failure (C1 on the mention-matched failures; C2 as the AUC change and D; the within-pair margin change); the twin
against the original failure is reported beside it. Readouts: TextWorld full score only (both continuations begin with
"You", so the first-token and continuation readouts are undefined there); ALFWorld full, first token and continuation,
as X1's F2. Nothing here enters X2's cross-environment outcome.

    python -m wf.research.x2.analysis_tx --root X2_ROOT --out M.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research import x1
from wf.research.x2.score_tx import select

READOUTS = {"textworld": ("full",), "alfworld": ("full", "first", "cont")}
CMP = "vs_mention_matched_failure"


def load(root: Path, env: str) -> tuple[list[dict], dict]:
    sha = (root / "items" / f"items_x2_{env}.sha256").read_text().strip()
    items = select(x1.load_items(str(root / "items" / f"items_x2_{env}.jsonl"), sha), env)
    ids = {t["id"] for t in items}
    tx = {}
    d0 = root / env / "runs" / "tx"
    for d in sorted(d0.glob("*")) if d0.exists() else []:
        meta = json.loads((d / "run_meta.json").read_text())
        if meta.get("items_sha256") != sha:
            raise SystemExit(f"{d}: scored against {meta.get('items_sha256')}, not {sha}")
        rows = x1._read_jsonl(d / "scores.jsonl")
        if any(r["id"] not in ids for r in rows):
            raise SystemExit(f"{d}: scores for items outside the arm's items")
        tx[d.name] = rows
    return items, tx


def per_env(items: list[dict], tx: dict, env: str, b: int = x1.B) -> dict:
    a = x1.analyse(items, {}, tx, b=b)
    keep = READOUTS[env]
    res = {"n_pairs": a["n_pairs"], "n_mention_matched": a["n_mention_matched"], "n_games": a["n_games"],
           "readouts": list(keep), "models": {}}
    for m, node in a.get("tx", {}).items():
        res["models"][m] = {
            "completeness": x1.completeness(tx[m], items, "tx"),
            "competence_on_original_failures_descriptive": node.get("competence"),
            "cells": {cmp_: {rd: c for rd, c in cells.items() if rd in keep}
                      for cmp_, cells in node.get("cells", {}).items()},
            "role": {CMP: "X2 primary population (descriptive in this arm)",
                     "vs_failure": "descriptive secondary (twin against original failure)"}}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x2.analysis_tx")
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    res = {"workstream": "X2-D1", "format": "F2-tx", "design": "notes/research/x2_d1_tx_design.md",
           "all_readings": "descriptive", **x1.provenance(), "seed": 20261207, "per_item_set": {}}
    for env in ("textworld", "alfworld"):
        items, tx = load(root, env)
        res["per_item_set"][env] = per_env(items, tx, env)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print({e: sorted(v["models"]) for e, v in res["per_item_set"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
