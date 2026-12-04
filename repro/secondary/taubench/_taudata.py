"""Load repro/secondary/taubench/data/ into the in-memory items and score records the τ analysis functions read.

Standard library only; imports no project code, so a worker can put any code version first on sys.path.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
PRESENT = "present"  # stands in for a text field (task line, witness call) that the item has; only its presence is read


def _rows(name: str) -> list[dict]:
    with gzip.open(DATA / name, "rb") as f:
        return list(csv.DictReader(io.StringIO(f.read().decode("utf-8"))))


def _tri(v: str):
    return None if v == "" else v == "1"


def items() -> list[dict]:
    """The τ scoring set (main-pool generated items, then natural items) in the analysis's order. Text fields the
    analysis only tests for presence are set to PRESENT or None; item_hash is the hash of the original item text."""
    out = []
    for r in _rows("items.csv.gz"):
        t = {"id": r["item"], "user_id": r["user"], "source": r["source"], "main_pool": _tri(r["main_pool"]),
             "status_matched": _tri(r["status_matched"]), "cls": r["cls"], "swapped_achievable": _tri(r["swapped_achievable"]),
             "witness_checker": r["witness_checker"] or None, "target_product_id": r["target_product"] or None,
             "_item_hash": r["item_hash"], "_arm_rules_only": r["arm_rules_only"] == "1", "_arm_matched": r["arm_matched"] == "1"}
        for k in ("task_swapped", "task_mention_aligned", "task_mention_swapped", "aligned_witness", "witness_output",
                  "witness_failure"):
            t[k] = PRESENT if r[f"has_{k}"] == "1" else None
        out.append(t)
    return out


def auth_order() -> list[tuple[str, bool]]:
    return [(r["item"], r["comprehension"] == "1") for r in _rows("auth_items.csv.gz")]


def scores(name: str, item_hash: dict[str, str]) -> list[dict]:
    """Score records in file order, with L = logp_plus - logp_minus (equal to the stored L for every record)."""
    out = []
    for r in _rows(name):
        lp, lm = float(r["logp_plus"]), float(r["logp_minus"])
        s = {"model": r["model"], "transition_id": r["item"], "arm": r["arm"], "action": r["action"], "readout": r["readout"],
             "condition": r["condition"], "L": lp - lm, "logp_plus": lp, "logp_minus": lm,
             "seconds": float(r["seconds"]) if r["seconds"] else None,
             "item_hash": r["item_hash"] or item_hash[r["item"]]}
        if r["readout"] == "full":
            s.update({"logp_first_plus": float(r["logp_first_plus"]), "logp_first_minus": float(r["logp_first_minus"]),
                      "n_tokens_plus": int(r["n_tokens_plus"]), "n_tokens_minus": int(r["n_tokens_minus"])})
        else:
            s.update({"logp_first_plus": lp, "logp_first_minus": lm, "n_tokens_plus": 1, "n_tokens_minus": 1})
        if r["prompt_tokens"]:
            s["prompt_tokens"] = int(r["prompt_tokens"])
        out.append(s)
    return out


def configs() -> dict:
    return json.loads((DATA / "configs.json").read_text(encoding="utf-8"))
