"""X1 smoke readout (x1_design.md section 7a): competence, masses, lengths and timing ONLY. It reads neutral-line
scores only (arm "absent" / "yn_absent" in F1, condition "neutral" in F2); aligned and swapped scores in the same
files are skipped unread, so no goal contrast can be computed here.

    python scripts/research/x1_smoke_readout.py X1_ROOT [--gate GATE.json --items-sha SHA --expect-chat a:b --expect-tx c:d]

With --gate it also writes the smoke gate the full GPU job requires (deviation X1-D3; single writer: this CPU step):
pass is true only if every expected model and checkpoint finished its smoke scores with no missing value.
"""
import json
import statistics as st
import sys
from pathlib import Path

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--gate")
ap.add_argument("--items-sha")
ap.add_argument("--expect-chat", default="")
ap.add_argument("--expect-tx", default="")
args = ap.parse_args()
root = Path(args.root) / "smoke"


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


out = {}
for d in sorted((root / "chat").glob("*")):
    rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    neu = [r for r in rows if r["condition"] == "absent"]
    yn = [r for r in rows if r["condition"] == "yn_absent"]
    meta = json.loads((d / "run_meta.json").read_text())
    out[f"chat/{d.name}"] = {
        "n_records": len(rows), "gpu": meta["gpu"], "commit": meta["commit"],
        "neutral_full_auc_twins_vs_failures": auc([r["L"] for r in neu if r["item_set"] == "twin"],
                                                  [r["L"] for r in neu if r["item_set"] == "failure"]),
        "neutral_full_auc_twins_vs_mention_matched": auc([r["L"] for r in neu if r["item_set"] == "twin"],
                                                         [r["L"] for r in neu if r["item_set"] == "mfail"]),
        "items_sha256": meta["items_sha256"], "all_finite": all(r["L"] == r["L"] for r in rows),
        "neutral_first_token_mass_median": st.median(r["first_mass"] for r in neu) if neu else None,
        "neutral_yn_mass_median": st.median(r["first_mass"] for r in yn) if yn else None,
        "success_text_tokens_median": st.median(r["n_tokens_plus"] for r in neu) if neu else None}
for d in sorted((root / "tx").glob("*")):
    rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((d / "run_meta.json").read_text())
    full = lambda c: sum(c["obs"]["tok_lp"]) - sum(c["fail"]["tok_lp"])
    neu = [(r["item_set"], r["scores"]["neutral"]) for r in rows]
    import math
    out[f"tx/{d.name}"] = {
        "n_items": len(rows), "gpu": meta["gpu"], "commit": meta["commit"],
        "doc_start_substituted": meta.get("doc_start_token_substituted"),
        "neutral_full_auc_twins_vs_failures": auc([full(c) for s, c in neu if s == "twin"],
                                                  [full(c) for s, c in neu if s == "failure"]),
        "neutral_first_mass_median": st.median(math.exp(c["obs"]["lp_first"]) + math.exp(c["obs"]["lp_nothing"])
                                               for _, c in neu) if neu else None,
        "prompt_tokens_median": st.median(c["obs"]["n_prompt"] for _, c in neu) if neu else None}
print(json.dumps(out, indent=1))
if args.gate:
    exp = [f"chat/{m}" for m in args.expect_chat.split(":") if m] + [f"tx/{m}" for m in args.expect_tx.split(":") if m]
    missing = [k for k in exp if k not in out]
    bad = [k for k, v in out.items() if k.startswith("chat/") and (not v.get("all_finite") or v["items_sha256"] != args.items_sha)]
    gate = {"pass": not missing and not bad, "missing": missing, "bad": bad, "items_sha256": args.items_sha,
            "readout": out}
    Path(args.gate).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.gate + ".tmp")
    tmp.write_text(json.dumps(gate, indent=1) + "\n")
    tmp.replace(args.gate)
    print("gate pass:", gate["pass"])
