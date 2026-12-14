"""X1 smoke readout (x1_design.md section 7a): competence, masses, lengths and timing ONLY. It reads neutral-line
scores only (arm "absent" / "yn_absent" in F1, condition "neutral" in F2) for the readout; aligned and swapped scores
are only counted and checked for finiteness, never compared, so no goal contrast can be computed here.

    python scripts/research/x1_smoke_readout.py X1_ROOT --items ITEMS.jsonl --items-sha SHA --limit 10 \
        [--gate GATE.json --expect-chat a:b --expect-tx c:d]

With --gate it writes the smoke gate the full GPU job requires (X1-D3; single writer: this CPU step). X1-D4 (review
M1): pass is true only if every expected F1 model and F2 checkpoint has exactly the expected records for the v2 items
and the smoke limit (F1: items x 6 arms; F2: one record per item with all three conditions), every value is finite, and
every run_meta records the same items SHA-256. The gate records the commit and the model lists; the full job refuses
any model not listed.
"""
import argparse
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research import x1  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--items", required=True)
ap.add_argument("--items-sha", required=True)
ap.add_argument("--limit", type=int, default=10)
ap.add_argument("--gate")
ap.add_argument("--expect-chat", default="")
ap.add_argument("--expect-tx", default="")
args = ap.parse_args()
root = Path(args.root) / "smoke"
items = x1._limit(x1.scored_items(x1.load_items(args.items, args.items_sha)), args.limit)
want_chat = {(t["id"], a) for t in items for a in x1.ARMS}
want_tx = {t["id"] for t in items}


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


out, problems = {}, []
for d in sorted((root / "chat").glob("*")) if (root / "chat").exists() else []:
    rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((d / "run_meta.json").read_text())
    have = {(r["transition_id"], r["condition"]) for r in rows}
    finite = all(fin(r["L"]) and fin(r["L_first"]) and fin(r["first_mass"]) for r in rows)
    neu = [r for r in rows if r["condition"] == "absent"]
    yn = [r for r in rows if r["condition"] == "yn_absent"]
    rec = {"n_records": len(rows), "n_expected": len(want_chat),
           "complete": have == want_chat and len(rows) == len(want_chat), "all_finite": finite,
           "items_sha256": meta["items_sha256"], "gpu": meta["gpu"], "commit": meta["commit"],
           "neutral_full_auc_twins_vs_failures": auc([r["L"] for r in neu if r["item_set"] == "twin"],
                                                     [r["L"] for r in neu if r["item_set"] == "failure"]),
           "neutral_full_auc_twins_vs_mention_matched": auc([r["L"] for r in neu if r["item_set"] == "twin"],
                                                            [r["L"] for r in neu if r["item_set"] == "mfail"]),
           "neutral_first_token_mass_median": st.median(r["first_mass"] for r in neu) if neu else None,
           "neutral_yn_mass_median": st.median(r["first_mass"] for r in yn) if yn else None,
           "success_text_tokens_median": st.median(r["n_tokens_plus"] for r in neu) if neu else None}
    out[f"chat/{d.name}"] = rec
    if not (rec["complete"] and finite and meta["items_sha256"] == args.items_sha):
        problems.append(f"chat/{d.name}")
for d in sorted((root / "tx").glob("*")) if (root / "tx").exists() else []:
    rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((d / "run_meta.json").read_text())
    full = lambda c: sum(c["obs"]["tok_lp"]) - sum(c["fail"]["tok_lp"])
    ok_rows = [r for r in rows if set(r["scores"]) >= set(x1.TX_CONDS)
               and all(fin(v) for c in r["scores"].values() for k in ("obs", "fail") for v in c[k]["tok_lp"])]
    neu = [(r["item_set"], r["scores"]["neutral"]) for r in ok_rows]
    rec = {"n_items": len(rows), "n_expected": len(want_tx),
           "complete": {r["id"] for r in ok_rows} == want_tx and len(rows) == len(want_tx),
           "all_finite": len(ok_rows) == len(rows), "items_sha256": meta["items_sha256"], "gpu": meta["gpu"],
           "commit": meta["commit"], "doc_start_substituted": meta.get("doc_start_token_substituted"),
           "neutral_full_auc_twins_vs_failures": auc([full(c) for s, c in neu if s == "twin"],
                                                     [full(c) for s, c in neu if s == "failure"]),
           "neutral_first_mass_median": st.median(math.exp(c["obs"]["lp_first"]) + math.exp(c["obs"]["lp_nothing"])
                                                  for _, c in neu) if neu else None,
           "prompt_tokens_median": st.median(c["obs"]["n_prompt"] for _, c in neu) if neu else None}
    out[f"tx/{d.name}"] = rec
    if not (rec["complete"] and rec["all_finite"] and meta["items_sha256"] == args.items_sha):
        problems.append(f"tx/{d.name}")
print(json.dumps(out, indent=1))
if args.gate:
    chat_models = [m for m in args.expect_chat.split(":") if m]
    tx_models = [m for m in args.expect_tx.split(":") if m]
    exp = [f"chat/{m}" for m in chat_models] + [f"tx/{m}" for m in tx_models]
    missing = [k for k in exp if k not in out]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    gate = {"pass": not missing and not [p for p in problems if p in exp], "missing": missing, "problems": problems,
            "items_sha256": args.items_sha, "limit": args.limit, "chat_models": chat_models, "tx_models": tx_models,
            "commit": commit, "readout": out}
    Path(args.gate).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.gate + ".tmp")
    tmp.write_text(json.dumps(gate, indent=1) + "\n")
    tmp.replace(args.gate)
    print("gate pass:", gate["pass"])
