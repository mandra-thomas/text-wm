"""X2 smoke readout (x2_design.md section 10): competence, masses, lengths and timing only, from neutral-line scores;
aligned and swapped scores are only counted and checked for finiteness. Writes the smoke gate the full GPU job needs
(single writer: this CPU step): pass only if every expected model has exactly the expected records (pairs, their
mention-matched failures and completing items, x 6 arms) with finite values and the right items SHA-256. The gate
records the commit and the model list; the full job refuses a different commit or an unlisted model.

    python scripts/research/x2_smoke_readout.py ENV_ROOT --items F --items-sha S --limit 10 --gate G --expect-chat a:b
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
from wf.research.x2.score import scored_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
ap.add_argument("--limit", type=int, default=10); ap.add_argument("--gate", required=True)
ap.add_argument("--expect-chat", required=True)
a = ap.parse_args()
all_items = x1.load_items(a.items, a.items_sha)
items = scored_for(all_items, a.limit)
n_full = len(scored_for(all_items, None)) * len(x1.ARMS)  # records in this item set's full run, per model
WALL_H = 4.0  # x2_gpu.sbatch --time
want = {(t["id"], arm) for t in items for arm in x1.ARMS}
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
out, problems = {}, []
for d in sorted((Path(a.root) / "smoke" / "chat").glob("*")):
    rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((d / "run_meta.json").read_text())
    have = {(r["transition_id"], r["condition"]) for r in rows}
    neu = [r for r in rows if r["condition"] == "absent"]
    auc = lambda pos, neg: (sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos) * len(neg))
                            if pos and neg else None)
    rec = {"n_records": len(rows), "n_expected": len(want), "complete": have == want and len(rows) == len(want),
           "all_finite": all(fin(r["L"]) and fin(r["first_mass"]) for r in rows), "items_sha256": meta["items_sha256"],
           "gpu": meta["gpu"], "commit": meta["commit"], "fewshot_sha256": meta.get("fewshot_sha256"),
           "neutral_full_auc_twins_vs_mention_matched": auc([r["L"] for r in neu if r["item_set"] == "twin"],
                                                            [r["L"] for r in neu if r["item_set"] == "mfail"]),
           "neutral_yn_mass_median": st.median(r["first_mass"] for r in rows if r["condition"] == "yn_absent") if rows else None,
           "success_text_tokens_median": st.median(r["n_tokens_plus"] for r in neu) if neu else None}
    tim = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "timing.jsonl").exists() else []
    if tim:
        n_s = sum(t["n_scored"] for t in tim)
        per = sum(t["score_s"] for t in tim) / n_s if n_s else None
        load = max(t["load_and_checks_s"] for t in tim)
        proj_h = (load + per * n_full) / 3600 if per else None
        rec["timing"] = {"s_per_record": per, "load_and_checks_s": load, "n_full_records": n_full,
                         "projected_full_h": proj_h, "over_wall_time": bool(proj_h and proj_h > WALL_H)}
    else:
        rec["timing"] = None
        problems.append(d.name + ": no timing")
    out[d.name] = rec
    if not (rec["complete"] and rec["all_finite"] and rec["items_sha256"] == a.items_sha):
        problems.append(d.name)
print(json.dumps(out, indent=1))
models = [m for m in a.expect_chat.split(":") if m]
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
gate = {"pass": all(m in out for m in models) and not [p for p in problems if p in models],
        "missing": [m for m in models if m not in out], "problems": problems, "items_sha256": a.items_sha,
        "limit": a.limit, "chat_models": models, "commit": commit, "readout": out}
tmp = Path(a.gate + ".tmp")
tmp.write_text(json.dumps(gate, indent=1) + "\n")
tmp.replace(a.gate)
print("gate pass:", gate["pass"])
proj = {m: r["timing"]["projected_full_h"] for m, r in out.items() if r.get("timing")}
print("projected full-run GPU-h per model:", json.dumps(proj), "sum:", round(sum(v for v in proj.values() if v), 2),
      "over the 4 h wall time:", [m for m, r in out.items() if r.get("timing") and r["timing"]["over_wall_time"]])
