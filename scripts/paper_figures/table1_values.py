"""Table 1 of the course report, rows 2-5 (two-candidate readout) and row 7 (yes/no flips): standardized effect mean(Delta)/SD(Delta), share of
items with Delta > 0, change in the success reply's share of the two replies' probability (percentage points), and the
share of items whose preferred reply flips to success, recomputed from the stored headline scores
(rq2_score/shard_*/scoring.jsonl in repro/rq2-headline-inputs.tar.gz) and compared with the committed forensic-audit
metrics (notes/qwen_effect_audit_forensic_metrics.json, models.<model>.scale.L), whose formulas this repeats
(scripts/qwen_audit/analyze.py, function scale). Point estimates only; the intervals come from that audit's game bootstrap.
Usage, after unpacking the archive into runs/ (README, "Reproduce the headline result"):
    python scripts/paper_figures/table1_values.py runs
Exits non-zero if any value differs from the committed one by more than 1e-12 relative."""
import collections
import glob
import json
import math
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
L = collections.defaultdict(dict)
for f in sorted(glob.glob(root + "/rq2_score/*/scoring.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["condition"] in ("aligned", "swapped"):
            L[r["model"]][(r["transition_id"], r["condition"])] = r["L"]
committed = json.load(open("notes/qwen_effect_audit_forensic_metrics.json", encoding="utf-8"))["models"]
sig = lambda x: 1.0 / (1.0 + np.exp(-x))
bad = 0
for run_model, model in (("qwen3-8b-fewshot", "qwen3-8b"), ("llama3.1-8b-fewshot", "llama3.1-8b")):
    ids = sorted({k[0] for k in L[run_model]})
    xa = np.array([L[run_model][(i, "aligned")] for i in ids])
    xb = np.array([L[run_model][(i, "swapped")] for i in ids])
    dx = xa - xb
    got = {"dz": float(dx.mean() / dx.std(ddof=1)), "share_delta_pos": float((dx > 0).mean()),
           "dsigma_pp": float(100 * (sig(xa) - sig(xb)).mean()), "sign_up": float(((xb < 0) & (xa > 0)).mean())}
    ref = committed[model]["scale"]["L"]
    for k, v in got.items():
        ok = math.isclose(v, ref[k], rel_tol=1e-12, abs_tol=0.0)
        bad += not ok
        print(f"{'MATCH' if ok else 'MISMATCH'} {model} n={len(ids)} {k} = {v:.6f} (committed {ref[k]:.6f})")
# Row 7, yes/no answers flipped from No to Yes on the same 4,666 failures, from the yes/no scores stored with the
# secondary per-item data (repro/secondary/alfworld-readouts/data/rq1v_score.csv.gz; yes/no log-odds in column L).
import csv, gzip, os
yn_path = "repro/secondary/alfworld-readouts/data/rq1v_score.csv.gz"
if os.path.exists(yn_path):
    yn = collections.defaultdict(dict)
    with gzip.open(yn_path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["condition"] in ("yn_aligned", "yn_swapped"):
                yn[r["model"]][(r["transition_id"], r["condition"])] = float(r["L"])
    for run_model, model in (("qwen3-8b-fewshot", "qwen3-8b"), ("llama3.1-8b-fewshot", "llama3.1-8b")):
        ids = sorted({k[0] for k in L[run_model]})
        ya = np.array([yn[run_model][(i, "yn_aligned")] for i in ids])
        yb = np.array([yn[run_model][(i, "yn_swapped")] for i in ids])
        v = float(((yb <= 0) & (ya > 0)).mean())
        ref = committed[model]["yes_no"]["scale"]["flip_no_to_yes"]
        ok = math.isclose(v, ref, rel_tol=1e-12, abs_tol=0.0)
        bad += not ok
        print(f"{'MATCH' if ok else 'MISMATCH'} {model} n={len(ids)} yes/no flip_no_to_yes = {v:.6f} (committed {ref:.6f})")
else:
    print("yes/no flips not recomputed:", yn_path, "not found")
print("table1_values:", "MATCH" if not bad else f"{bad} MISMATCH")
sys.exit(1 if bad else 0)
