"""X2-D1 smoke readout and gate (notes/research/x2_d1_tx_design.md): counts, finiteness, the neutral-line full-score AUC
(twin against mention-matched failure), lengths and timing only. The gate passes only if every listed model has, in
BOTH item sets, exactly one record per expected item (the first `limit` pairs of the arm's items: failure, twin,
mention-matched failure) with all three task lines and both continuations, every value finite, and run records
matching the items SHA-256. Single writer of gates/smoke_gate_tx.json; the full GPU job refuses another commit, other
items or an unlisted model.

    python scripts/research/x2_tx_smoke_readout.py --root X2_ROOT --limit 10 --models a:b --gate G
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research import x1  # noqa: E402
from wf.research.x2.score_tx import TX_CONDS, select  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--limit", type=int, default=10)
ap.add_argument("--models", required=True); ap.add_argument("--gate", required=True)
a = ap.parse_args()
root = Path(a.root)
models = [m for m in a.models.split(":") if m]
WALL_H = 3.0  # x2_tx.sbatch --time
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
out, problems, shas, n_full = {}, [], {}, {}
_git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
TAG = _git("describe", "--tags", "--match", "research-X2-D1-frozen-*", "--abbrev=0", "HEAD")
TAG_COMMIT = _git("rev-list", "-n", "1", TAG) if TAG else ""
if not TAG_COMMIT:
    problems.append("no X2-D1 freeze tag at or below HEAD")
for env in ("textworld", "alfworld"):
    sha = (root / "items" / f"items_x2_{env}.sha256").read_text().strip()
    shas[env] = sha
    allit = select(x1.load_items(str(root / "items" / f"items_x2_{env}.jsonl"), sha), env)
    n_full[env] = len(allit)
    want = {t["id"]: t["item_set"] for t in x1._limit(allit, a.limit)}
    for m in models:
        d = root / env / "smoke" / "tx" / m
        rec = {"n_expected": len(want)}
        if not (d / "scores.jsonl").exists():
            problems.append(f"{env}/{m}: no scores"); out.setdefault(m, {})[env] = rec; continue
        rows = [json.loads(x) for x in (d / "scores.jsonl").read_text().splitlines() if x.strip()]
        meta = json.loads((d / "run_meta.json").read_text())
        ids = [r["id"] for r in rows]
        complete = sorted(ids) == sorted(want) and all(
            set(r["scores"]) == set(TX_CONDS) and all(set(r["scores"][c]) == {"obs", "fail"} for c in TX_CONDS)
            for r in rows)
        finite = all(fin(v) for r in rows for c in r["scores"].values() for k in c.values()
                     for v in [k["lp_first"]] + k["tok_lp"])
        vals = x1.tx_values(rows)
        full = vals.get("full", {})
        tw = [full[(i, "absent")] for i, s in want.items() if s == "twin" and (i, "absent") in full]
        mf = [full[(i, "absent")] for i, s in want.items() if s == "mfail" and (i, "absent") in full]
        auc = (sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in tw for n in mf) / (len(tw) * len(mf))
               if tw and mf else None)
        tim = [json.loads(x) for x in (d / "timing.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "timing.jsonl").exists() else []
        n_i = sum(t["n_items"] for t in tim)
        per = sum(t["score_s"] for t in tim) / n_i if n_i else None
        load = max((t["load_s"] for t in tim), default=None)
        rec.update({"n_records": len(rows), "complete": complete, "all_finite": finite,
                    "items_sha256": meta["items_sha256"], "commit": meta["commit"], "gpu": meta["gpu"],
                    "neutral_full_auc_twins_vs_mention_matched": auc,
                    "prompt_tokens_median": sorted(r["scores"]["neutral"]["obs"]["n_prompt"] for r in rows)[len(rows) // 2]
                    if rows else None,
                    "s_per_item": per, "load_s": load, "n_full_items": n_full[env],
                    "projected_full_h": (load + per * n_full[env]) / 3600 if per is not None and load is not None else None})
        if not (complete and finite and meta["items_sha256"] == sha):
            problems.append(f"{env}/{m}")
        if meta["commit"] != TAG_COMMIT:  # review X2-D1/X2N, M5: the scores come from the tag's commit
            problems.append(f"{env}/{m}: scored at {meta['commit'][:7]}, not the freeze tag's commit")
        out.setdefault(m, {})[env] = rec
print(json.dumps(out, indent=1))
proj = {m: sum((out[m][e].get("projected_full_h") or 0) for e in out[m]) for m in out}
commit = _git("rev-parse", "HEAD")
gate = {"pass": not problems and all(m in out for m in models), "problems": problems, "items_sha256": shas,
        "limit": a.limit, "models": models, "commit": commit, "tag": TAG, "tag_commit": TAG_COMMIT, "projected_full_gpu_h_per_model": proj,
        "over_wall_time": [m for m, h in proj.items() if h > WALL_H], "readout": out}
tmp = Path(a.gate + ".tmp")
tmp.write_text(json.dumps(gate, indent=1) + "\n")
tmp.replace(a.gate)
print("gate pass:", gate["pass"], "projected GPU-h per model:", json.dumps(proj), "sum:", round(sum(proj.values()), 2))
