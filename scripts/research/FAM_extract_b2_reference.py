"""Extract B2's per-run OLMo-2-1B values that FAM compares with (notes/research/FAM_design.md, section 7) from B2's
frozen metrics file, into a small committed JSON. Read only; CPU; run once before the FAM freeze.

    python scripts/research/FAM_extract_b2_reference.py /storage/ice1/2/1/gmat3/research/B2/analysis/B2_metrics.json OUT.json
"""
import hashlib
import json
import sys

src, out = sys.argv[1], sys.argv[2]
m = json.load(open(src))
KEYS = [f"{p}_{t}" for t in ("retry", "locked", "carried", "elsewhere", "certain") for p in ("G", "Gp", "pal", "pneu",
                                                                                             "flip_up", "flip_down")]
KEYS += [f"G_{t}_twin" for t in ("retry", "locked", "carried", "elsewhere")]
KEYS += [f"R_{t}" for t in ("retry", "locked", "carried", "elsewhere")]
KEYS += ["E", "Ep", "G_und", "sighting_p", "sighting_exact", "median_mass", "auc_neutral_unsettled_vs_settled",
         "kl_int_neutral", "kl_insupport", "kl_share_removed", "n_nonfinite"]
runs = {}
for k, r in m["runs"].items():
    gen, arm, seed = k.split("|")
    if arm not in ("P", "PR", "S", "PRm") or not r.get("metrics"):
        continue
    runs[k] = {"competence": r["competence"], "done": r["done"],
               "metrics": {x: r["metrics"].get(x) for x in KEYS if r["metrics"].get(x) is not None}}
res = {"source": src, "source_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
       "source_code_commit": m.get("code_commit"), "lr": m.get("lr"), "probes_sha": m.get("probes_sha"),
       "runs": runs}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
print(len(runs), "runs;", res["source_sha256"])
