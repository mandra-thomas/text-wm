"""Planted-score check of the confidence-matched depth contrast at main size (design section 5.2, version 3): the share
of runs in which the analysis reads the wrong one of the reasoning-budget and uncertainty accounts. CPU; no model.
Item goal effects have a standard deviation equal to their mean (a standardized effect near 1, as ALFWorld's C1).

    python scripts/research/syn_matchsim.py --runs 10 --out notes/research/syn_matchsim.json
"""
import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.syn import analysis as A, items as I, simulate as SIM  # noqa: E402

FAM = ("familiar", "arbitrary", "counter")
comp = lambda x: {f"{f}|D2": x for f in FAM}
TRUTHS = {
    "uncertainty only, moderate overlap": {"uncertainty_slope": 0.6, "competence": comp(0.6), "c": 3.0, "item_sd": 1.2},
    "uncertainty only, little overlap": {"uncertainty_slope": 0.6, "competence": comp(0.4), "c": 4.0, "item_sd": 1.2},
    "budget (depth ratio 1.6), moderate overlap": {"depth": {"D0": 1.0, "D2": 1.6, "D3": 1.6}, "competence": comp(0.6),
                                                   "c": 3.0, "item_sd": 1.2},
    "no change, moderate overlap": {"competence": comp(0.6), "c": 3.0, "item_sd": 1.2},
}
ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--out", required=True)
a = ap.parse_args()
items = I.build(I.specs("main"), "test")
out = {}
for name, tr in TRUTHS.items():
    bud, unc, lab, est, dlab = Counter(), Counter(), Counter(), [], Counter()
    for r in range(a.runs):
        tmp = Path(tempfile.mkdtemp())
        data = {}
        for k in ("qwen3-8b", "olmo2-7b-instruct"):
            SIM.write_scores(tmp, "main", k, items, {**tr, "eff_sd": 1.0}, seed=100 + r)
            v, ms, _ = A.load_scores(tmp, "main", k)
            data[k] = (v, ms)
        met = A.analyse(items, data, b=600)
        bud[met["accounts"].get("budget", "not read")] += 1
        unc[met["accounts"].get("uncertainty", "not read")] += 1
        dlab[met["design_family"]["D"]["label"]] += 1
        lab[met["design_family"]["Db"]["label"]] += 1
        if "summary" in met["design_family"]["Db"]:
            est.append(met["design_family"]["Db"]["summary"]["est"])
    out[name] = {"runs": a.runs, "D_label": dict(dlab), "Db_label": dict(lab), "budget": dict(bud),
                 "uncertainty": dict(unc), "Db_estimates": [round(x, 3) for x in est]}
    print(name, out[name], flush=True)
Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
