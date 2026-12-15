"""Planted learners through the real analysis: predictions of each account and the confusion matrix.

    python scripts/research/PBST_confusion.py ITEMS.json OUT.json [replicates] [seeds]
"""
import json, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, planted as PL                                         # noqa: E402

I = AN.Items(json.load(open(sys.argv[1]))); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20; ns = int(sys.argv[4]) if len(sys.argv) > 4 else 24
res = {}
for noise in (1.0, 2.0):
    for acc in PL.ACCOUNTS:
        c, num = collections.Counter(), collections.defaultdict(list)
        for rep in range(reps):
            AN._CACHE.clear()
            o = AN.primary(PL.study(acc, I, range(ns), noise=noise, rep=rep), I)
            c[o["account"]] += 1
            for k in ("H1", "H2", "H3", "H4"):
                num[k].append(o["tests"][k]["mean"])
            num["kappa"].append(o["kappa_full"]["mean"]); num["transfer"].append(o["transfer_obj"]["mean"])
            for k in ("none", "full", "obj0 held out"):
                num["R " + k].append(o["registration"][k]["mean"])
            num["S_none"].append(o["S_none"]["mean"]); num["S_full"].append(o["S_full"]["mean"])
        res[f"{acc}|noise{noise:g}"] = {"readings": dict(c), "mean": {k: round(float(np.mean(v)), 3) for k, v in num.items()}}
        print(noise, acc, dict(c), res[f"{acc}|noise{noise:g}"]["mean"], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
