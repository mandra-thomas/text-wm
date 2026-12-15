"""Planted learners through the real analysis: predictions of each account and the confusion matrix.

    python scripts/research/PBST_confusion.py ITEMS.json OUT.json [replicates] [seeds]
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, planted as PL                                         # noqa: E402

I = AN.Items(json.load(open(sys.argv[1]))); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20; ns = int(sys.argv[4]) if len(sys.argv) > 4 else 24


def cell(job):
    noise, acc, rep = job
    AN._CACHE.clear()
    o = AN.primary(PL.study(acc, I, range(ns), noise=noise, rep=rep), I)
    num = {k: o["tests"][k]["mean"] for k in ("H1", "H2", "H3", "H4")}
    num.update(kappa=o["kappa_full"]["mean"], kappa_margin=o["kappa_margin"]["mean"], transfer=o["transfer_obj"]["mean"],
               S_none=o["S_none"]["mean"], S_full=o["S_full"]["mean"],
               dp_reg=o["registered_full"]["dp_set"]["mean"] if o["registered_full"] else float("nan"))
    num.update({"R " + k: o["registration"][k]["mean"] for k in ("none", "full", "obj0 held out")})
    return noise, acc, o["account"], num


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(nz, a, r) for nz in (1.0, 2.0) for a in PL.ACCOUNTS for r in range(reps)]
    res = {}
    with ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 1) as ex:
        for nz, acc, lab, num in ex.map(cell, jobs):
            e = res.setdefault(f"{acc}|noise{nz:g}", {"expected": PL.EXPECTED[acc], "readings": {}, "num": []})
            e["readings"][lab] = e["readings"].get(lab, 0) + 1; e["num"].append(num)
    for k, e in res.items():
        num = e.pop("num"); e["correct"] = e["readings"].get(e["expected"], 0) / len(num)
        e["mean"] = {q: round(float(np.nanmean([n[q] for n in num])), 3) for q in num[0]}
        print(k, e["correct"], e["readings"], e["mean"], flush=True)
    json.dump({"replicates": reps, "seeds": ns, "learners": res}, open(sys.argv[2], "w"), indent=1)
