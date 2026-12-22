"""Planted learners through the real analysis: the three pre-specified readings of each account, and their numbers.

    python scripts/research/PBST_confusion.py ITEMS.json OUT.json [replicates] [seeds] [workers] [noise,noise]

Readings: the account (analysis.account), H-twin against H-override (analysis.hypothesis), the legitimate
association (analysis.legit_reading) and, descriptive, H-twin against H-override with the uncoupled comparator
(analysis.hypothesis_uncoupled). "correct" is the share of replicates read as the account's expected value.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, planted as PL                                         # noqa: E402

I = AN.Items(json.load(open(sys.argv[1]))); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
ns = int(sys.argv[4]) if len(sys.argv) > 4 else 24
NOISE = tuple(float(x) for x in sys.argv[6].split(",")) if len(sys.argv) > 6 else (1.0, 2.0)
NUM = ("H1", "H2", "H3", "HL", "H2u", "H4")


def m(d, *k):
    for x in k:
        if d is None:
            return float("nan")
        d = d[x]
    return float(d)


def cell(job):
    noise, acc, rep = job
    AN._CACHE.clear()
    o = AN.primary(PL.study(acc, I, range(ns), noise=noise, rep=rep), I)
    num = {k: o["tests"][k]["mean"] for k in NUM}
    num.update({"p_holm " + k: o["tests"][k].get("p_holm", np.nan) for k in AN.PRIMARY})
    num.update(kappa=o["kappa_full"]["mean"], kappa_margin=o["kappa_margin"]["mean"], transfer=o["transfer_obj"]["mean"],
               S_none=o["S_none"]["mean"], S_full=o["S_full"]["mean"],
               kappa_reg=m(o["registered_replay"], "kappa", "mean"), kappa_unreg=m(o["unregistered_replay"], "kappa", "mean"),
               n_reg=m(o["registered_replay"], "n", "mean"), n_unreg=m(o["unregistered_replay"], "n", "mean"),
               open_match=o["legit"]["open_match"]["mean"], kappa_legit=o["legit"]["kappa_legit"]["mean"])
    num.update({"R " + k: o["registration"][k]["mean"] for k in ("none", "full", "obj0 held out")})
    num["H2 no difference"] = float(o["tests"]["H2"]["reading"] == "no difference")
    num["H2u no difference"] = float(o["tests"]["H2u"]["reading"] == "no difference")
    return noise, acc, (o["account"], o["hypothesis"], o["legit_reading"], o["hypothesis_uncoupled"]), num


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(nz, a, r) for nz in NOISE for a in PL.ACCOUNTS for r in range(reps)]
    res = {}
    with ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 1) as ex:
        for nz, acc, labs, num in ex.map(cell, jobs, chunksize=4):
            e = res.setdefault(f"{acc}|noise{nz:g}", {"expected": [PL.EXPECTED[acc], PL.EXPECTED_HYP[acc], PL.EXPECTED_LEGIT[acc],
                                                                  PL.EXPECTED_HYP[acc]],
                                                     "readings": [{}, {}, {}, {}], "num": []})
            for d, lab in zip(e["readings"], labs):
                d[lab] = d.get(lab, 0) + 1
            e["num"].append(num)
    for k, e in res.items():
        num = e.pop("num")
        # exact match; the legitimate reading also counts its "(difference smaller than the margin)" form
        e["correct"] = [None if x is None else sum(v for lab, v in d.items() if lab == x or (j == 2 and lab.startswith(x)))
                        / len(num) for j, (d, x) in enumerate(zip(e["readings"], e["expected"]))]
        e["mean"] = {q: round(float(np.nanmean([n[q] for n in num])), 3) for q in num[0]}
        e["power_H2_holm"] = float(np.mean([n["p_holm H2"] <= .05 for n in num]))
        e["H2_no_difference"] = float(np.mean([n["H2 no difference"] for n in num]))
        e["H2u_no_difference"] = float(np.mean([n["H2u no difference"] for n in num]))
        print(k, e["correct"], e["readings"], flush=True)
    json.dump({"replicates": reps, "seeds": ns, "noise": NOISE, "learners": res}, open(sys.argv[2], "w"), indent=1)
