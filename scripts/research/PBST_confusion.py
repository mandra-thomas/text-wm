"""Planted learners through the real analysis (design, sections 8.2 to 8.5): confusion tables, HL's bias bound b and the
seed count, by rules written before this was run (design, section 8.0).

    python scripts/research/PBST_confusion.py run ITEMS.json OUT_DIR [--reps 20] [--seeds 32,48,64] [--noise 1,1.5,2]
                                              [--workers 24]
    python scripts/research/PBST_confusion.py decide OUT_DIR

`run` writes OUT_DIR/raw_seeds{N}.json per seed count (the tests of every replicate, saved when the seed count is done,
so a stopped job keeps the finished counts). `decide` applies the rules and writes OUT_DIR/confusion2_seeds{N}.json and
OUT_DIR/decision.json:

- b = the largest |mean HL| over the replicates of the learners B_LEARNERS, at noise 1 and 2 and every seed count,
  rounded up to a multiple of 0.05 (at least 0.05). If b > HL_SECONDARY_ABOVE, HL leaves the Holm family (it is read
  as a secondary test, unadjusted, with the same b); the family is then H2, HU.
- The seed count = the smallest of the seed counts at which every no-override learner (NO_OVERRIDE) is read correctly
  on H-twin against H-override (analysis.hypothesis) in at least POWER of the replicates at noise 1. If none does, the
  largest count is used and the decision says that no count reached POWER.

Readings: the account, H-twin against H-override, the legitimate association and (descriptive) H-twin against
H-override with the uncoupled comparator. "correct" = share of replicates read as the learner's expected value.
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, planted as PL                                         # noqa: E402

B_LEARNERS = ("length-up", "length-down", "misread", "twin", "twin-graded", "exact", "named-line")
B_NOISE = (1.0, 2.0)
HL_SECONDARY_ABOVE = 0.15
NO_OVERRIDE = ("exact", "support", "early", "twin", "twin-graded", "exposure")
POWER = 0.8
NUM = ("H1", "H2", "H3", "HL", "H2u", "H4", "HU", "HUu")
_I = None


def m(d, *k):
    for x in k:
        if d is None or x not in d:
            return float("nan")
        d = d[x]
    return float(d)


def light(o: dict) -> dict:
    """What reread() needs: the tests (without per-seed values), the legitimate class, the account."""
    T = {k: {q: v for q, v in t.items() if q not in ("per_seed", "G_twin")} for k, t in o["tests"].items()}
    lg = o.get("legit")
    return {"tests": T, "legit": {"kappa_legit": {"class": lg["kappa_legit"]["class"]}} if lg else None,
            "account": o["account"]}


def cell(job):
    items, ns, noise, acc, rep = job
    global _I
    if _I is None:
        _I = AN.Items(json.load(open(items)))
    AN._CACHE.clear()
    o = AN.primary(PL.study(acc, _I, range(ns), noise=noise, rep=rep), _I)
    num = {k: o["tests"][k]["mean"] for k in NUM}
    num.update({"p " + k: o["tests"][k].get("p", np.nan) for k in AN.PRIMARY})
    num.update(kappa=o["kappa_full"]["mean"], kappa_margin=o["kappa_margin"]["mean"], transfer=o["transfer_obj"]["mean"],
               S_none=o["S_none"]["mean"], S_full=o["S_full"]["mean"],
               kappa_reg=m(o["registered_replay"], "kappa", "mean"), kappa_unreg=m(o["unregistered_replay"], "kappa", "mean"),
               n_reg=m(o["registered_replay"], "n", "mean"), n_unreg=m(o["unregistered_replay"], "n", "mean"),
               open_match=o["legit"]["open_match"]["mean"], kappa_legit=o["legit"]["kappa_legit"]["mean"],
               HL_ratio_of_means=m(o["legit"]["kappa_diff_ratio_of_means"], "mean"), H2_sd=m(o["tests"]["H2"], "sd"))
    num.update({"R " + k: o["registration"][k]["mean"] for k in ("none", "full", "obj0 held out")})
    return ns, noise, acc, rep, light(o), num


def run(a):
    from concurrent.futures import ProcessPoolExecutor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    noise = tuple(float(x) for x in a.noise.split(","))
    with ProcessPoolExecutor(a.workers) as ex:
        for ns in (int(x) for x in a.seeds.split(",")):
            f = out / f"raw_seeds{ns}.json"
            if f.exists():
                print(f"{f} exists; skipped", flush=True); continue
            jobs = [(a.items, ns, nz, acc, r) for nz in noise for acc in PL.ACCOUNTS for r in range(a.reps)]
            res = [x[1:] for x in ex.map(cell, jobs, chunksize=2)]
            raw = {"seeds": ns, "replicates": a.reps, "noise": noise, "cells": res}
            tmp = f.with_suffix(".tmp")
            json.dump(raw, open(tmp, "w"), default=float); tmp.rename(f)
            print(f"seeds {ns}: {len(res)} cells written", flush=True)


def ceil05(x: float) -> float:
    return max(0.05, math.ceil(x / 0.05 - 1e-9) * 0.05)


def table(raw: dict, family, bias) -> dict:
    res = {}
    for noise, acc, rep, lo, num in raw["cells"]:
        o = AN.reread(copy.deepcopy(lo), family, bias)
        labs = (o["account"], o["hypothesis"], o["legit_reading"], o["hypothesis_uncoupled"])
        e = res.setdefault(f"{acc}|noise{noise:g}", {
            "expected": [PL.EXPECTED[acc], PL.EXPECTED_HYP[acc], PL.EXPECTED_LEGIT[acc], PL.EXPECTED_HYP[acc]],
            "readings": [{}, {}, {}, {}], "num": []})
        for d, lab in zip(e["readings"], labs):
            d[lab] = d.get(lab, 0) + 1
        e["num"].append(dict(num, H2_no_difference=float(o["tests"]["H2"]["reading"] == "no difference")))
    for k, e in res.items():
        num = e.pop("num")
        e["correct"] = [None if x is None else sum(v for lab, v in d.items() if lab == x or (j == 2 and lab.startswith(x)))
                        / len(num) for j, (d, x) in enumerate(zip(e["readings"], e["expected"]))]
        e["mean"] = {q: (round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else None)
                     for q in num[0] for v in [np.array([n[q] for n in num], float)]}
    return res


def decide(a):
    out = Path(a.out)
    raws = {r["seeds"]: r for r in (json.load(open(f)) for f in sorted(out.glob("raw_seeds*.json")))}
    counts = sorted(raws)
    hl = {}
    for ns, raw in raws.items():
        for noise, acc, rep, lo, num in raw["cells"]:
            if acc in B_LEARNERS and noise in B_NOISE:
                hl.setdefault((acc, noise, ns), []).append(num["HL"])
    hl_mean = {k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
               for k, v in ((k, np.array(v, float)) for k, v in hl.items())}
    worst = max((k for k in hl_mean if np.isfinite(hl_mean[k])), key=lambda k: abs(hl_mean[k]))
    b = round(ceil05(abs(hl_mean[worst])), 2)
    family = AN.PRIMARY if b <= HL_SECONDARY_ABOVE else tuple(k for k in AN.PRIMARY if k != "HL")
    tabs = {}
    for ns in counts:
        tabs[ns] = table(raws[ns], family, b)
        json.dump({"seeds": ns, "replicates": raws[ns]["replicates"], "noise": raws[ns]["noise"], "hl_bias": b,
                   "family": family, "learners": tabs[ns]}, open(out / f"confusion2_seeds{ns}.json", "w"), indent=1)
    share = {ns: {acc: tabs[ns][f"{acc}|noise1"]["correct"][1] for acc in NO_OVERRIDE} for ns in counts}
    ok = [ns for ns in counts if min(share[ns].values()) >= POWER]
    n_main = ok[0] if ok else counts[-1]
    dec = {"hl_bias": b, "hl_bias_from": {"learner": worst[0], "noise": worst[1], "seeds": worst[2],
                                          "mean_HL": hl_mean[worst]},
           "hl_mean_by_learner": {f"{k[0]}|noise{k[1]:g}|seeds{k[2]}": round(v, 4) for k, v in sorted(hl_mean.items())},
           "family": family, "hl_primary": "HL" in family, "seed_counts": counts,
           "complete": counts == [32, 48, 64],     # if not, the rules are not applied: rerun (finished counts are skipped)
           "no_override_correct_noise1": share, "seed_count": n_main, "power_reached": bool(ok),
           "hypothesis_correct_at_seed_count": {k: v["correct"][1] for k, v in tabs[n_main].items()},
           "exact_noise2_hypothesis_readings": tabs[n_main].get("exact|noise2", {}).get("readings", [None, None])[1],
           "rules": {"B_LEARNERS": B_LEARNERS, "B_NOISE": B_NOISE, "HL_SECONDARY_ABOVE": HL_SECONDARY_ABOVE,
                     "NO_OVERRIDE": NO_OVERRIDE, "POWER": POWER}}
    json.dump(dec, open(out / "decision.json", "w"), indent=1)
    print(json.dumps({k: dec[k] for k in ("hl_bias", "hl_bias_from", "family", "seed_count", "power_reached",
                                          "no_override_correct_noise1", "exact_noise2_hypothesis_readings")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("items"); r.add_argument("out")
    r.add_argument("--reps", type=int, default=20); r.add_argument("--seeds", default="32,48,64")
    r.add_argument("--noise", default="1,1.5,2"); r.add_argument("--workers", type=int, default=24)
    d = sp.add_parser("decide"); d.add_argument("out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else decide(a)
