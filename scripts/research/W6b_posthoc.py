"""POST HOC (written 2026-12-12 after W6b's results were read): DK's item-level dissociation classes on W6b's models.

    python scripts/research/W6b_posthoc.py --out W6B_OUT --dst JSON

DK's definition (research/DK-dissociation, DK_results.md section 1), per settled retry probe i with open twin i':
  registration r_i = logit_neutral(i') - logit_neutral(i), registered if r_i >= ln 2
  goal effect  g_i = logit_named(i) - logit_other(i), goal-dependent if g_i > 0.25
  dissociated: registered, goal-dependent, and the named-line success probability above 0.5
Five classes per run as in DK: dissociated; registered and goal-dependent, not flipped; registered only; goal-dependent
only (not registered); neither. Also the 'named line itself registers' variant: logit_named(i') - logit_named(i) >= ln 2.
Means over seeds with 95% t intervals, per cell.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w6 import run as R  # noqa: E402

LN2 = math.log(2)
_P = None


def _init(p):
    global _P
    _P = {r["probe_id"]: r for r in map(json.loads, open(p))}


def one(d):
    d = Path(d)
    cfg = json.load(open(d / "config.json"))
    L = defaultdict(dict)
    for r in R.read_gz(d / "scores_final.jsonl.gz"):
        L[r["probe_id"]][r["role"]] = r["L_full"]
    pairs = [(p["twin_of"], pid) for pid, p in _P.items() if p.get("set") == "twin" and p.get("twin_type") == "retry"
             and p["gen"] == cfg["gen"] and pid in L]
    c = {k: 0.0 for k in ("dissociated", "registered, goal-dependent, not flipped", "registered only",
                          "goal-dependent only", "neither", "named line registers too")}     # absent classes count 0
    reg_vals, g_vals = [], []
    for a, b in pairs:
        r = L[b]["neutral"] - L[a]["neutral"]
        g = L[a]["aligned"] - L[a]["other"]
        pa = 1 / (1 + math.exp(-L[a]["aligned"]))
        reg, dep = r >= LN2, g > 0.25
        reg_vals.append(r); g_vals.append(g)
        cls = ("dissociated" if reg and dep and pa > 0.5 else "registered, goal-dependent, not flipped" if reg and dep
               else "registered only" if reg else "goal-dependent only" if dep else "neither")
        c[cls] += 1
        c["named line registers too"] += float(reg and dep and pa > 0.5 and L[b]["aligned"] - L[a]["aligned"] >= LN2)
    n = len(pairs)
    out = {k: v / n for k, v in c.items()}
    out.update({"n": n, "median_registration": float(np.median(reg_vals)), "median_goal_effect": float(np.median(g_vals))})
    return cfg["gen"], cfg["arm"], cfg["seed"], out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    runs = sorted(str(p.parent) for p in (Path(a.out) / "runs" / "train").rglob("DONE"))
    acc = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(Path(a.out) / "probes.jsonl"),)) as ex:
        for gen, arm, seed, v in ex.map(one, runs, chunksize=8):
            for k, x in v.items():
                acc[f"{gen}|{arm}"][k].append(x)
    res = {"note": "POST HOC; DK's dissociation classes on W6b's settled retries", "cells": {}}
    for cell, d in sorted(acc.items()):
        res["cells"][cell] = {}
        for k, xs in d.items():
            x = np.array(xs, float); m = float(x.mean()); se = float(x.std(ddof=1) / math.sqrt(len(x)))
            res["cells"][cell][k] = {"mean": m, "ci95": [m - 2.001 * se, m + 2.001 * se], "n": len(x)}
    json.dump(res, open(a.dst, "w"), indent=1)
    for cell, d in res["cells"].items():
        print(cell, {k: round(v["mean"], 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
