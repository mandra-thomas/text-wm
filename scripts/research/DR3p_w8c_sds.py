"""DR3p design input (post hoc reading of another study's records, design only): per-seed SDs of the take-first shifts
by oracle stratum and of the path line costs, from W8c's symbolic DR runs (W8c run1 on ICE, 30 seeds x 5 arms, 1,000
episodes each, paired configuration), split into an episode-sampling part and a between-seed (heterogeneity) part
(notes/research/DR3p_design.md, section 11; review finding 6).

For each arm, planner and seed: the line's shift of the take-first share in each oracle stratum (d_T, d_L) and the path
line cost in each stratum (c_T, c_L, points). The sampling variance of a seed's value is the per-episode variance of
the paired difference divided by the stratum's episode count; the between-seed variance is the observed variance
across seeds minus the mean sampling variance (floored at 0). Stdlib only.

    python3 scripts/research/DR3p_w8c_sds.py --w8c /storage/ice1/2/1/gmat3/research/W8c/run1 --out OUT.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics as st


def rd(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f]


def pvar(x):
    return st.pvariance(x) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w8c", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.w8c
    out = {"source": R, "note": "W8c symbolic DR models; path measure; design input only", "cells": {}}
    for arm in ("rm1", "rmh", "r0", "rph", "rp1"):
        for pl in ("voi", "thr"):
            per = []
            for s in range(30):
                o = rd(f"{R}/refs/dr/seed{s}/oracle_voi_voi.jsonl.gz")
                w = rd(f"{R}/sym/dr/{arm}/seed{s}/aligned_raw_{pl}_voi.jsonl.gz")
                n = rd(f"{R}/sym/dr/{arm}/seed{s}/neutral_raw_{pl}_voi.jsonl.gz")
                row = {}
                for name, idx in (("T", [i for i, r in enumerate(o) if r["first_kind"] == "take"]),
                                  ("L", [i for i, r in enumerate(o) if r["first_kind"] != "take"])):
                    dd = [int(w[i]["first_kind"] == "take") - int(n[i]["first_kind"] == "take") for i in idx]
                    cc = [100 * (n[i]["xsuccess"] - w[i]["xsuccess"]) for i in idx]
                    row[name] = {"n": len(idx), "d": st.mean(dd), "c": st.mean(cc), "d_ep_var": pvar(dd),
                                 "c_ep_var": pvar(cc)}
                per.append(row)
            cell = {}
            for name in ("T", "L"):
                for q in ("d", "c"):
                    vals = [r[name][q] for r in per]
                    samp = st.mean(r[name][f"{q}_ep_var"] / max(1, r[name]["n"]) for r in per)
                    obs = st.variance(vals)
                    cell[f"{q}_{name}"] = {"mean": st.mean(vals), "sd_obs": math.sqrt(obs),
                                           "sd_sampling": math.sqrt(samp), "sd_between": math.sqrt(max(0.0, obs - samp)),
                                           "ep_sd": math.sqrt(st.mean(r[name][f"{q}_ep_var"] for r in per)),
                                           "n_mean": st.mean(r[name]["n"] for r in per)}
            out["cells"][f"{arm}|{pl}"] = cell
            print(arm, pl, flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
