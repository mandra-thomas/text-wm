"""P-plan with house-world quantities: premature commitment and regret of DR3p's planners driven by a P-shrink learner
(fraction f of each coupled arm's exact logged conditional, log-linear pool with the exact interventional one), swept
over f. CPU only; no trained model. Uses DR3p's frozen machinery (W8c's planners, DR3p's exact policy values and its
`Partial` predictor, which IS the P-shrink learner of theory_agent_experience.md section 1.5) from a checkout of
origin/research/DR3p, imported unchanged.

    cd DR3P_CHECKOUT && python /path/to/wf/research/theory_ae/planning_sweep.py --dr3p-root DR3P_CHECKOUT --out OUT.json
(run as a script from the DR3p checkout, so that its `wf` package is the one imported)

Design set: DR3p's design episodes (LR1, episode seed 29031, 300 episodes per stratum), not the 16 training-seed sets
of DR3p's run; DR3p's frozen natural T share 0.05518 weights the strata.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

W_T = 0.05518
FRACTIONS = {"rp1": [0.5, 0.6, 0.7, 0.75, 0.8, 0.83, 0.86, 0.9, 0.95, 1.0], "rm1": [0.5, 0.8, 0.96, 1.0],
             "rph": [0.88, 1.0], "rmh": [0.88, 1.0]}


def _unit(args):
    root, set_path, pname, planner = args
    sys.path.insert(0, root)
    from wf.research.dr3p import episodes as E
    from wf.research.dr3p import policy as PV
    from wf.research.w8c import core as C
    from wf.research.w8c.sim import predictor
    rec = E.read(set_path)
    pairs = E.specs_of(rec)
    vals = PV.episode_values(C.Cached(predictor(pname, rec["gen"])), [s for _, s in pairs], E.params(rec["gen"]),
                             planner)
    return pname, planner, [st for st, _ in pairs], [v for v, _ in vals], [a[0] if a else None for _, a in vals]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3p-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per", type=int, default=300)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.dr3p_root)
    from pathlib import Path
    from wf.research.dr3p import episodes as E
    set_path = Path(a.out).with_suffix(".episodes.json")
    if not set_path.exists():
        rec = E.build("LR1", 29_031, n_per=a.n_per)
        E.write(set_path, rec)
    names = ["oracle"] + [f"partial|learner_DR_{arm}|{f}" for arm, fs in FRACTIONS.items() for f in fs]
    jobs = [(a.dr3p_root, str(set_path), pn, pl) for pn in names for pl in ("voi", "thr")]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for pn, pl, st, v, first in ex.map(_unit, jobs, chunksize=1):
            res[(pn, pl)] = (np.array(st), np.array(v, float), np.array([f == "take" for f in first], float))
    out = {"design_set": "DR3p design episodes LR1 seed 29031", "n_per_stratum": a.n_per, "w_T": W_T,
           "dr3p_commit": subprocess.run(["git", "-C", a.dr3p_root, "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip(),
           "seconds": round(time.time() - t0, 1), "cells": {}}
    for (pn, pl), (st, v, tf) in sorted(res.items()):
        o = res[("oracle", pl)][1]
        row = {}
        for s in ("T", "L"):
            m = st == s
            row[s] = {"regret_points": round(float(100 * np.mean(o[m] - v[m])), 4),
                      "take_first": round(float(np.mean(tf[m])), 4)}
        row["natural_regret_points"] = round(W_T * row["T"]["regret_points"] + (1 - W_T) * row["L"]["regret_points"], 4)
        out["cells"][f"{pl}|{pn}"] = row
    Path(a.out).write_text(json.dumps(out, indent=1))
    set_path.unlink()


if __name__ == "__main__":
    main()
