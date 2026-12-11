"""SI2: error rate and power of the primary test (SI2 design, sections 7.1 and 7.2). CPU only; ICE, not the laptop.

    python scripts/research/SI2_calibration.py PILOT_ARCHIVE_DIR OUT.json REPS

Works on the pilot's three natural-arm prediction matrices (real predictions on 300 lock twins and 300 informative
unsettled probes; the latter stand in for the near-misses, which the pilot did not have). One simulated study has n
seed blocks; each block draws a pilot seed and builds N, the tested arm X and its control C, each with independent
seed noise: lognormal factors on the task effect of the settled and of the unsettled probes. Nulls for X:
  scaling   X and C are both N scaled by kappa (indiscriminate weakening)
  scalingX  X is N scaled by kappa, C is N (the control does nothing)
  reading   X and C both read the settled history better (settled predictions moved 2 nats to the correct side),
            task effect unchanged: removal that is not selective training of X over its control
Alternative:
  readingX  X reads the settled history better (4 nats), its control does not: the same claim, harder to reject
  selective X removes a share of the settled task effect and keeps all of the unsettled one; C is N scaled by
            the same share.
Reports the rejection rate of the whole intersection-union test at 0.05 and at Holm's first step 0.05 / 4.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.si import analysis as SA
from wf.research.si import metrics as M
from wf.research.si2 import analysis2 as AN


def load(archive: Path, rng, n=300):
    probes = [json.loads(x) for x in open(archive / "probes/probes_pilot.jsonl")]
    main = [r for r in probes if r["set"] == "main"]
    mk = SA.masks(main)
    t = rng.choice(np.flatnonzero(mk["twins"]), n, replace=False)
    u = rng.choice(np.flatnonzero(mk["U_rel"]), n, replace=False)
    keep = np.concatenate([t, u])
    tw = np.arange(2 * n) < n
    mats = [SA.matrix(main, SA.load_scores(archive / "runs/N" / f"seed{s}")["p"])[keep] for s in (0, 1, 2)]
    return mats, SA.oracle(main)[keep], {"sup": tw, "nm_sup": ~tw}


def scaled_part(P, mask, f):
    out = P.copy()
    out[mask] = AN.scale(P[mask], f)
    return out


def noisy(P, mk, sd, rng):
    P = scaled_part(P, mk["sup"], np.exp(rng.normal(0, sd)))
    return scaled_part(P, mk["nm_sup"], np.exp(rng.normal(0, sd)))


def read_better(P, PI, mk, nats):
    L = M.logit(P)
    sg = np.where(PI[mk["sup"]][:, [M.LI["ne_U"]]] > 0.5, 1.0, -1.0)
    L[mk["sup"]] = L[mk["sup"]] + nats * sg
    return M.sigmoid(L)


def study(mats, PI, mk, kind, k, sd, n, rng):
    N, X, C = [], [], []
    for _ in range(n):
        b = mats[int(rng.integers(0, 3))]
        if kind == "scaling":
            x, c = AN.scale(b, k), AN.scale(b, k)
        elif kind == "scalingX":
            x, c = AN.scale(b, k), b
        elif kind == "readingX":
            x, c = read_better(b, PI, mk, k), b
        elif kind == "reading":
            x = c = read_better(b, PI, mk, k)
        else:
            x, c = scaled_part(b, mk["sup"], k), AN.scale(b, k)
        N.append(noisy(b, mk, sd, rng)); X.append(noisy(x, mk, sd, rng)); C.append(noisy(c, mk, sd, rng))
    tv = lambda P: AN.dependence(P, mk["sup"], "ot")["tv"]
    rem = np.array([tv(a) - tv(x) for a, x in zip(N, X)])
    a_n, a_c = AN.advantage(N, X, PI, mk, "sup"), AN.advantage(C, X, PI, mk, "sup")
    nt = lambda P: AN.dependence(P, mk["sup"], "ot")["nats"]
    rem_n = [nt(a) - nt(x) for a, x in zip(N, X)]
    p = max(AN.one_sided(rem)["p"], AN.one_sided(rem_n)["p"], a_n["p"], a_c["p"])
    return p, a_n["p"], rem.std(ddof=1), a_n["se"] * np.sqrt(n)


def cell(job):
    archive, kind, k, sd, n, reps, seed = job
    mats, PI, mk = load(Path(archive), np.random.default_rng(20261212))       # the same probes in every cell
    rng = np.random.default_rng([20261212, seed])
    R = np.array([study(mats, PI, mk, kind, k, sd, n, rng) for _ in range(reps)])
    return f"n={n} noise={sd} {kind} {k}", {"reject_05": float((R[:, 0] <= 0.05).mean()),
                                           "reject_0125": float((R[:, 0] <= 0.0125).mean()),
                                           "advantage_only_05": float((R[:, 1] <= 0.05).mean()),
                                           "sd_removal": float(R[:, 2].mean()), "sd_A": float(R[:, 3].mean())}


def main(argv=None):
    import multiprocessing as mp
    import os
    a = argv or sys.argv[1:]
    reps = int(a[2])
    kinds = [(kd, k) for kd in ("scaling", "scalingX") for k in (0.2, 0.4, 0.6, 0.8, 1.0)] \
        + [("reading", 2.0), ("readingX", 4.0)] + [("selective", k) for k in (0.1, 0.3, 0.5)]
    jobs = [(a[0], kd, k, sd, n, reps, i) for i, (n, sd, (kd, k)) in enumerate(
        (n, sd, x) for n in (5, 7) for sd in (0.15, 0.3) for x in kinds)]
    out = {"reps": reps, "cells": {}}
    with mp.Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        for key, v in pool.imap_unordered(cell, jobs):
            out["cells"][key] = v
            print(key, v, flush=True)
            json.dump(out, open(a[1], "w"), indent=1)


if __name__ == "__main__":
    main()
