"""CL exposure and power by simulation, before any model run (notes/research/CL_design.md, sections 6 and 7).

    python scripts/research/CL_power.py --out notes/research/CL_power.json [--reps 100] [--quick]

1. Exposure of the frozen environment (model-free): on the evaluation episodes themselves (seed EVAL_SEED, the first
   N_EVAL_MAX) and for every cost setting of the margin spectrum: the oracle's root decisions, how close they sit to
   the planner's boundaries, and what noise-free planted shifts do.
2. Power: on a separate pool (seed POOL_SEED), planted world models with W8LM's Qwen3-8B noise (and twice it), for the
   minimal and expanded episode counts: the share of simulated studies whose P1 (line cost) and P2 (net optimistic root
   flips) readings are positive, no difference, or not determined.
No language-model score is read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import sim as S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    env = K.ENV
    out = {"env": env.__dict__, "margin": K.MARGIN, "eval_seed": K.EVAL_SEED, "pool_seed": K.POOL_SEED,
           "sigma_w8lm_calibrated": [S.SIGMA_SHARED, S.SIGMA_INDEP], "exposure": {}, "power": []}
    n_exp = 200 if a.quick else K.N_EVAL_MAX
    _, tr, goals = S.pool(env, K.EVAL_SEED, n_exp)
    for cf, ci in K.SPECTRUM:
        e = C.Env(gen=env.gen, L0=env.L0, exposure=env.exposure, c_fail=cf, c_info=ci)
        out["exposure"][f"c_fail={cf},c_info={ci}"] = S.exposure(tr, goals, e, deltas=(0.25, 0.5, 1.0, 2.0, 4.0))
    print(f"exposure done {time.time() - t0:.0f}s", flush=True)
    n_pool = 400 if a.quick else a.pool
    _, tr, goals = S.pool(env, K.POOL_SEED, n_pool)
    print(f"pool done {time.time() - t0:.0f}s", flush=True)
    takes = lambda d: {"take_live": d, "take_settled": d}             # noqa: E731
    configs = []
    for n in sorted(set(K.N_PLANS.values())):
        for d in (0.0, 0.1, 0.25, 0.5):
            configs.append((n, f"takes {d}", takes(d), 1.0))
    n_min = K.N_PLANS["minimal"]
    configs += [(n_min, "settled 1.0", {"take_settled": 1.0}, 1.0), (n_min, "settled 2.0", {"take_settled": 2.0}, 1.0),
                (n_min, "settled 4.0", {"take_settled": 4.0}, 1.0),
                (n_min, "see 0.5", {"see": 0.5}, 1.0),
                (n_min, "takes+see 0.25", {"take_live": 0.25, "take_settled": 0.25, "see": 0.25}, 1.0),
                (n_min, "takes 0.0, noise x2", takes(0.0), 2.0), (n_min, "takes 0.25, noise x2", takes(0.25), 2.0)]
    reps = 10 if a.quick else a.reps
    for i, (n, label, delta, nf) in enumerate(configs):
        if n > n_pool:
            n = n_pool
        r = S.power(tr, goals, env, delta, n, reps, 500 + i, K.MARGIN, S.SIGMA_SHARED * nf, S.SIGMA_INDEP * nf)
        r["label"] = label
        out["power"].append(r)
        print(f"{label} n={n}: P1 {r['P1']} P2 {r['P2']} C={r['mean_C']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    out["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
