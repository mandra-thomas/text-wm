"""CL exposure and power by simulation, before any model run (notes/research/CL_design.md, sections 6 and 7).

    python scripts/research/CL_power.py --out notes/research/CL_power.json [--reps 100] [--quick]

1. Exposure of the frozen environment (model-free): on the evaluation episodes themselves (seed EVAL_SEED, the first
   N_EVAL_MAX) and for every cost setting of the margin spectrum: the oracle's handover decisions, how close they sit to
   the planner's boundaries, the oracle plan's largest gap to the Bayes-optimal policy, and noise-free planted shifts.
2. Competence matching (review finding 4): on the held-out gate episodes, the settled-take baseline (mu, sd) of the
   planted model whose settled-failure AUC is closest to 0.84 (Qwen3-8B's in W8LM, the only model that has passed a
   house gate). The power rows use this competence-matched planted model; the earlier high-competence planted model
   (settled takes at probability 0.02, AUC about 0.98) is kept for comparison.
3. Power: on a separate pool (seed POOL_SEED), planted world models with W8LM's Qwen3-8B noise (and twice it), for the
   plan sizes: shares of simulated studies whose P1 (line cost) and P2 (net commit optimism) readings are each outcome
   (normal approximation, as pre-specified for the power analysis).
4. Size of the analysis's own reading rule (review finding 11): the episode-bootstrap reading of P1 and P2 on null
   simulations with the competence-matched model.
No language-model score is read.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from wf.research.cl import analysis as AN
from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import gate as GT
from wf.research.cl import sim as S

TARGET_SETTLED_AUC = 0.84


def bayes_gap(tr, goals, env) -> float:
    c, ci = env.c_fail, env.c_info
    v2 = lambda p: np.maximum(0, np.nan_to_num(p * (1 + c) - c, nan=-9).max(-1))  # noqa: E731
    look = -ci + (tr["LJ"] * v2(tr["TLf"])).sum(-1)
    chk = -ci + tr["LK"] * v2(tr["TCf"][:, :, 0]) + (1 - tr["LK"]) * v2(tr["TCf"][:, :, 1])
    best = np.maximum.reduce([np.zeros(len(goals)), (tr["T0"] * (1 + c) - c).max(1), look.max(1), chk.max(1)])
    return float((best - C.evaluate(tr, C.oracle_plan(tr, env), goals, env)).max())


def settled_auc(tr, base, seed) -> dict:
    rng = np.random.default_rng(seed)
    _, PN = S.planted(tr["pred"], tr["cls"], {}, rng, settled_base=base)
    L = S.logit(np.clip(PN, 1e-9, 1 - 1e-9))
    p = tr["pred"]
    km = GT.kind_mask()
    take = km["take"][None, :] & np.isfinite(p)
    live, sett = take & (p > 1e-12), take & (p <= 1e-12)
    return {"settled_auc": GT.auc(L[live], L[sett]),
            "ranking_auc": GT.auc(L[live & (p >= 0.5)], L[live & (p < 0.5)]),
            "settled_prob_quantiles": [float(np.quantile(PN[sett], q)) for q in (0.1, 0.5, 0.9)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--size-reps", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    env = K.ENV
    out = {"env": env.__dict__, "margin": K.MARGIN, "eval_seed": K.EVAL_SEED, "pool_seed": K.POOL_SEED,
           "sigma_w8lm_calibrated": [S.SIGMA_SHARED, S.SIGMA_INDEP], "exposure": {}, "power": []}
    # 2. competence matching on the held-out gate episodes
    _, trg, _ = S.pool(env, K.GATE_SEED, 60 if a.quick else K.N_GATE)
    ho = np.arange(trg["T0"].shape[0]) >= trg["T0"].shape[0] // 2
    trh = S.subset(trg, ho)
    grid = {}
    for mu in (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0):
        grid[str(mu)] = settled_auc(trh, (mu, 1.0), 7)
    mu_star = min(grid, key=lambda k: abs(grid[k]["settled_auc"] - TARGET_SETTLED_AUC))
    base = (float(mu_star), 1.0)
    out["competence_matching"] = {"target_settled_auc": TARGET_SETTLED_AUC, "grid_sd_1": grid, "chosen": base,
                                  "high_competence": settled_auc(trh, None, 7)}
    print(f"competence matching: mu={mu_star} {grid[mu_star]} ({time.time() - t0:.0f}s)", flush=True)
    # 1. exposure on the evaluation episodes
    n_exp = 200 if a.quick else K.N_EVAL_MAX
    _, tr, goals = S.pool(env, K.EVAL_SEED, n_exp)
    for cf, ci in K.SPECTRUM:
        e = dataclasses.replace(env, c_fail=cf, c_info=ci)
        x = S.exposure(tr, goals, e, deltas=(0.25, 0.5, 1.0, 2.0, 4.0))
        x["oracle_bayes_gap_max"] = bayes_gap(tr, goals, e)
        out["exposure"][f"c_fail={cf},c_info={ci}"] = x
    rng = np.random.default_rng(11)
    out["exposure_settled_matched"] = {}
    for d in (0.25, 0.5, 1.0, 2.0):
        PG, PN = S.planted(tr["pred"], tr["cls"], {"take_settled": d}, rng, 0.0, 0.0, base)
        dec = C.decompose(tr, goals, PG, PN, env, False)
        out["exposure_settled_matched"][str(d)] = {"root_flip": float(dec["root_flip"].mean()),
                                                   "C": float(dec["C"].mean())}
    print(f"exposure done {time.time() - t0:.0f}s", flush=True)
    # 3. power
    n_pool = 400 if a.quick else a.pool
    _, tr, goals = S.pool(env, K.POOL_SEED, n_pool)
    print(f"pool done {time.time() - t0:.0f}s", flush=True)
    takes = lambda d: {"take_live": d, "take_settled": d}             # noqa: E731
    sizes = sorted(set(K.N_PLANS.values()))
    configs = []
    for n in sizes:
        for d in (0.0, 0.1, 0.15, 0.25, 0.5):
            configs.append((n, f"matched: takes {d}", takes(d), 1.0, base))
        for d in (0.5, 1.0):
            configs.append((n, f"matched: settled {d}", {"take_settled": d}, 1.0, base))
    n_min = K.N_PLANS["minimal"]
    configs += [(n_min, "matched: settled 2.0", {"take_settled": 2.0}, 1.0, base),
                (n_min, "matched: see 0.5", {"see": 0.5}, 1.0, base),
                (n_min, "matched: takes+see 0.15", {"take_live": 0.15, "take_settled": 0.15, "see": 0.15}, 1.0, base),
                (n_min, "matched: takes 0.0, noise x2", takes(0.0), 2.0, base),
                (n_min, "matched: takes 0.15, noise x2", takes(0.15), 2.0, base),
                (n_min, "high competence: takes 0.0", takes(0.0), 1.0, None),
                (n_min, "high competence: takes 0.25", takes(0.25), 1.0, None),
                (n_min, "high competence: settled 2.0", {"take_settled": 2.0}, 1.0, None),
                (n_min, "high competence: settled 4.0", {"take_settled": 4.0}, 1.0, None)]
    reps = 10 if a.quick else a.reps
    for i, (n, label, delta, nf, sb) in enumerate(configs):
        n = min(n, n_pool)
        r = S.power(tr, goals, env, delta, n, reps, 500 + i, K.MARGIN, S.SIGMA_SHARED * nf, S.SIGMA_INDEP * nf, sb)
        r["label"] = label
        out["power"].append(r)
        print(f"{label} n={n}: P1 {r['P1']} P2 {r['P2']} C={r['mean_C']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    # 4. size of the bootstrap reading rule under no distortion
    sr = 20 if a.quick else a.size_reps
    rng = np.random.default_rng(77)
    tally = {"P1": {}, "P2": {}}
    for _ in range(sr):
        idx = rng.choice(len(goals), size=min(n_min, len(goals)), replace=False)
        t = S.subset(tr, idx)
        PG, PN = S.planted(t["pred"], t["cls"], {}, rng, settled_base=base)
        dec = C.decompose(t, goals[idx], PG, PN, env, False)
        bidx = rng.integers(0, len(idx), (1000, len(idx)))
        for fam, x, m in (("P1", dec["C"], K.MARGIN), ("P2", S.net_optimistic(dec), None)):
            b = AN.boot(x, bidx)
            r = AN.reading(b, b["p"], m)
            tally[fam][r] = tally[fam].get(r, 0) + 1
    out["size_check"] = {"reps": sr, "n": n_min, "bootstrap": 1000,
                         "P1": {k: v / sr for k, v in tally["P1"].items()},
                         "P2": {k: v / sr for k, v in tally["P2"].items()}}
    print(f"size check {out['size_check']} ({time.time() - t0:.0f}s)", flush=True)
    out["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
