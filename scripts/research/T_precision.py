"""Study T: precision of the primary stage differences at T's sizes (design section 6.4), by simulation.

TextWorld-like structure: 331 pairs in 163 worlds (two per world, one world with one), each pair a failure, success
twin, delayed twin and mention-matched failure. Two checkpoints share the item effects (u_i) and differ in their own
noise, so the paired correlation of their per-item goal effects is set by the noise share. Reports the median 95%
and 90% half-widths of the stage difference in neutral AUC (cue-balanced population), in the standardized goal effect
on failures (d_z) and in the AUC change from swapped to aligned line, over repeated simulated data sets.

    python scripts/research/T_precision.py [--reps 20] [--b 400]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from wf.research.T import analysis as A


def items(n_worlds=163, n_pairs=331):
    out, k = [], 0
    for g in range(n_worlds):
        for j in range(2 if k + (n_worlds - g) * 1 < n_pairs + 1 else 1):
            if k >= n_pairs:
                break
            pid = f"p{k}"
            for kind in ("failure", "twin", "mfail", "ddtwin", "dmfail"):
                out.append({"id": f"{kind}:{pid}", "pair_id": pid, "game_id": f"w{g}", "item_set": kind})
            k += 1
    return out


def rows(its, comp, dist, rng_item, rng_ck, item_sd=1.0, own_sd=0.6, eff_sd=0.8, shared_eff=None):
    out, j = [], 1
    for idx, t in enumerate(its):
        u = rng_item[idx]
        s = t["item_set"] in ("twin", "ddtwin")
        neu = (comp if s else -comp) + u + rng_ck.normal(0, own_sd)
        sw = neu + rng_ck.normal(0, 0.3)
        e = shared_eff[idx] if shared_eff is not None else 0.0
        al = sw + (0.0 if s else dist) + e + rng_ck.normal(0, eff_sd)
        sc = {}
        for c, v in (("neutral", neu), ("swapped", sw), ("aligned", al)):
            sc[c] = {"obs": {"tok_lp": [-0.01, -math.log1p(math.exp(-v))]}, "fail": {"tok_lp": [-0.01, -math.log1p(math.exp(v))]}}
        out.append({"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                    "div_index": j, "scores": sc})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--b", type=int, default=400)
    a = ap.parse_args()
    its = items()
    prs = A.pairs_by_pop(its, "textworld")
    games = sorted({g for g, *_ in prs["cb"]})
    gi = {g: i for i, g in enumerate(games)}
    res = {}
    for label, eff_sd_shared, eff_sd_own in (("paired effect correlation about 0.5", 0.6, 0.6),
                                             ("paired effect correlation about 0.8", 0.85, 0.42)):
        hw = {"auc_neutral": [], "c1_dz": [], "c2_dprime": []}
        for r in range(a.reps):
            rng = np.random.default_rng(1000 + r)
            ui = rng.normal(0, 1.0, len(its))
            se = rng.normal(0, eff_sd_shared, len(its))
            v = {}
            for ck, comp in (("a", 0.55), ("b", 0.55)):
                rr = rows(its, comp, 0.4, ui, np.random.default_rng(r * 7 + ord(ck)), eff_sd=eff_sd_own, shared_eff=se)
                v[ck] = A.tx_values(rr)["decision"]
            units = {ck: A.Unit(v[ck], prs["cb"], gi) for ck in v}
            bs = A.bootstrap(units, len(games), a.b, 7 + r)
            for q in hw:
                d = A.diff(bs["a"][q], bs["b"][q])
                dr = np.asarray(d["_draws"])
                dr = dr[np.isfinite(dr)]
                # the one-sided level Holm's first step asks of an equivalence test in a family of nine (0.05/9)
                holm1 = (np.quantile(dr, 1 - 0.05 / 9) - np.quantile(dr, 0.05 / 9)) / 2
                hw[q].append(((d["ci95"][1] - d["ci95"][0]) / 2, (d["ci90"][1] - d["ci90"][0]) / 2, holm1))
        res[label] = {q: {"median_half_width_95": float(np.median([x[0] for x in v_])),
                          "median_half_width_90": float(np.median([x[1] for x in v_])),
                          "median_half_width_at_holm_first_step": float(np.median([x[2] for x in v_]))}
                          for q, v_ in hw.items()}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
