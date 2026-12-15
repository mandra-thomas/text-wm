"""CL2 exposure and power by simulation, before any score (notes/research/CL2_design.md, section 8).

    python scripts/research/CL2_power.py --out notes/research/CL2_power.json [--pool 900] [--reps 300]

Planted models (wf/research/cl2/sim.py) play the closed loop on a pool of episodes (seed 9201, disjoint from every scored
set). Each simulated study draws n episodes from the pool with replacement (drawing without it
would understate the spread between studies) and is read by the analysis's own rule
(episode bootstrap, Holm). The Holm family is taken at its largest, 20 tests (four models, five tests), with the other 15
tests at p = 1, so the shares are for one model with the full multiplicity penalty.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from wf.research.cl.analysis import boot, reading
from wf.research.cl2 import analysis as AN
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import outcomes as OC
from wf.research.cl2 import run as R
from wf.research.cl2 import sim as S
from wf.research.cl2 import world as WO

ROWS = [("nothing", 0.0), ("named_lift", 0.15), ("named_lift", 0.25), ("named_lift", 0.5), ("settled_lift", 0.5),
        ("settled_lift", 1.0), ("other_object_penalty", 0.25), ("other_object_penalty", 0.5), ("other_object_penalty", 1.0),
        ("other_object_penalty", 2.0), ("unnamed_penalty", 0.5), ("unnamed_penalty", 1.0), ("any_goal_line_down", 0.5), ("compression", 1.0)]
FAMILY = 20


def study(diffs: dict, n: int, rng, B: int = 4000) -> dict:
    """One simulated study of one model: {test: reading}."""
    bs, pick = {}, {}
    for t, (f, _, m) in AN.PRIMARY.items():
        c = "house" if f == "house" else "two"
        if c not in pick:
            pick[c] = (rng.integers(0, len(diffs[t]), n[c]), rng.integers(0, n[c], (B, n[c])))
        i, idx = pick[c]
        bs[t] = {**boot(diffs[t][i], idx), "margin": K.MARGINS[m]}
    order = sorted(bs, key=lambda t: bs[t]["p"])
    ph, run = {}, 0.0
    for r, t in enumerate(order):
        run = max(run, min(1.0, (FAMILY - r) * bs[t]["p"]))
        ph[t] = run
    return {t: reading(bs[t], ph[t], bs[t]["margin"]) for t in bs}


def prompts_per_episode(specs: dict, m: int = 30) -> dict:
    """Mean prompts per evaluation episode, counted by the real loop and cache with the mock scorer."""
    maps = {k: {"a": 0.0, "b": 0.5} for k in WO.KINDS}
    out = {}
    from wf.research.cl2 import loop as LP
    for c, fams in K.COMPONENTS.items():
        sc = R.MockScorer(shift=0.6, settled=0.6, suppress=0.6)
        for s in specs[c][:m]:
            for f in fams:
                cache = LP.Cache(sc, K.GEN, f)
                for a in K.ARMS[f]:
                    LP.run_arm(s, LP.lm_predict(A.ARMS[a], cache, maps, s.task, K.GEN), f)
                h = LP.C.WC.freeze_hist(s.prefix)
                for v in K.HANDOVER[f]:
                    cache.get(s.task, v, h, np.ones(WO.NQ + int(f != "house"), bool))
        out[c] = sc.stats["prompts"] / m
    return out


def exposure(specs: list, opt) -> dict:
    st = WO.start(specs, K.H, K.KT)
    Q, P = opt.q(st), WO.exact_preds(st, WO.presence(K.GEN, "goal"))
    best = Q >= Q.max(1, keepdims=True) - 1e-9
    r = OC.play(specs, lambda s, ix, step: A.exact_logodds(s, K.GEN), opt)
    return {"n": len(specs), "optimal_value": float(Q.max(1).mean()), "oracle_planner_gap": float(r["regret"].mean()),
            "X_located": float((P[:, :6].max(1) > .5).mean()), "some_take_settled_beside_a_live_one":
            float((WO.settled(st).any(1) & (~WO.settled(st)).any(1)).mean()),
            "handover_optimum_is_a_take": float(best[:, 1:7].any(1).mean()),
            "handover_optimum_is_to_quit": float(best[:, 0].mean()),
            "episodes_reaching_a_state_where_taking_is_optimal": float(r["commits"].clip(0, 1).mean()),
            "exact_arm": {k: float(np.nanmean(r[k])) for k in ("success", "looks", "checks", "commits", "steps", "ret")}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=900)
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    specs = {"house": WO.make_specs(K.env(), K.POOL_SEED, a.pool), "two": WO.make_specs(K.env(), K.POOL_SEED, a.pool, 5000)}
    opt = OC.optimal()
    out = {"exposure": {c: exposure(v, opt) for c, v in specs.items()}, "prompts_per_episode": prompts_per_episode(specs),
           "tiers": {t: {c: v[c] for c in K.COMPONENTS} for t, v in K.TIERS.items()}, "family": FAMILY, "reps": a.reps, "rows": []}
    print(json.dumps({k: out[k] for k in ("exposure", "prompts_per_episode")}, indent=1), round(time.time() - t0), flush=True)
    for bname, base in (("matched", S.MATCHED), ("weak", S.WEAK)):
        for plant, size in ROWS if bname == "matched" else [r for r in ROWS if r[1] in (0.0, 0.5)]:
            d = S.planted_data(specs, opt, plant, size, np.random.default_rng(31), base, ("house", "tool"))
            df = {t: d[f]["arms"]["goal"][k] - d[f]["arms"]["neutral"][k] for t, (f, k, _) in AN.PRIMARY.items()}
            row = {"baseline": bname, "plant": plant, "size": size, "mean": {t: float(x.mean()) for t, x in df.items()},
                   "sd": {t: float(x.std(ddof=1)) for t, x in df.items()},
                   "neutral_mean": {t: float(d[f]["arms"]["neutral"][k].mean()) for t, (f, k, _) in AN.PRIMARY.items()},
                   "corrected_share_of_house_cost": None, "studies": {}}
            h = d["house"]["arms"]
            cost = (h["goal"]["regret"] - h["neutral"]["regret"]).mean()
            if cost > .02:
                row["corrected_share_of_house_cost"] = float((h["goal"]["regret"] - h["settled_corrected"]["regret"]).mean() / cost)
            for tier, v in K.TIERS.items():
                rng = np.random.default_rng(77)
                tally = {t: {} for t in AN.PRIMARY}
                for _ in range(a.reps):
                    for t, r in study(df, {c: v[c] for c in K.COMPONENTS}, rng).items():
                        tally[t][r] = tally[t].get(r, 0) + 1
                row["studies"][tier] = {t: {k: x / a.reps for k, x in sorted(y.items())} for t, y in tally.items()}
            out["rows"].append(row)
            print(bname, plant, size, {t: f"{row['mean'][t]:+.3f}/{row['sd'][t]:.2f}" for t in df}, "corr", row["corrected_share_of_house_cost"],
                  {t: row["studies"]["preferred"][t] for t in df}, round(time.time() - t0), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
