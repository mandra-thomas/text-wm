"""Was the CL smoke's exclusion of three models consequential? (notes/research/CL2_design.md, section 2)

    python scripts/research/CL2_noise_audit.py --smoke DIR --out notes/research/CL2_noise_audit.json

DIR is a read-only copy of CL's smoke folder (runs/r1/smoke: scores.jsonl and agreement.json per model; goal-neutral
prompts only, so nothing here sees a goal contrast). CL stored the 408 batched scores of each model and only the summary
of the 48-prompt comparison (Spearman, median and largest absolute difference), not the 48 pairs. The audit therefore

  A. asks whether noise of the recorded size, on each model's own 48 scores, is expected to give the recorded Spearman:
     differences are multiples of 0.125 nats with the recorded median and maximum, their spread chosen to reproduce the
     recorded Spearman (`noise_dist`), in either direction, added to the stored scores. The same noise is put on every model's scores (a swap table), which
     separates "this model is noisier" from "this model's scores lie in a narrower range with more ties";
  B. propagates the noise through CL's planner. A model-specific synthetic world model is drawn for CL pool episodes
     (seed 9001, not evaluation episodes): raw score = intercept + slope x exact log-odds + residual, per question kind
     and for settled takes, fitted to the smoke scores; calibration maps are fitted as CL's gate does; then the same
     scores with fresh numerical noise are planned again. Reported: handover decisions that change, exact expected return
     lost, and the spread of the paired difference, against CL's margin 0.02 and its standard error at n = 400 and 800;
  C. does the same directly on the four smoke episodes (few decisions; descriptive).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import gate as GT
from wf.research.cl import sim as S

STEP = 0.125


def noise_dist(med: float, mx: float, x: np.ndarray, rho: float, rng) -> tuple:
    """Absolute differences on the 0.125 grid, 0..max. The share below, at and above the recorded median is not recorded;
    among laws with that median and maximum, the one whose expected Spearman on this model's own 48 scores is closest to
    the recorded value is used. Returns (values, probabilities, expected Spearman)."""
    v = np.arange(0, int(round(mx / STEP)) + 1) * STEP
    m, best = int(round(med / STEP)), None
    i = np.arange(len(v))
    for below in ((0.0,) if m == 0 else (0.05, 0.15, 0.25, 0.35, 0.45, 0.49)):
        for above in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.49):
            if m == len(v) - 1:
                above = 0.0
            at = 1 - (below if m else 0) - above
            p = np.where(i < m, below / max(m, 1), np.where(i == m, at, above / max(len(v) - 1 - m, 1)))
            r = float(np.mean([spearmanr(x, x + draw(x.shape, (v, p), rng)).statistic for _ in range(200)]))
            if best is None or abs(r - rho) < abs(best[2] - rho):
                best = (v, p, r)
    return best


def draw(shape, d, rng):
    v, p = d[:2]
    return rng.choice(v, size=shape, p=p) * rng.choice([-1.0, 1.0], size=shape)


def load(root: Path, m: str):
    recs = [json.loads(x) for x in (root / m / "scores.jsonl").read_text().splitlines()]
    recs.sort(key=lambda r: r["eid"])
    return np.array([r["roles"]["neutral"]["L"] for r in recs]), json.loads((root / m / "agreement.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=800)
    ap.add_argument("--draws", type=int, default=40)
    a = ap.parse_args()
    root = Path(a.smoke)
    models = sorted(p.name for p in root.iterdir() if (p / "agreement.json").exists())
    specs = C.make_specs(K.ENV, K.SMOKE_SEED, K.N_SMOKE)
    tr = C.stack_truth([C.truth(s, K.ENV.gen) for s in specs])
    goals = np.array([s.task for s in specs])
    pspecs, ptr, pgoals = S.pool(K.ENV, K.POOL_SEED, a.pool)
    km, rng = GT.kind_mask(), np.random.default_rng(515)
    pick = np.arange(0, C.N_QUERIES, 8)[:12]                 # CL's agreement sample: 12 prompts of each smoke episode
    dists, data, out = {}, {}, {"models": {}, "swap_spearman": {}}
    for m in models:
        L, ag = load(root, m)
        data[m] = (L, ag)
        dists[m] = noise_dist(ag["median_abs"], ag["max_abs"], L[:, pick].ravel(), ag["spearman"], rng)
    for m in models:
        L, ag = data[m]
        x = L[:, pick].ravel()
        out["swap_spearman"][m] = {}
        for m2 in models:
            r = [spearmanr(x, x + draw(x.shape, dists[m2], rng)).statistic for _ in range(1000)]
            out["swap_spearman"][m][m2] = {"median": float(np.median(r)), "p05": float(np.quantile(r, .05)),
                                           "p95": float(np.quantile(r, .95)),
                                           "share_at_least_0.99": float(np.mean(np.array(r) >= 0.99))}
        # ---- B: a synthetic world model with this model's score law
        ex = np.clip(np.nan_to_num(tr["pred"], nan=S.FLOOR), S.FLOOR, 1 - S.FLOOR)
        maps_s = {k: GT.fit_map(L[:, km[k]].ravel(), tr["pred"][:, km[k]].ravel()) for k in GT.KINDS}
        law, Lp = {}, np.empty((a.pool, C.N_QUERIES))
        pex = np.clip(np.nan_to_num(ptr["pred"], nan=S.FLOOR), S.FLOOR, 1 - S.FLOOR)
        groups = {"take_live": 0, "take_settled": 1, "see": 2, "lock": 3}
        for name, g in groups.items():
            sel, psel = tr["cls"] == g, ptr["cls"] == g
            y, z = L[sel], S.logit(ex[sel])
            if name == "take_settled" or np.std(z) < 1e-6:
                b1, b0 = 0.0, float(y.mean())
            else:
                b1, b0 = (float(v) for v in np.polyfit(z, y, 1))
            res = y - b0 - b1 * z
            law[name] = {"intercept": b0, "slope": b1, "resid_sd": float(res.std()), "n": int(sel.sum())}
            Lp[psel] = b0 + b1 * S.logit(pex[psel]) + rng.choice(res, size=int(psel.sum()))
        Lp = np.round(Lp / STEP) * STEP
        maps = {k: GT.fit_map(Lp[:, km[k]].ravel(), ptr["pred"][:, km[k]].ravel()) for k in GT.KINDS}
        env = K.ENV
        P0 = GT.apply_maps(Lp, maps)
        v0 = C.evaluate(ptr, C.voi_plan(P0, env), pgoals, env)
        r0 = C.voi_plan(P0, env).root
        vO = C.evaluate(ptr, C.oracle_plan(ptr, env), pgoals, env)
        res = {}
        # the recorded law, the law with every difference at the recorded maximum (worst case), and a 0.9-nat worst case
        cases = {"recorded": dists[m], "all_at_recorded_max": (np.array([ag["max_abs"]]), np.array([1.0])),
                 "all_at_0.9": (np.array([0.9]), np.array([1.0]))}
        for cname, d in cases.items():
            fl, dm, dsd = [], [], []
            for _ in range(a.draws):
                P1 = GT.apply_maps(Lp + draw(Lp.shape, d, rng), maps)
                P2 = GT.apply_maps(Lp + draw(Lp.shape, d, rng), maps)
                pl1, pl2 = C.voi_plan(P1, env), C.voi_plan(P2, env)
                v1, v2 = C.evaluate(ptr, pl1, pgoals, env), C.evaluate(ptr, pl2, pgoals, env)
                fl.append(np.mean(pl1.root != pl2.root))
                dm.append(v1.mean() - v0.mean())
                dsd.append(np.std(v1 - v2, ddof=1))
            sd = float(np.mean(dsd))
            res[cname] = {"handover_decisions_changed_between_two_noise_draws": float(np.mean(fl)),
                          "mean_return_change_vs_noise_free": float(np.mean(dm)),
                          "sd_over_draws_of_that_mean": float(np.std(dm, ddof=1)),
                          "per_episode_sd_of_paired_return_difference": sd,
                          "se_added_n400": sd / 20.0, "se_added_n800": sd / np.sqrt(800),
                          "se_added_n400_over_margin": sd / 20.0 / K.MARGIN}
        # a role shift of known size through the same synthetic model, for scale
        sh = {}
        take = km["take"]
        for d in (0.10, 0.25, 0.5):
            X = Lp.copy()
            X[:, take] += d / maps["take"]["b"]
            vg = C.evaluate(ptr, C.voi_plan(GT.apply_maps(X, maps), env), pgoals, env)
            sh[str(d)] = float((v0 - vg).mean())
        # ---- C: the four smoke episodes themselves
        Ps = GT.apply_maps(L, maps_s)
        pl, f4, b4 = C.voi_plan(Ps, env), [], []
        for _ in range(500):
            q = C.voi_plan(GT.apply_maps(L + draw(L.shape, dists[m], rng), maps_s), env)
            f4.append(np.mean(q.root != pl.root))
            b4.append(np.mean(np.concatenate([(q.look != pl.look).ravel(), (q.check != pl.check).ravel()])))
        st = tr["cls"] == 1
        out["models"][m] = {
            "recorded": ag, "passed_CL": bool(ag["spearman"] >= .99 and ag["median_abs"] <= .5),
            "score_sd_48": float(x.std()), "score_range_48": [float(x.min()), float(x.max())],
            "distinct_values_48": int(len(np.unique(x))), "share_on_0.125_grid": float(np.mean(np.abs(L / STEP - np.round(L / STEP)) < 1e-5)),
            "assumed_noise_law": {"abs": dists[m][0].tolist(), "p": dists[m][1].tolist()},
            "noise_sd": float(np.sqrt((dists[m][0] ** 2 * dists[m][1]).sum())),
            "synthetic_score_law": law, "map_slopes_synthetic": {k: maps[k]["b"] for k in maps},
            "synthetic_settled_auc": GT.auc(Lp[(ptr["cls"] == 0)], Lp[(ptr["cls"] == 1)]),
            "smoke_settled_auc_descriptive": GT.auc(L[tr["cls"] == 0], L[st]),
            "value_oracle": float(vO.mean()), "value_synthetic_neutral": float(v0.mean()), "propagated": res,
            "line_cost_of_a_planted_take_shift_calibrated_logodds": sh,
            "four_smoke_episodes": {"handover_changed": float(np.mean(f4)), "branch_decisions_changed": float(np.mean(b4))}}
    out["margin"], out["pool"], out["draws"] = K.MARGIN, a.pool, a.draws
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for m, r in out["models"].items():
        p = r["propagated"]
        print(f"{m:18s} rho {r['recorded']['spearman']:.4f} expected {out['swap_spearman'][m][m]['median']:.4f} "
              f"[{out['swap_spearman'][m][m]['p05']:.3f},{out['swap_spearman'][m][m]['p95']:.3f}] sd48 {r['score_sd_48']:.2f} distinct {r['distinct_values_48']} "
              f"noise sd {r['noise_sd']:.3f} slope {r['map_slopes_synthetic']['take']:.2f} AUC {r['synthetic_settled_auc']:.2f} V {r['value_synthetic_neutral']:.3f}/{r['value_oracle']:.3f}")
        for c, q in p.items():
            print(f"     {c:20s} flips {q['handover_decisions_changed_between_two_noise_draws']:.3f} dV {q['mean_return_change_vs_noise_free']:+.4f} "
                  f"sd {q['per_episode_sd_of_paired_return_difference']:.3f} se400 {q['se_added_n400']:.4f}")
        print("     planted", r["line_cost_of_a_planted_take_shift_calibrated_logodds"])
    print(json.dumps({m: {k: round(v['median'], 4) for k, v in d.items()} for m, d in out["swap_spearman"].items()}, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
