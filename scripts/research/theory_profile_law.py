"""Two-level profile law for DR3p's value-of-information planner (theory_agent_experience.md section 4.7; prediction
record notes/research/theory_ae_prediction_record_2026-12-14_profile.md, committed before this was run). CPU, one process.

    python scripts/research/theory_profile_law.py --code DR3P_CODE --run DR3P_ARCHIVE/run_full \
        --out notes/research/theory_ae_profile_law.json

r0's aligned-line cached predictions at each training seed, with the unsettled goal takes' log-odds shifted by
delta_root at the first planner decision (history length 3) and by delta_after at longer histories; the shifts are the
arm's minus r0's measured line shifts at the planner's queries (DR3p metrics, per_model[...].distortion, fields
uncertain_root and uncertain_after_empty_look). Predictions are written first; the comparison with DR3p's per-seed
outcomes (per_model[...].voi.d.L and .voi.line_cost.natural) is a separate block of the same output, computed after.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

WT = 0.05518
ARMS = ("rm1", "rmh", "rph", "rp1")
ROOT_LEN = 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.code)
    from wf.research.dr3p import episodes as E, policy as PV
    from wf.research.dr3p.lm import read_cache
    from wf.research.w8c import core as C

    class TwoLevel:
        def __init__(self, cache, gen, d_root, d_after):
            self.cache, self.gen, self.dr, self.da = cache, gen, d_root, d_after
            self.role, self.name = "aligned", "two_level"

        def dists(self, keys):
            out = []
            for k in keys:
                d = self.cache[k]
                g, h, act = k
                if act[0] == "take" and act[1] == g:
                    ex = C.obs_dist_or_none(self.gen, g, h, act)
                    if ex is not None and 1e-12 < float(ex[0]) < 1 - 1e-12:
                        p = float(np.clip(d[0], 1e-15, 1 - 1e-15))
                        x = math.log(p) - math.log1p(-p) + (self.dr if len(h) <= ROOT_LEN else self.da)
                        q = 1.0 / (1.0 + math.exp(-x))
                        d = np.array([q, 1.0 - q])
                out.append(d)
            return out

    run = Path(a.run)
    M = json.load(open(run / "analysis" / "DR3p_metrics.json"))
    seeds = M["seeds"]
    pred = {arm: {"profile": [], "level": []} for arm in ARMS}
    for seed in seeds:
        rec = E.read(run / "refs" / "episodes" / "LR1" / f"seed{seed}.json")
        pairs = E.specs_of(rec)
        specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
        params = E.params("LR1")
        L = [i for i, s in enumerate(strata) if s == "L"]
        T = [i for i, s in enumerate(strata) if s == "T"]
        ov = np.array([v for v, _ in PV.episode_values(C.Cached(C.Exact("LR1")), specs, params, "voi")])
        cache = read_cache(run / "lm" / "r0" / f"seed{seed}" / "aligned_cache.jsonl.gz")

        def outcome(pr):
            pv = PV.episode_values(C.Cached(pr), specs, params, "voi")
            tf = np.array([x[0] == "take" for _, x in pv], float)
            reg = 100 * (ov - np.array([v for v, _ in pv]))
            return float(tf[L].mean()), float(WT * reg[T].mean() + (1 - WT) * reg[L].mean())
        base = outcome(TwoLevel(cache, "LR1", 0.0, 0.0))
        d0 = M["per_model"][f"r0|{seed}"]["distortion"]
        for arm in ARMS:
            da_ = M["per_model"][f"{arm}|{seed}"]["distortion"]
            dr = da_["uncertain_root"] - d0["uncertain_root"]
            df = da_["uncertain_after_empty_look"] - d0["uncertain_after_empty_look"]
            for var, (x, y) in (("profile", (dr, df)), ("level", ((dr + df) / 2, (dr + df) / 2))):
                o = outcome(TwoLevel(cache, "LR1", x, y))
                pred[arm][var].append({"seed": seed, "delta_root": x, "delta_after": y,
                                       "H1": o[0] - base[0], "H3": o[1] - base[1]})
        print(seed, flush=True)
    out = {"record": "theory_ae_prediction_record_2026-12-14_profile.md", "predictions": pred}
    json.dump(out, open(a.out, "w"), indent=1)
    # comparison, after the predictions are on disk
    from scipy import stats
    cmp_ = {}
    for arm in ARMS:
        obsH1 = [M["per_model"][f"{arm}|{s}"]["voi"]["d"]["L"] - M["per_model"][f"r0|{s}"]["voi"]["d"]["L"] for s in seeds]
        obsH3 = [M["per_model"][f"{arm}|{s}"]["voi"]["line_cost"]["natural"]
                 - M["per_model"][f"r0|{s}"]["voi"]["line_cost"]["natural"] for s in seeds]
        def ci(v):
            v = np.asarray(v, float)
            m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
            q = float(stats.t.ppf(0.975, len(v) - 1))
            return {"mean": m, "lo": m - q * se, "hi": m + q * se}
        c = {"observed_H1": ci(obsH1), "observed_H3": ci(obsH3)}
        for var in ("profile", "level"):
            pH1 = [r["H1"] for r in pred[arm][var]]
            pH3 = [r["H3"] for r in pred[arm][var]]
            c[var] = {"pred_H1": float(np.mean(pH1)), "pred_H3": float(np.mean(pH3)),
                      "pearson_H1": float(np.corrcoef(pH1, obsH1)[0, 1]) if np.std(pH1) > 0 else None}
        c["mean_delta_root"] = float(np.mean([r["delta_root"] for r in pred[arm]["profile"]]))
        c["mean_delta_after"] = float(np.mean([r["delta_after"] for r in pred[arm]["profile"]]))
        if arm == "rp1":
            inH1 = c["observed_H1"]["lo"] <= c["profile"]["pred_H1"] <= c["observed_H1"]["hi"]
            inH3 = c["observed_H3"]["lo"] <= c["profile"]["pred_H3"] <= c["observed_H3"]["hi"]
            c["reading"] = {(True, True): "profile law holds for rp1", (True, False): "holds for the share only",
                            (False, True): "holds for the cost only", (False, False): "fails"}[(inH1, inH3)]
            c["level_control_below_0.05"] = c["level"]["pred_H1"] < 0.05
        cmp_[arm] = c
    out["comparison"] = cmp_
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(o["comparison"], indent=1))
