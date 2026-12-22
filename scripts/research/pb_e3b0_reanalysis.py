"""PB-E3b-0: post hoc, descriptive reanalysis of TLD's stored M05 and M10 per-probe scores against two exact patterns
(notes/research/PB_E3b0_reanalysis.md). CPU, seconds. Reads TLD and B2 run files only; writes nothing into them.

    python scripts/research/pb_e3b0_reanalysis.py --root $R --patterns notes/research/PB_E3_analysis/per_probe_patterns.jsonl \
        --out notes/research/PB_E3_analysis/e3b0_reanalysis.json

$R is text-wm-runs-archive/research_2026-12. Every score file is checked against MANIFEST_TLD_2026-12-15_1459.sha256 or
MANIFEST_B2_2026-12-13_2105.sha256 before use.

Per world and dose: the episode pattern x_ep (exact excess of the episode mixture, TLD's source posterior) and the
step-local pattern x_step (exact excess of the step mixture, E3.0 arm b) at the same share. Step 1: their correlation
over probes of history lengths 1 to 5. Step 2, only where it is at most 0.95: per seed, OLS of the model's excess over
B2's S run of the same seed on both patterns at once (lengths 1 to 5; all lengths reported too). The aggregate
comparison of TLD's observed R with each pattern's exact R is added (same seeds and statistic as TLD's frozen rule).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = list(range(3, 15))
DOSES = {"M05": ("ep05", "step05"), "M10": ("ep10", "step10")}


def manifest(path: Path) -> dict:
    out = {}
    for line in open(path):
        h, f = line.split(None, 1)
        out[f.strip().lstrip("./")] = h
    return out


def load(path: Path, want: str) -> dict:
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == want, path
    out = {}
    for line in b.decode().splitlines():
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def summ(v) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - h), "hi95": float(v.mean() + h), "n": n,
            "n_pos": int((v > 0).sum()), "per_seed": [round(float(x), 4) for x in v]}


def ols(y, *xs):
    X = np.column_stack([np.ones(len(y)), *xs])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return [float(b) for b in beta], float(1 - resid.var() / y.var())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--patterns", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    mt = manifest(a.root / "MANIFEST_TLD_2026-12-15_1459.sha256")
    mb = manifest(a.root / "MANIFEST_B2_2026-12-13_2105.sha256")
    pats = [json.loads(l) for l in open(a.patterns)]
    pb = (a.root / "B2/probes/probes.jsonl").read_bytes()
    assert hashlib.sha256(pb).hexdigest().startswith("39bb76e7faa06422"), "B2 probe file hash"   # review finding 8
    probes = {p["probe_id"]: p for p in map(json.loads, pb.decode().splitlines())}
    exR = json.load(open(a.patterns.parent / "predictions.json"))["worlds"]
    res = {"label": "post hoc, descriptive; does not change TLD's frozen reading", "cells": {}, "n_files_verified": 0}
    Ragg = {}
    for gen in ("LR1", "LR9"):
        pr = [p for p in pats if p["gen"] == gen]
        ids = [p["probe_id"] for p in pr]
        hl = np.array([p["hist_len"] for p in pr])
        m15 = hl > 0
        dint = np.array([math.log(max(min(q, 1 - 1e-9), 1e-9) / (1 - max(min(q, 1 - 1e-9), 1e-9)))
                         for q in [probes[i]["cues"]["aligned"]["ref"]["int"] for i in ids]]) \
            - np.array([math.log(max(min(q, 1 - 1e-9), 1e-9) / (1 - max(min(q, 1 - 1e-9), 1e-9)))
                        for q in [probes[i]["cues"]["other"]["ref"]["int"] for i in ids]])
        e = {}
        for arm in ("S", "P", "M05", "M10"):
            for s in SEEDS:
                rel = f"runs/OLMo-2-0425-1B/{gen}/{arm}/seed{s}/scores_final.jsonl"
                base, man = (a.root / "TLD", mt) if arm in DOSES else (a.root / "B2", mb)
                z = load(base / rel, man[rel])
                res["n_files_verified"] += 1
                e[arm, s] = np.array([z[(i, "aligned")] - z[(i, "other")] for i in ids]) - dint
        for dose, (kep, kst) in DOSES.items():
            xe = np.array([p[kep] for p in pr]); xs = np.array([p[kst] for p in pr]); xP = np.array([p["P"] for p in pr])
            c = {"corr_ep_step_len1to5": float(np.corrcoef(xe[m15], xs[m15])[0, 1]),
                 "corr_ep_step_all": float(np.corrcoef(xe, xs)[0, 1]),
                 "n_len1to5": int(m15.sum())}
            ys = {s: e[dose, s] - e["S", s] for s in SEEDS}
            ybar = np.mean([ys[s] for s in SEEDS], axis=0)
            c["corr_seedmean_with_ep_len1to5"] = float(np.corrcoef(ybar[m15], xe[m15])[0, 1])
            c["corr_seedmean_with_step_len1to5"] = float(np.corrcoef(ybar[m15], xs[m15])[0, 1])
            c["separable"] = c["corr_ep_step_len1to5"] <= 0.95
            if c["separable"]:
                for nm, m in (("len1to5", m15), ("all", np.ones(len(pr), bool))):
                    fits = [ols(ys[s][m], xe[m], xs[m]) for s in SEEDS]
                    one_e = [ols(ys[s][m], xe[m])[1] for s in SEEDS]
                    one_s = [ols(ys[s][m], xs[m])[1] for s in SEEDS]
                    c["regression_" + nm] = {"slope_ep": summ([f[0][1] for f in fits]),
                                             "slope_step": summ([f[0][2] for f in fits]),
                                             "r2_both": summ([f[1] for f in fits]),
                                             "r2_ep_only": summ(one_e), "r2_step_only": summ(one_s)}
            # by-length mean excess over S, nats, beside both exact patterns
            c["by_length_nats"] = {k: {"observed": summ([ys[s][hl == k].mean() for s in SEEDS]),
                                       "exact_episode": float(xe[hl == k].mean()), "exact_step": float(xs[hl == k].mean())}
                                   for k in range(6)}
            # added after the independent review (finding 10): history length as fixed effects, lengths 1 to 5
            D = np.column_stack([(hl[m15] == k).astype(float) for k in range(1, 6)])
            def fe(y, *xs):
                X = np.column_stack([D, *xs]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
                return [float(v) for v in b[5:]], float(1 - (y - X @ b).var() / y.var())
            fl = [fe(ys[s][m15]) for s in SEEDS]; fb = [fe(ys[s][m15], xe[m15], xs[m15]) for s in SEEDS]
            c["fixed_length_regression_len1to5"] = {
                "slope_ep": summ([f[0][0] for f in fb]), "slope_step": summ([f[0][1] for f in fb]),
                "r2_length_only": summ([f[1] for f in fl]), "r2_length_ep": summ([fe(ys[s][m15], xe[m15])[1] for s in SEEDS]),
                "r2_length_step": summ([fe(ys[s][m15], xs[m15])[1] for s in SEEDS]), "r2_length_both": summ([f[1] for f in fb])}
            # R by length, ratio of seed means, beside both exact values (review finding 10)
            arm_ep, arm_st = {"M05": ("TLD_ep05", "b_step05"), "M10": ("TLD_ep10", "b_step10")}[dose]
            c["R_by_length"] = {}
            for k in range(5):
                mk = hl == k
                num = np.mean([e[dose, s][mk].mean() - e["S", s][mk].mean() for s in SEEDS])
                den = np.mean([e["P", s][mk].mean() - e["S", s][mk].mean() for s in SEEDS])
                c["R_by_length"][k] = {"observed": float(num / den), "exact_episode": exR[gen]["R"][arm_ep][f"len{k}"],
                                       "exact_step": exR[gen]["R"][arm_st][f"len{k}"]}
            res["cells"][f"{gen}_{dose}"] = c
            for nm, m in (("overall", np.ones(len(pr), bool)), ("len1to5", m15)):
                for s in SEEDS:
                    Ragg.setdefault((dose, nm, s), []).append(
                        (e[dose, s][m].mean() - e["S", s][m].mean()) / (e["P", s][m].mean() - e["S", s][m].mean()))
    pred = json.load(open(a.patterns.parent / "predictions.json"))["R_pooled"]
    res["aggregate_R"] = {}
    for dose, (kep, kst) in DOSES.items():
        arm_ep = {"M05": "TLD_ep05", "M10": "TLD_ep10"}[dose]
        arm_st = {"M05": "b_step05", "M10": "b_step10"}[dose]
        for nm in ("overall", "len1to5"):
            v = [float(np.mean(Ragg[dose, nm, s])) for s in SEEDS]
            res["aggregate_R"][f"{dose}_{nm}"] = {"observed": summ(v), "exact_episode": pred[arm_ep][nm],
                                                  "exact_step": pred[arm_st][nm]}
    a.out.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main()
    print("files verified", r["n_files_verified"])
    for k, c in r["cells"].items():
        print(k, "corr ep-step len1-5 %.3f (all %.3f) n=%d; seed-mean corr with ep %.3f, with step %.3f; separable %s" % (
            c["corr_ep_step_len1to5"], c["corr_ep_step_all"], c["n_len1to5"], c["corr_seedmean_with_ep_len1to5"],
            c["corr_seedmean_with_step_len1to5"], c["separable"]))
        for nm in ("len1to5", "all"):
            if "regression_" + nm in c:
                g = c["regression_" + nm]
                print("   ", nm, "slope_ep %.3f [%.3f,%.3f] pos %d | slope_step %.3f [%.3f,%.3f] pos %d | R2 both %.3f ep %.3f step %.3f" % (
                    g["slope_ep"]["mean"], g["slope_ep"]["lo95"], g["slope_ep"]["hi95"], g["slope_ep"]["n_pos"],
                    g["slope_step"]["mean"], g["slope_step"]["lo95"], g["slope_step"]["hi95"], g["slope_step"]["n_pos"],
                    g["r2_both"]["mean"], g["r2_ep_only"]["mean"], g["r2_step_only"]["mean"]))
        print("    by length:", {k: (round(v["observed"]["mean"], 3), round(v["exact_episode"], 3), round(v["exact_step"], 3)) for k, v in c["by_length_nats"].items()})
    for k, v in r["aggregate_R"].items():
        o = v["observed"]
        print(k, "obs %.3f [%.3f,%.3f]  exact episode %.3f  exact step %.3f" % (o["mean"], o["lo95"], o["hi95"], v["exact_episode"], v["exact_step"]))
