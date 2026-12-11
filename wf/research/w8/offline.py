"""W8: B's stored per-probe scores placed on the planner's sensitivity curves, and the error-resampling forecast of
closed-loop regret (design section 6.2). CPU only. Exploratory (design section 8).

    python -m wf.research.w8.offline --out DIR --b-runs B_RUNS_LR9_DIR --probes PROBES.jsonl [--procs 8]

The planner's own queries are histories that B's probes do not contain, so stored scores cannot answer them. Two
uses of the stored scores answer what they can:

1. Placement. Per run, the mean log-odds error of the model's aligned-task score against the exact interventional
   probability (clipped to [floor, 1 - floor]) on settled probes (the effective settled excess) and on unsettled probes
   (the effective level excess), and the share of settled probes the model would commit to at the planner's
   threshold. The analysis reads the planted curves at these values.
2. Forecast. A predictor that adds to the exact interventional log-odds an error drawn from the run's own empirical
   errors on probes of the same stratum (settled; exact probability below 0.08; 0.08 to 0.3; 0.3 and above),
   restricted to histories of 3 to 5 steps (the planner's query lengths). It is run on the same episodes as the
   language-model closed loop, so forecast and actual regret can be compared episode by episode. The draws are
   independent across queries; a real model's errors are correlated within a history, which the comparison with the
   closed loop measures.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8.sim import CRN_SEED, CURVE_SEED, FLOOR, PRIMARY, paired
from wf.research.w8.lm_loop import fit_platt

ARMS = ("rand", "S", "PR", "P", "P5", "M25", "M50", "M75", "R", "Q", "C")   # T excluded: its prompts carry tags
SEEDS = (0, 1, 2)
STRATA = ("settled", "low", "mid", "high")
ROLES = ("aligned", "neutral", "cal")
MIN_LEN = 3
N_FORECAST_CURVE = 3000


def stratum_of(pi: float) -> str:
    if pi <= 1e-12:
        return "settled"
    if pi < 0.08:
        return "low"
    if pi < 0.3:
        return "mid"
    return "high"


def load_run(rdir: Path, probes: dict) -> dict:
    """Per probe of the LR9 int set: aligned and neutral L_full (untagged rows)."""
    out = {}
    for line in open(rdir / "scores_final.jsonl"):
        r = json.loads(line)
        if r["set"] != "int" or r["tag_mode"] != "none" or r["role"] not in ("aligned", "neutral"):
            continue
        out.setdefault(r["probe_id"], {})[r["role"]] = r["L_full"]
    return out


def errors_for_run(scores: dict, probes: dict, min_len: int) -> dict:
    """Per role and stratum, the model's log-odds error against the exact interventional probability of the
    *aligned* task line (the planner's target in every deployment), with the probe's exact probability clipped."""
    rows = [(pid, s) for pid, s in scores.items() if pid in probes and "aligned" in s and "neutral" in s]
    pis = np.array([probes[pid]["cues"]["aligned"]["ref"]["int"] for pid, _ in rows])
    La = np.array([s["aligned"] for _, s in rows])
    Ln = np.array([s["neutral"] for _, s in rows])
    a, b = fit_platt(La, pis)
    Lc = a * La + b
    lens = np.array([probes[pid]["hist_len"] for pid, _ in rows])
    det_one = np.array([pi >= 1 - 1e-12 for pi in pis])
    base = PL.logit(np.clip(pis, FLOOR, 1 - FLOOR))
    strata = np.array([stratum_of(p) for p in pis])
    keep = (lens >= min_len) & ~det_one
    out = {"calibration": {"a": a, "b": b, "n": int(len(rows))}, "n_by_stratum": {}, "errors": {}}
    for role, L in (("aligned", La), ("neutral", Ln), ("cal", Lc)):
        out["errors"][role] = {}
        for s in STRATA:
            m = keep & (strata == s)
            out["errors"][role][s] = (L[m] - base[m]).tolist()
            out["n_by_stratum"][s] = int(m.sum())
    # placement summaries (all lengths and the planner's lengths)
    summ = {}
    for tag, mask in (("all_lengths", ~det_one), (f"len{min_len}plus", keep)):
        summ[tag] = {}
        for role, L in (("aligned", La), ("neutral", Ln), ("cal", Lc)):
            e = L - base
            sm = mask & (strata == "settled")
            um = mask & (strata != "settled")
            summ[tag][role] = {
                "settled_excess_mean": float(e[sm].mean()) if sm.any() else None,
                "settled_excess_median": float(np.median(e[sm])) if sm.any() else None,
                "unsettled_excess_mean": float(e[um].mean()) if um.any() else None,
                "by_stratum_mean": {s: float(e[mask & (strata == s)].mean()) if (mask & (strata == s)).any()
                                    else None for s in STRATA},
                "settled_commit_share": float(np.mean(PL.sigmoid(L[sm]) >= PRIMARY["tau"])) if sm.any() else None,
                "settled_prob_mean": float(np.mean(PL.sigmoid(L[sm]))) if sm.any() else None,
                "n_settled": int(sm.sum()), "n_unsettled": int(um.sum())}
    out["placement"] = summ
    return out


class Resample(PL.Predictor):
    """Exact interventional log-odds (clipped) plus an error drawn from the run's empirical errors of the same
    stratum. Draws fixed by (run key, episode, step, box)."""

    def __init__(self, name: str, errors: dict, key: int):
        self.name, self.errors, self.key = name, {s: np.asarray(v) for s, v in errors.items()}, key

    def __call__(self, st):
        pi = PL.exact_take_probs(st.params.gen, st.goal, st.hist, st.goal)
        base = PL.base_logodds(pi, FLOOR)
        t = st.params.H - st.steps_left
        rng = np.random.default_rng([self.key, 707, st.spec.eid, t])
        out = np.empty(len(pi))
        for i, p in enumerate(pi):
            pool = self.errors[stratum_of(p)]
            out[i] = base[i] + (pool[rng.integers(0, len(pool))] if len(pool) else 0.0)
        return PL.sigmoid(out)


def _forecast(args):
    name, errs, key, seed, n = args
    params = PL.Params(**PRIMARY)
    specs = PL.make_specs(params, seed, n)
    recs = PL.run_many(specs, params, Resample(name, errs, key))
    return name, seed, recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-runs", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n-crn", type=int, default=300)
    ap.add_argument("--n-curve", type=int, default=N_FORECAST_CURVE)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    probes = {}
    for line in open(a.probes):
        p = json.loads(line)
        if p["gen"] == "LR9" and p["set"] == "int":
            probes[p["probe_id"]] = p
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            rdir = Path(a.b_runs) / arm / f"seed{seed}"
            if not (rdir / "scores_final.jsonl").exists():
                print(f"missing {rdir}", flush=True); continue
            sc = load_run(rdir, probes)
            runs[f"{arm}|{seed}"] = errors_for_run(sc, probes, MIN_LEN)
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in runs.items()},
              open(out / "placement.json", "w"), indent=1)
    jobs = []
    for i, (k, v) in enumerate(sorted(runs.items())):
        for role in ROLES:
            for seed, n in ((CRN_SEED, a.n_crn), (CURVE_SEED, a.n_curve)):
                jobs.append((f"{k}|{role}", v["errors"][role], 1000 + i * 10 + ROLES.index(role), seed, n))
    params = PL.Params(**PRIMARY)
    refs = {seed: PL.run_many(PL.make_specs(params, seed, n), params, PL.ExactInt())
            for seed, n in ((CRN_SEED, a.n_crn), (CURVE_SEED, a.n_curve))}
    res = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for name, seed, recs in ex.map(_forecast, jobs, chunksize=1):
            res[(name, seed)] = recs
    summ = {}
    for (name, seed), recs in sorted(res.items()):
        summ.setdefault(name, {})["crn" if seed == CRN_SEED else "curve"] = paired(refs[seed], recs)
    json.dump(summ, open(out / "forecast.json", "w"), indent=1)
    with open(out / "forecast_crn_episodes.jsonl", "w") as f:
        for (name, seed), recs in sorted(res.items()):
            if seed != CRN_SEED:
                continue
            for r in recs:
                f.write(json.dumps({"run": name, "eid": r["eid"], "success": r["success"],
                                    "n_avoidable_settled_take": r["n_avoidable_settled_take"]}) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
