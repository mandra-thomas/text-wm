"""W8: B's stored per-probe scores placed on the planner's sensitivity curves, and an error-resampling forecast of
closed-loop cost (design section 4). CPU only. Descriptive.

    python -m wf.research.w8.offline --out DIR --b-runs B_RUNS_LR9_DIR --probes PROBES.jsonl [--n 1500] [--procs 8]

The planner's own queries are histories that B's probes do not contain, so stored scores cannot answer them. Two
uses answer what they can, both on LR9 `int` probes with histories of 3 to 5 steps (the planner's query lengths),
without probes about an object already carried (the planner never asks those) or certain successes:

1. Placement. Per run and deployment, the mean log-odds error against the exact interventional probability of the
   aligned task line on uncertain probes, the mean log-odds and mean success probability on settled-failing probes (whose exact
   probability is 0, so the "excess" is read against a floor of 2% or 0.5%), and the spread of the errors.
2. Forecast. A predictor that adds to the exact log-odds an error drawn from the run's own errors in the same stratum
   (settled; exact probability below 0.08; 0.08 to 0.3; 0.3 and above), on the same episodes as the closed loop. Two
   versions bracket the unknown correlation of a model's errors across the six boxes of one state: "independent" draws
   each box separately (too much selection by the planner's maximum, so an upper bound on cost), "shared" uses one
   quantile for all six boxes.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import fit_platt, write_json
from wf.research.w8.sim import CRN_SEED, FLOOR, FLOOR_ALT, PRIMARY, TRAIN_SEEDS, git_head

ARMS = ("rand", "S", "PR", "P", "P5", "M25", "M50", "M75", "R", "Q", "C")   # T excluded: its prompts carry tags
STRATA = ("settled", "low", "mid", "high")
VARIANTS = ("aligned", "neutral", "cal")
DRAWS = ("independent", "shared")
MIN_LEN = 3


def stratum_of(pi: float) -> str:
    if pi <= 1e-12:
        return "settled"
    if pi < 0.08:
        return "low"
    if pi < 0.3:
        return "mid"
    return "high"


def load_run(rdir: Path) -> dict:
    """probe_id -> {role: L_full} for untagged rows of the int set."""
    out: dict = {}
    for line in open(rdir / "scores_final.jsonl"):
        r = json.loads(line)
        if r["set"] == "int" and r["tag_mode"] == "none" and r["role"] in ("aligned", "neutral"):
            out.setdefault(r["probe_id"], {})[r["role"]] = r["L_full"]
    return out


def errors_for_run(scores: dict, probes: dict, min_len: int = MIN_LEN) -> dict:
    """Errors by variant and stratum, and the placement summary."""
    rows = [(p, scores[i]) for i, p in probes.items() if i in scores and {"aligned", "neutral"} <= set(scores[i])]
    pi = np.array([p["cues"]["aligned"]["ref"]["int"] for p, _ in rows])
    La, Ln = (np.array([s[k] for _, s in rows]) for k in ("aligned", "neutral"))
    try:
        a, b = fit_platt(La, pi)
        cal = {"a": a, "b": b, "n": len(rows)}
        Ls = {"aligned": La, "neutral": Ln, "cal": a * La + b}
    except RuntimeError as e:
        cal = {"error": str(e)}
        Ls = {"aligned": La, "neutral": Ln}
    keep = np.array([p["hist_len"] >= min_len and p["settle_type"] != "carried" for p, _ in rows]) & (pi < 1 - 1e-12)
    strata = np.array([stratum_of(x) for x in pi])
    settled, unsettled = keep & (strata == "settled"), keep & (strata != "settled")
    types: dict = {}
    for (p, _), m in zip(rows, settled):
        if m:
            types[p["settle_type"]] = types.get(p["settle_type"], 0) + 1
    out = {"calibration": cal, "n_by_stratum": {s: int((keep & (strata == s)).sum()) for s in STRATA},
           "settled_types": types, "errors": {}, "placement": {}}
    base = PL.base_logodds(pi, FLOOR)
    for v, L in Ls.items():
        e = L - base
        out["errors"][v] = {s: sorted(e[keep & (strata == s)].tolist()) for s in STRATA}
        out["placement"][v] = {
            "unsettled_excess_mean": float(e[unsettled].mean()), "unsettled_error_sd": float(e[unsettled].std()),
            "settled_logodds_mean": float(L[settled].mean()), "settled_error_sd": float(L[settled].std()),
            "settled_prob_mean": float(PL.sigmoid(L[settled]).mean()),
            "settled_commit_share": float(np.mean(PL.sigmoid(L[settled]) >= PRIMARY["tau"])),
            "settled_excess_floor_2pct": float(L[settled].mean() - PL.logit(FLOOR)),
            "settled_excess_floor_half_pct": float(L[settled].mean() - PL.logit(FLOOR_ALT)),
            "n_settled": int(settled.sum()), "n_unsettled": int(unsettled.sum())}
    return out


class Resample(PL.Predictor):
    """Exact log-odds plus an error at a random quantile of the run's errors in the same stratum. The quantiles are
    drawn from (key, episode, step): one per box ("independent") or one for all six ("shared")."""

    def __init__(self, name: str, errors: dict, key: int, draw: str):
        self.name, self.key, self.draw = name, key, draw
        self.errors = {s: np.sort(np.asarray(v, float)) for s, v in errors.items()}

    def __call__(self, st):
        pi = PL.exact_take_probs(st.params.gen, st.goal, st.hist, st.goal)
        u = np.random.default_rng([self.key, 707, st.spec.eid, st.steps_left]).random(len(pi))
        if self.draw == "shared":
            u[:] = u[0]
        x = PL.base_logodds(pi, FLOOR)
        for i, p in enumerate(pi):
            pool = self.errors[stratum_of(p)]
            if len(pool):
                x[i] += pool[int(u[i] * len(pool))]
        return PL.sigmoid(x)


def _forecast(args):
    name, errs, key, seed, n, draw = args
    params = PL.Params(**PRIMARY)
    recs = PL.run_many(PL.make_specs(params, CRN_SEED + seed, n), params, Resample(name, errs, key, draw))
    return name, draw, {k: [r[k] for r in recs] for k in ("spec", "xsuccess", "n_strict_settled_take")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-runs", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    probes = {}
    for line in open(a.probes):
        p = json.loads(line)
        if p["gen"] == "LR9" and p["set"] == "int":
            probes[p["probe_id"]] = p
    runs, missing = {}, []
    for arm in ARMS:
        for seed in TRAIN_SEEDS:
            rdir = Path(a.b_runs) / arm / f"seed{seed}"
            if (rdir / "scores_final.jsonl").exists():
                runs[f"{arm}|{seed}"] = errors_for_run(load_run(rdir), probes)
            else:
                missing.append(f"{arm}|{seed}")
    write_json(out / "placement.json", {"commit": git_head(), "missing": missing, "runs": {
        k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in runs.items()}})
    jobs = []
    for i, (k, v) in enumerate(sorted(runs.items())):
        for j, var in enumerate(VARIANTS):
            if var in v["errors"]:
                jobs += [(f"{k}|{var}", v["errors"][var], 1000 + i * 10 + j, int(k.split("|")[1]), a.n, d)
                         for d in DRAWS]
    fc: dict = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for name, draw, cols in ex.map(_forecast, jobs, chunksize=1):
            fc.setdefault(name, {})[draw] = cols
    write_json(out / "forecast.json", {"commit": git_head(), "runs": fc})
    print("done", flush=True)


if __name__ == "__main__":
    main()
