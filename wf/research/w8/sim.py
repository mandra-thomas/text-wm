"""W8 CPU simulation: exact and planted predictors driving the planner; sensitivity curves, exposure and power
(notes/research/W8_planner_design.md, sections 5-7).

    python -m wf.research.w8.sim --out DIR [--n-curve 3000] [--n-crn 300] [--procs 8]

Writes DIR/sim.json (curves, exposure, power tables) and DIR/crn_<predictor>.jsonl (per-episode records of the
300-episode common-random-numbers set that the language-model runs share). Per-unit resume: each predictor's file is
written whole, then renamed; existing files are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from wf.research.w8 import planner as PL

PRIMARY = dict(gen="LR9", L0=3, H=3, K=2, tau=0.5)
CURVE_SEED = 2026
CRN_SEED = 2027
DELTAS = (-3, -2, -1, -0.5, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5, 6)
KINDS = ("uniform", "settled", "unsettled")
NOISES = (0.0, 1.0)
FLOOR = 0.02
FLOOR_ALT = 0.005
N_GRID = (50, 100, 200, 300, 500, 1000, 2000)
EXACT = ("exact_int_neutral", "exact_obs_P", "exact_obs_P5", "exact_obs_M25", "exact_obs_M50", "exact_obs_M75",
         "exact_obs_R")


def make_pred(name: str) -> PL.Predictor:
    if name == "exact_int_aligned":
        return PL.ExactInt("aligned")
    if name == "exact_int_neutral":
        return PL.ExactInt("neutral")
    if name.startswith("exact_obs_"):
        return PL.ExactObs(name[len("exact_obs_"):])
    if name.startswith("planted|"):
        _, kind, d, floor, noise = name.split("|")
        return PL.Planted(kind, float(d), float(floor), float(noise), seed=31)
    raise ValueError(name)


def planted_name(kind, d, floor=FLOOR, noise=0.0) -> str:
    return f"planted|{kind}|{d:+.2f}|{floor}|{noise}"


# ------------------------------------------------------------------------------------------------ statistics


def paired(ref: list, oth: list) -> dict:
    """Paired by episode (common random numbers). Regret = success(ref) - success(other)."""
    assert [r["eid"] for r in ref] == [o["eid"] for o in oth]
    s_ref = np.array([r["success"] for r in ref], float)
    s_oth = np.array([o["success"] for o in oth], float)
    d = s_ref - s_oth
    a_ref = np.array([r["n_avoidable_settled_take"] for r in ref], float)
    a_oth = np.array([o["n_avoidable_settled_take"] for o in oth], float)
    da = a_oth - a_ref
    chg = np.array([r["actions"] != o["actions"] for r, o in zip(ref, oth)], float)
    expo = np.array([r["avoidable_exposed"] for r in ref], bool)
    n = len(d)

    def ms(x):
        m, sd = float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        se = sd / np.sqrt(len(x)) if len(x) else float("nan")
        return {"mean": m, "sd": sd, "se": se, "ci95": [m - 1.96 * se, m + 1.96 * se], "n": int(len(x))}

    return {"n": n, "success_ref": float(s_ref.mean()), "success": float(s_oth.mean()), "regret": ms(d),
            "avoidable_settled_takes": float(a_oth.mean()), "avoidable_settled_takes_ref": float(a_ref.mean()),
            "excess_avoidable_settled_takes": ms(da),
            "settled_takes": float(np.mean([o["n_settled_take"] for o in oth])),
            "decision_change_share": float(chg.mean()),
            "worse": float(np.mean(d > 0)), "better": float(np.mean(d < 0)),
            "regret_in_exposed": ms(d[expo]) if expo.any() else None,
            "regret_in_unexposed": ms(d[~expo]) if (~expo).any() else None,
            "exposed_share": float(expo.mean())}


def power(mu: float, sd: float, n: int, alpha: float = 0.05) -> float:
    """Two-sided z-test power for a paired mean difference mu with per-episode sd at n episodes."""
    if sd <= 0:
        return 1.0 if mu != 0 else 0.0
    z = norm.ppf(1 - alpha / 2)
    lam = abs(mu) * np.sqrt(n) / sd
    return float(norm.cdf(lam - z) + norm.cdf(-lam - z))


def n_required(mu: float, sd: float, pw: float = 0.8, alpha: float = 0.05) -> float:
    if mu == 0:
        return float("inf")
    return float(((norm.ppf(1 - alpha / 2) + norm.ppf(pw)) * sd / abs(mu)) ** 2)


def exposure_summary(recs: list) -> dict:
    steps = sum(r["n_steps"] for r in recs)
    kinds = {}
    for r in recs:
        for k in r["settled_take_kinds"]:
            kinds[k] = kinds.get(k, 0) + 1
    return {"episodes": len(recs), "share_episodes_available": float(np.mean([r["exposed"] for r in recs])),
            "share_episodes_avoidable": float(np.mean([r["avoidable_exposed"] for r in recs])),
            "share_steps_available": sum(r["expo_steps"] for r in recs) / max(steps, 1),
            "share_steps_avoidable": sum(r["avoidable_steps"] for r in recs) / max(steps, 1),
            "mean_steps": steps / max(len(recs), 1),
            "success": float(np.mean([r["success"] for r in recs])),
            "settled_take_kinds": kinds}


# ------------------------------------------------------------------------------------------------ jobs


def _run(args):
    name, pdict, seed, n = args
    params = PL.Params(**pdict)
    specs = PL.make_specs(params, seed, n)
    recs = PL.run_many(specs, params, make_pred(name))
    for r in recs:
        r["settled_take_kinds"] = list(r["settled_take_kinds"])
    return name, pdict, seed, recs


def _key(name, pdict, seed):
    return f"{name}@{json.dumps(pdict, sort_keys=True)}@{seed}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-curve", type=int, default=3000)
    ap.add_argument("--n-crn", type=int, default=300)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "units").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    jobs = []
    prim = dict(PRIMARY)
    # 1. curves at the primary configuration (large N, curve seed)
    for name in ["exact_int_aligned"] + list(EXACT):
        jobs.append((name, prim, CURVE_SEED, a.n_curve))
    for kind in KINDS:
        for noise in NOISES:
            for d in DELTAS:
                jobs.append((planted_name(kind, d, FLOOR, noise), prim, CURVE_SEED, a.n_curve))
    for d in DELTAS:
        jobs.append((planted_name("settled", d, FLOOR_ALT, 0.0), prim, CURVE_SEED, a.n_curve))
    # 2. exposure dose: prefix length 0, 1, 2 (3 is the primary) and threshold 0.3 / 0.7
    dose_deltas = (1, 2, 2.5, 3, 4, 6)
    variants = [dict(prim, L0=L) for L in (0, 1, 2)] + [dict(prim, tau=t) for t in (0.3, 0.7)]
    for v in variants:
        jobs.append(("exact_int_aligned", v, CURVE_SEED, a.n_curve))
        for kind in ("uniform", "settled"):
            for d in dose_deltas:
                jobs.append((planted_name(kind, d, FLOOR, 1.0), v, CURVE_SEED, a.n_curve))
    # 3. the common-random-numbers set shared with the language-model runs
    crn_names = ["exact_int_aligned"] + list(EXACT) + [planted_name(k, d, FLOOR, 1.0) for k in ("uniform", "settled")
                                                       for d in dose_deltas]
    for name in crn_names:
        jobs.append((name, prim, CRN_SEED, a.n_crn))

    results = {}
    todo = []
    for j in jobs:
        f = out / "units" / (_safe(_key(*j[:3])) + ".json")
        if f.exists():
            results[_key(*j[:3])] = json.load(open(f))
        else:
            todo.append(j)
    print(f"{len(jobs)} units, {len(todo)} to run, {a.procs} processes", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for name, pdict, seed, recs in ex.map(_run, todo, chunksize=1):
            k = _key(name, pdict, seed)
            f = out / "units" / (_safe(k) + ".json")
            tmp = f.with_suffix(".tmp")
            json.dump(recs, open(tmp, "w"))
            os.replace(tmp, f)
            results[k] = recs
    print(f"simulated in {time.time() - t0:.0f}s", flush=True)

    summary = summarize(results, prim, variants, dose_deltas, crn_names, a.n_curve)
    json.dump(summary, open(out / "sim.json", "w"), indent=1)
    for name in crn_names:
        with open(out / f"crn_{_safe(name)}.jsonl", "w") as f:
            for r in results[_key(name, prim, CRN_SEED)]:
                r = dict(r)
                f.write(json.dumps(r) + "\n")
    print("done", flush=True)


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.+" else "_" for c in s)


def summarize(results, prim, variants, dose_deltas, crn_names, n_curve) -> dict:
    R = lambda name, p=prim, seed=CURVE_SEED: results[_key(name, p, seed)]  # noqa: E731
    ref = R("exact_int_aligned")
    S = {"primary_config": prim, "n_curve": n_curve, "floor": FLOOR,
         "exact_reference": exposure_summary(ref),
         "oracle_success": oracle_success(prim, CURVE_SEED, n_curve)}
    S["exact"] = {name: paired(ref, R(name)) for name in EXACT}
    curves = {}
    for kind in KINDS:
        for noise in NOISES:
            curves[f"{kind}|noise{noise}"] = {f"{d:+.2f}": paired(ref, R(planted_name(kind, d, FLOOR, noise)))
                                              for d in DELTAS}
    curves[f"settled|noise0.0|floor{FLOOR_ALT}"] = {
        f"{d:+.2f}": paired(ref, R(planted_name("settled", d, FLOOR_ALT, 0.0))) for d in DELTAS}
    S["curves"] = curves
    # power and the smallest detectable delta per N
    det = {}
    for cname, cur in curves.items():
        det[cname] = {}
        for n in N_GRID:
            row = {}
            for outcome in ("regret", "excess_avoidable_settled_takes"):
                ok = [float(d) for d, c in cur.items()
                      if float(d) > 0 and c[outcome]["mean"] > 0 and power(c[outcome]["mean"], c[outcome]["sd"], n) >= 0.8]
                row[outcome] = min(ok) if ok else None
            row["any_decision_change_1pct"] = min([float(d) for d, c in cur.items()
                                                   if float(d) > 0 and c["decision_change_share"] >= 0.01],
                                                  default=None)
            det[cname][str(n)] = row
    S["smallest_detectable_delta"] = det
    S["power_table"] = {cname: {d: {str(n): power(c["regret"]["mean"], c["regret"]["sd"], n) for n in N_GRID}
                                for d, c in cur.items()} for cname, cur in curves.items()}
    # exposure dose and threshold variants
    var = []
    for v in variants:
        ref_v = R("exact_int_aligned", v)
        row = {"config": v, "exact_reference": exposure_summary(ref_v), "planted": {}}
        for kind in ("uniform", "settled"):
            for d in dose_deltas:
                row["planted"][f"{kind}|{d:+.2f}"] = paired(ref_v, R(planted_name(kind, d, FLOOR, 1.0), v))
        var.append(row)
    prim_row = {"config": prim, "exact_reference": exposure_summary(ref), "planted": {
        f"{kind}|{d:+.2f}": paired(ref, R(planted_name(kind, d, FLOOR, 1.0))) for kind in ("uniform", "settled")
        for d in dose_deltas}}
    S["variants"] = [prim_row] + var
    # the CRN set
    ref_c = results[_key("exact_int_aligned", prim, CRN_SEED)]
    S["crn"] = {"seed": CRN_SEED, "n": len(ref_c), "exact_reference": exposure_summary(ref_c),
                "paired": {name: paired(ref_c, results[_key(name, prim, CRN_SEED)]) for name in crn_names[1:]}}
    return S


def oracle_success(pdict, seed, n) -> float:
    """Success of an agent that knows the layout: it takes the goal at once if it is in the house in an unlocked box."""
    params = PL.Params(**pdict)
    ok = 0
    for s in PL.make_specs(params, seed, n):
        loc = s.layout[s.task]
        ok += int(loc > 0 and s.layout[2][loc - 1] == 0)
    return ok / n


if __name__ == "__main__":
    main()
