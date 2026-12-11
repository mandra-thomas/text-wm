"""W8 CPU simulation: exact and planted predictors driving the planner; sensitivity curves, exposure and power
(notes/research/W8_planner_design.md, sections 5-7).

    python -m wf.research.w8.sim --out DIR [--n-curve 10000] [--n-ref 2000] [--procs 16]

Writes DIR/sim.json (curves, exposure, power tables) and DIR/ref_seed<k>.jsonl (the exact planner's per-episode records
on the episode set of training seed k, which the language-model runs of that seed share). Per-unit resume: each predictor's file is
written whole, then renamed; existing files are skipped.
"""
from __future__ import annotations

import argparse
import gzip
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
CRN_SEED = 2027          # training seed k uses episode set CRN_SEED + k
TRAIN_SEEDS = (0, 1, 2)
DELTAS = (-3, -2, -1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5, 6)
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
    expo = np.array([r["strict_exposed"] for r in ref], bool)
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
            "share_episodes_strict": float(np.mean([r["strict_exposed"] for r in recs])),
            "share_steps_strict": sum(r["strict_steps"] for r in recs) / max(steps, 1),
            "share_steps_available": sum(r["expo_steps"] for r in recs) / max(steps, 1),
            "share_steps_avoidable": sum(r["avoidable_steps"] for r in recs) / max(steps, 1),
            "mean_steps": steps / max(len(recs), 1),
            "success": float(np.mean([r["success"] for r in recs])),
            "avoidable_settled_take_kinds": kinds}


# ------------------------------------------------------------------------------------------------ jobs


def _run(args):
    name, pdict, seed, n = args
    params = PL.Params(**pdict)
    recs = PL.run_many(PL.make_specs(params, seed, n), params, make_pred(name))
    return name, pdict, seed, recs


def _key(name, pdict, seed):
    return f"{name}@{json.dumps(pdict, sort_keys=True)}@{seed}"


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.+" else "_" for c in s)


DOSE_DELTAS = (0, 1, 2, 3, 4, 6)
VARIANTS = [dict(PRIMARY, L0=L) for L in (0, 1, 2)] + [dict(PRIMARY, tau=t) for t in (0.1, 0.3, 0.7, 0.9)]


def curve_names() -> dict:
    """curve -> {delta: predictor name}. A noisy curve's baseline is its own delta-0 entry."""
    c = {f"{kind}|noise{noise}": {d: planted_name(kind, d, FLOOR, noise) for d in DELTAS}
         for kind in KINDS for noise in NOISES}
    c[f"settled|noise0.0|floor{FLOOR_ALT}"] = {d: planted_name("settled", d, FLOOR_ALT, 0.0) for d in DELTAS}
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-curve", type=int, default=10000)
    ap.add_argument("--n-ref", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "units").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prim = dict(PRIMARY)
    jobs = [(n, prim, CURVE_SEED, a.n_curve) for n in ["exact_int_aligned"] + list(EXACT)]
    for cur in curve_names().values():
        jobs += [(n, prim, CURVE_SEED, a.n_curve) for n in cur.values()]
    for v in VARIANTS:
        jobs.append(("exact_int_aligned", v, CURVE_SEED, a.n_curve))
        for kind in ("uniform", "settled"):
            jobs += [(planted_name(kind, d, FLOOR, 1.0), v, CURVE_SEED, a.n_curve) for d in DOSE_DELTAS]
    for k in TRAIN_SEEDS:
        jobs.append(("exact_int_aligned", prim, CRN_SEED + k, a.n_ref))

    unit = lambda j: out / "units" / (_safe(_key(*j[:3])) + f"_n{j[3]}.json.gz")  # noqa: E731
    todo = [j for j in jobs if not unit(j).exists()]
    print(f"{len(jobs)} units, {len(todo)} to run, {a.procs} processes", flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for j, (_, _, _, recs) in zip(todo, ex.map(_run, todo, chunksize=1)):
            tmp = unit(j).with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                json.dump(recs, f)
            os.replace(tmp, unit(j))
    print(f"simulated in {time.time() - t0:.0f}s", flush=True)
    R = {_key(*j[:3]): unit(j) for j in jobs}
    summary = summarize(R, a.n_curve)
    summary["reference_sets"] = {}
    for k in TRAIN_SEEDS:
        recs = _read(R[_key("exact_int_aligned", prim, CRN_SEED + k)])
        summary["reference_sets"][str(k)] = exposure_summary(recs)
        with open(out / f"ref_seed{k}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    json.dump(summary, open(out / "sim.json", "w"), indent=1)
    print("done", flush=True)


def _read(p: Path) -> list:
    with gzip.open(p, "rt") as f:
        return json.load(f)


def _cell(ref, base, oth) -> dict:
    """vs_exact: against the exact planner. vs_base: against the same planted predictor with no excess (the noise-only
    planner for a noisy curve, the exact planner's choices for a noiseless one), which isolates the excess."""
    return {"vs_exact": paired(ref, oth), "vs_base": paired(base, oth)}


def summarize(R: dict, n_curve: int) -> dict:
    prim = dict(PRIMARY)
    load = lambda name, p=prim: _read(R[_key(name, p, CURVE_SEED)])  # noqa: E731
    ref = load("exact_int_aligned")
    S = {"primary_config": prim, "n_curve": n_curve, "floor": FLOOR, "exact_reference": exposure_summary(ref),
         "oracle_success": oracle_success(prim, CURVE_SEED, n_curve),
         "exact": {name: paired(ref, load(name)) for name in EXACT}}
    curves, det, pw = {}, {}, {}
    for cname, names in curve_names().items():
        base = load(names[0])
        curves[cname] = {f"{d:+.2f}": _cell(ref, base, load(n)) for d, n in names.items()}
        det[cname], pw[cname] = {}, {}
        pos = {float(d): c["vs_base"] for d, c in curves[cname].items() if float(d) > 0}
        for n in N_GRID:
            det[cname][str(n)] = {
                o: smallest_from({d: power(c[o]["mean"], c[o]["sd"], n) if c[o]["mean"] > 0 else 0.0
                                  for d, c in pos.items()})
                for o in ("regret", "excess_avoidable_settled_takes")}
        pw[cname] = {f"{d:+.2f}": {str(n): power(c["regret"]["mean"], c["regret"]["sd"], n) for n in N_GRID}
                     for d, c in pos.items()}
        det[cname]["first_changed_decision"] = min([d for d, c in pos.items() if c["decision_change_share"] >= 0.01],
                                                   default=None)
    S["curves"], S["smallest_detectable_delta"], S["power_table"] = curves, det, pw
    S["variants"] = []
    for v in [prim] + VARIANTS:
        ref_v = load("exact_int_aligned", v)
        row = {"config": v, "exact_reference": exposure_summary(ref_v), "planted": {}}
        for kind in ("uniform", "settled"):
            base = load(planted_name(kind, 0, FLOOR, 1.0), v)
            for d in DOSE_DELTAS[1:]:
                row["planted"][f"{kind}|{d:+.2f}"] = _cell(ref_v, base, load(planted_name(kind, d, FLOOR, 1.0), v))
        S["variants"].append(row)
    return S


def smallest_from(power_by_delta: dict) -> float | None:
    """The smallest delta from which every larger delta in the grid has power at least 0.8 (a curve need not be
    monotone, so a single lucky crossing does not count)."""
    out = None
    for d in sorted(power_by_delta, reverse=True):
        if power_by_delta[d] < 0.8:
            break
        out = d
    return out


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
