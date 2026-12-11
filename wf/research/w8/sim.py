"""W8 CPU simulation: exact and planted predictors driving the planner; sensitivity curves, exposure and power
(notes/research/W8_planner_design.md, section 6).

    python -m wf.research.w8.sim --out DIR [--n-curve 10000] [--n-ref 1500] [--procs 16]

Writes DIR/sim.json (curves, exposure, power tables) and DIR/ref_seed<k>.jsonl and DIR/ref_noprefix_seed<k>.jsonl (the exact planner's per-episode
records on the episode set of training seed k, which the language-model runs of that seed share). Per-unit resume: each predictor's file is
written whole, then renamed; existing files are skipped.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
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
NOISE_SEED, NOISE_SEED_INDEP = 31, 77      # the second is a no-excess planner with its own, independent errors
N_GRID = (50, 100, 200, 300, 500, 1000, 2000)
EXACT = ("exact_int_neutral", "exact_obs_P", "exact_obs_P5", "exact_obs_M25", "exact_obs_M50", "exact_obs_M75",
         "exact_obs_R", "scale_constant", "scale_random")


def make_pred(name: str) -> PL.Predictor:
    if name == "exact_int_aligned":
        return PL.ExactInt("aligned")
    if name == "exact_int_neutral":
        return PL.ExactInt("neutral")
    if name.startswith("exact_obs_"):
        return PL.ExactObs(name[len("exact_obs_"):])
    if name.startswith("scale_"):
        return PL.Scale(name[len("scale_"):])
    if name.startswith("planted|"):
        _, kind, d, floor, noise, ns = name.split("|")
        return PL.Planted(kind, float(d), float(floor), float(noise), seed=int(ns))
    raise ValueError(name)


def planted_name(kind, d, floor=FLOOR, noise=0.0, noise_seed=NOISE_SEED) -> str:
    return f"planted|{kind}|{d:+.2f}|{floor}|{noise}|{noise_seed}"


# ------------------------------------------------------------------------------------------------ statistics


def mean_sd(x) -> dict:
    x = np.asarray(x, float)
    m, sd = float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else 0.0)
    se = float(sd / np.sqrt(len(x)))
    return {"mean": m, "sd": sd, "se": se, "ci95": [m - 1.96 * se, m + 1.96 * se], "n": int(len(x))}


def paired(ref: list, oth: list) -> dict:
    """Paired by episode (identical specification required). Costs are ref minus other, so positive is worse.
    cost: expected success (the summed exact success probability of the takes made; same mean as realised success,
    smaller variance). regret: realised success."""
    if [r["spec"] for r in ref] != [o["spec"] for o in oth]:
        raise ValueError("episodes are not the same")
    col = lambda rs, k: np.array([r[k] for r in rs], float)  # noqa: E731
    d = col(ref, "success") - col(oth, "success")
    dx = col(ref, "xsuccess") - col(oth, "xsuccess")
    strict = np.array([r["strict_exposed"] for r in ref], bool)
    kinds: dict = {}
    for o in oth:
        for k in o["settled_take_kinds"]:
            kinds[k] = kinds.get(k, 0) + 1
    ds = col(oth, "n_strict_settled_take") - col(ref, "n_strict_settled_take")
    return {"n": len(ref), "success": float(col(oth, "success").mean()), "success_ref": float(col(ref, "success").mean()),
            "xsuccess": float(col(oth, "xsuccess").mean()), "cost": mean_sd(dx), "regret": mean_sd(d),
            "strict_settled_takes": float(col(oth, "n_strict_settled_take").mean()), "excess_strict_takes": mean_sd(ds),
            "avoidable_settled_takes": float(col(oth, "n_avoidable_settled_take").mean()),
            "avoidable_settled_take_kinds": kinds,
            "decision_change_share": float(np.mean([r["actions"] != o["actions"] for r, o in zip(ref, oth)])),
            "extra_strict_take_share": float(np.mean(ds > 0)),
            "worse_share": float(np.mean(dx > 1e-9)), "better_share": float(np.mean(dx < -1e-9)),
            "cost_strictly_exposed": mean_sd(dx[strict]) if strict.any() else None,
            "cost_not_strictly_exposed": mean_sd(dx[~strict]) if (~strict).any() else None}


def power(mu: float, sd: float, n: int, alpha: float = 0.05) -> float:
    """Two-sided z-test power for a paired mean difference mu with per-episode sd at n episodes."""
    if sd <= 0:
        return 1.0 if mu != 0 else 0.0
    z = norm.ppf(1 - alpha / 2)
    lam = abs(mu) * np.sqrt(n) / sd
    return float(norm.cdf(lam - z) + norm.cdf(-lam - z))


def n_required(mu: float, sd: float, pw: float = 0.8, alpha: float = 0.05) -> float | None:
    if mu == 0:
        return None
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
            "xsuccess": float(np.mean([r["xsuccess"] for r in recs])),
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
NOPREFIX = dict(PRIMARY, L0=0)            # the pre-specified secondary configuration of the model runs
VARIANTS = [dict(PRIMARY, L0=L) for L in (0, 1, 2)] + [dict(PRIMARY, tau=t) for t in (0.1, 0.3, 0.7, 0.9)] + \
           [dict(PRIMARY, K=1), dict(PRIMARY, H=4), dict(PRIMARY, L0=0, K=1)]


def curve_names() -> dict:
    """curve -> (floor, noise, {delta: predictor name})."""
    c = {f"{kind}|noise{noise}": (FLOOR, noise, {d: planted_name(kind, d, FLOOR, noise) for d in DELTAS})
         for kind in KINDS for noise in NOISES}
    for noise in NOISES:
        c[f"settled|noise{noise}|floor{FLOOR_ALT}"] = (
            FLOOR_ALT, noise, {d: planted_name("settled", d, FLOOR_ALT, noise) for d in DELTAS})
    return c


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60,
                              cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-curve", type=int, default=10000)
    ap.add_argument("--n-ref", type=int, default=1500)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    out = Path(a.out)
    head = git_head()
    units = out / f"units_{head[:12]}"                 # results of another commit are never reused
    units.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prim = dict(PRIMARY)
    jobs = [(n, prim, CURVE_SEED, a.n_curve) for n in ["exact_int_aligned"] + list(EXACT)]
    for floor, noise, cur in curve_names().values():
        jobs += [(n, prim, CURVE_SEED, a.n_curve) for n in cur.values()]
        jobs.append((planted_name("uniform", 0, floor, noise, NOISE_SEED_INDEP), prim, CURVE_SEED, a.n_curve))
    for v in VARIANTS:
        jobs += [(n, v, CURVE_SEED, a.n_curve) for n in ("exact_int_aligned", "exact_obs_P")]
        for kind in ("uniform", "settled"):
            jobs += [(planted_name(kind, d, FLOOR, 1.0), v, CURVE_SEED, a.n_curve) for d in DOSE_DELTAS]
    for k in TRAIN_SEEDS:
        jobs += [("exact_int_aligned", c, CRN_SEED + k, a.n_ref) for c in (prim, NOPREFIX)]
        jobs += [(planted_name("settled", d, FLOOR, 1.0), prim, CRN_SEED + k, a.n_ref) for d in (0, 2)]
    jobs = list(dict.fromkeys((n, json.dumps(c, sort_keys=True), s, m) for n, c, s, m in jobs))
    jobs = [(n, json.loads(c), s, m) for n, c, s, m in jobs]

    unit = lambda j: units / (_safe(_key(*j[:3])) + f"_n{j[3]}.json.gz")  # noqa: E731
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
    S = summarize(R, a.n_curve)
    S["commit"] = head
    S["reference_sets"] = {}
    for k in TRAIN_SEEDS:
        g = lambda name, c=prim, k=k: _read(R[_key(name, c, CRN_SEED + k)])  # noqa: E731
        for tag, c in (("", prim), ("_noprefix", NOPREFIX)):
            with open(out / f"ref{tag}_seed{k}.jsonl", "w") as f:
                for r in g("exact_int_aligned", c):
                    f.write(json.dumps(r) + "\n")
        S["reference_sets"][str(k)] = {
            "availability": exposure_summary(g("exact_int_aligned")),
            "availability_noprefix": exposure_summary(g("exact_int_aligned", NOPREFIX)),
            "planted_settled_2": paired(g(planted_name("settled", 0, FLOOR, 1.0)), g(planted_name("settled", 2, FLOOR, 1.0)))}
    tmp = out / "sim.json.tmp"
    json.dump(S, open(tmp, "w"), indent=1)
    os.replace(tmp, out / "sim.json")
    print("done", flush=True)


def _read(p: Path) -> list:
    with gzip.open(p, "rt") as f:
        return json.load(f)


OUTCOMES = ("cost", "excess_strict_takes")


def summarize(R: dict, n_curve: int) -> dict:
    prim = dict(PRIMARY)
    load = lambda name, p=prim: _read(R[_key(name, p, CURVE_SEED)])  # noqa: E731
    ref = load("exact_int_aligned")
    S = {"primary_config": prim, "n_curve": n_curve, "floor": FLOOR, "exact_reference": exposure_summary(ref),
         "oracle_success": oracle_success(prim, CURVE_SEED, n_curve),
         "exact": {name: paired(ref, load(name)) for name in EXACT}}
    # the exact P learner, by how many looks the prefix held (review M6)
    obs = load("exact_obs_P")
    S["exact_obs_P_by_prefix_looks"] = {
        str(k): {"share": float(np.mean([r["prefix_looks"] == k for r in ref])),
                 "cost": mean_sd([a["xsuccess"] - b["xsuccess"] for a, b in zip(ref, obs) if a["prefix_looks"] == k])}
        for k in range(PRIMARY["L0"] + 1)}
    curves, det = {}, {}
    for cname, (floor, noise, names) in curve_names().items():
        base = load(names[0])
        indep = load(planted_name("uniform", 0, floor, noise, NOISE_SEED_INDEP))
        cells = {}
        for d, n in names.items():
            oth = load(n)
            cells[f"{d:+.2f}"] = {"vs_exact": paired(ref, oth), "vs_base": paired(base, oth),
                                  "vs_independent": paired(indep, oth)}
        curves[cname] = cells
        det[cname] = {b: {o: {str(n): smallest_from({float(d): power(c[b][o]["mean"], c[b][o]["sd"], n)
                                                     if c[b][o]["mean"] > 0 else 0.0
                                                     for d, c in cells.items() if float(d) > 0}) for n in N_GRID}
                          for o in OUTCOMES} for b in ("vs_base", "vs_independent")}
    S["curves"], S["smallest_detectable_delta"] = curves, det
    S["variants"] = []
    for v in [prim] + VARIANTS:
        ref_v = load("exact_int_aligned", v)
        row = {"config": v, "exact_reference": exposure_summary(ref_v),
               "exact_obs_P": paired(ref_v, load("exact_obs_P", v)), "planted": {}}
        for kind in ("uniform", "settled"):
            base = load(planted_name(kind, 0, FLOOR, 1.0), v)
            for d in DOSE_DELTAS[1:]:
                row["planted"][f"{kind}|{d:+.2f}"] = paired(base, load(planted_name(kind, d, FLOOR, 1.0), v))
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
