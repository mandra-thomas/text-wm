"""Test 7, reading-probability part (design section 12): the planted-shift simulation of section 7 rerun through
analyze.py's own code path (`analyze.family` and `analyze.replication`, i.e. the frozen paired_boot_and_flip with seed
31221003, frozen holm on p_flip_raw, 4-decimal values, the frozen reading module), at each model's N with 200 datasets
per scenario, compared with the stored design-time probabilities within Monte Carlo error.

Usage: python -m wf.research.qfl.readprob --runs <DSPA runs dir holding dscl_depdag/> --out <json> [--nds 200] [--workers 8]
Criterion (fixed before running): every reading probability p of every cell satisfies
|p - p_stored| <= 4 * sqrt(2 * pbar * (1 - pbar) / nds) + 0.005, pbar = (p + p_stored) / 2 (two independent
estimates from nds datasets each; 0.005 for the 3-decimal rounding of the stored values); and every dataset gives
exactly one reading per contrast. Exact equality is not expected (readings at a bound tie depend on summation order).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXPECTED = Path(__file__).resolve().parents[3] / "tests/data/qfl_v4_reading_probs.json"
MODELS = ("qwen3.5-9b", "mistral-7b-v0.3", "qwen3-8b", "gemma4-31b-it")


def load_base(runs: Path, m: str) -> np.ndarray:
    ep: dict = {}
    for f in sorted(glob.glob(str(runs / f"dscl_depdag/{m}/episodes_shard*.jsonl"))):
        for ln in open(f):
            r = json.loads(ln)
            if r["cond"] in ("blind", "aware", "neutral"):
                ep.setdefault(r["game_id"], {})[r["cond"]] = r["steps_used"]
    a = np.array([[v["blind"], v["aware"], v["neutral"]] for v in ep.values() if len(v) == 3], float)
    a[:, 1] -= (a[:, 1] - a[:, 0]).mean()
    a[:, 2] -= (a[:, 2] - a[:, 0]).mean()
    return a


def scenarios(m: str, dscl: dict):
    dB, dN = dscl[m]["B"][0], dscl[m]["N"][0]
    out = []
    for delta in (0.0, 0.25, 0.30, 0.40, 2.3):
        out.append(("primary", delta, (delta, delta, dB, dN)))
    for I in (0.0, 0.25, -0.25, 0.40, -0.40, -2.68):
        out.append(("interaction", I, (2.68 + I, 2.68 + I, 2.68, 2.68)))
    for frac in (0.5, 0.0):
        out.append(("yesno", frac, (0.0, 0.0, frac * dB, frac * dN)))
    return out


def run_scenario(args):
    runs, m, si, nds = args
    from wf.research.qfl import analyze as A
    base = load_base(Path(runs), m)
    N = A.N_CONF[m]
    kind, val, (oB, oN, yB, yN) = scenarios(m, A.SPEC.DSCL)[si]
    rng = np.random.default_rng([31221003, MODELS.index(m), si])
    cnt: dict = {}
    bad = 0

    def add(key, reading):
        cnt.setdefault(key, {})
        cnt[key][reading] = cnt[key].get(reading, 0) + 1

    for _ in range(nds):
        o = base[rng.integers(0, len(base), N)].copy()
        y = base[rng.integers(0, len(base), N)].copy()
        o[:, 1] += oB; o[:, 2] += oB - oN; y[:, 1] += yB; y[:, 2] += yB - yN  # noqa: E702
        J = {"out_blind": o[:, 0], "out_true": o[:, 1], "out_neutral": o[:, 2],
             "yn_blind": y[:, 0], "yn_true": y[:, 1], "yn_neutral": y[:, 2]}
        try:
            if kind == "primary":
                f = A.family({"B": J["out_true"] - J["out_blind"], "N": J["out_true"] - J["out_neutral"]}, "contrast")
                for k, ref in (("B", "blind"), ("N", "neutral")):
                    add(f"primary|{ref}|delta={val}", f[k]["reading"])
            if (kind == "primary" and val == 0.0) or kind == "yesno":
                f = A.family({"B": J["yn_true"] - J["yn_blind"], "N": J["yn_true"] - J["yn_neutral"]}, "contrast")
                lab = "at DS-CL value" if kind == "primary" else f"at {val} x DS-CL value"
                rlab = "true = DS-CL value" if kind == "primary" else f"true = {val} x DS-CL value"
                for k, ref in (("B", "blind"), ("N", "neutral")):
                    add(f"yesno|{ref}|{lab}", f[k]["reading"])
                    add(f"replication|{ref}|{rlab}", A.replication(m, k, f[k])["reading"])
            if kind == "interaction":
                f = A.family({k: (J["out_true"] - J[f"out_{r}"]) - (J["yn_true"] - J[f"yn_{r}"])
                              for k, r in (("B", "blind"), ("N", "neutral"))}, "interaction")
                for k, ref in (("B", "blind"), ("N", "neutral")):
                    add(f"interaction|{ref}|I={val}", f[k]["reading"])
        except AssertionError:
            bad += 1
    return m, {k: {r: c / nds for r, c in v.items()} for k, v in cnt.items()}, bad


def compare(got: dict, exp: dict, nds: int) -> list:
    bad = []
    for m, parts in got.items():
        for key, probs in parts.items():
            part, rest = key.split("|", 1)
            e = exp["models"][m][part][rest]
            for reading in set(e) | set(probs):
                p, q = probs.get(reading, 0.0), e.get(reading, 0.0)
                pb = (p + q) / 2
                tol = 4 * math.sqrt(2 * pb * (1 - pb) / nds) + 0.005
                if abs(p - q) > tol:
                    bad.append((m, key, reading, p, q, round(tol, 4)))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args(argv)
    from wf.research.qfl import analyze as A
    ms = [x for x in a.models.split(",") if x]
    tasks = [(a.runs, m, si, a.nds) for m in ms for si in range(len(scenarios(m, A.SPEC.DSCL)))]
    got: dict = {m: {} for m in ms}
    n_bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for m, res, bad in ex.map(run_scenario, tasks):
            got[m].update(res)
            n_bad += bad
    exp = json.loads(EXPECTED.read_text())
    mism = compare(got, exp, a.nds)
    out = {"n_datasets_per_scenario": a.nds, "not_exactly_one_reading": n_bad, "outside_mc_tolerance": mism,
           "pass": n_bad == 0 and not mism, "models": got}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("not exactly one:", n_bad, "| outside MC tolerance:", len(mism), mism[:5], "| pass:", out["pass"])
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
