"""OB power by simulation (CPU; no model): how often each pre-registered test reaches each reading at the seed counts
that can actually run, under learned fractions and seed variances taken from DR3 and B2.

Seed-level model. Arm a's U-item excess at seed s is  f * exact_a + b_a + u_s + e_{a,s},  with u_s a seed effect shared
by every arm of the seed (common random numbers make it cancel in paired contrasts) and e_{a,s} ~ N(0, sd^2 / 2), so a
seed-paired difference between two arms has standard deviation sd. f is the learned fraction (common to every arm: the
log-linear pooling learner of the theory note, section 1.5); b_a is a nuisance offset (0 except in the "R offset"
scenarios, where R carries +0.15 nats more than S). Settled (N0) shifts: kappa * f * exact_a (a leak of a fraction
kappa of the arm's learned excess; kappa = 0 is DR3's finding on Qwen) plus independent noise with paired-difference
standard deviation SD_SETTLED; the interaction is the U excess minus the N0 shift.

Variance sources (paired-difference standard deviation over seeds, nats): DR3 (Qwen3-1.7B-Base, house) rm1 minus r0
on unsettled probes, about 0.18 (DR3_results.md: 95% CI -1.964 to -1.809 at n = 23); B2 (OLMo 2 1B) settled contrasts,
about 0.45 (B2_power.json, test 1 per-generator values); 1.0 pessimistic (OB's coupled signal is about 13 times sparser
than DR3's; review finding 8). Settled: 0.60 (DR3's T5, 95% CI -0.294 to +0.229 at n = 23).

    python -m wf.research.ob.power --exact-json EXACT.json --out power.json [--n-sim 4000]
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy import stats

from wf.research.ob import config as C

SDS = {"DR3-like": 0.18, "B2-like": 0.45, "pessimistic": 1.0}
SD_SETTLED = 0.60
FRACTIONS = (0.85, 0.6, 0.3, 0.15)
SEEDS = (3, 4, 5, 6, 8)
KAPPAS = (0.0, 0.25)
FAM_M = (("T1", "P", "R", "u"), ("T2", "P", "S", "u"), ("T3", "A", "S", "u"), ("T4", "R", "S", "u"))
FAM_F = (("F1", "P", "R", "n0"), ("F2", "P", "R", "int"), ("F3", "A", "R", "n0"))


def _holm(P: np.ndarray) -> np.ndarray:
    k = P.shape[1]
    order = np.argsort(P, 1)
    sp = np.take_along_axis(P, order, 1)
    adj = np.maximum.accumulate(np.minimum(1, sp * (k - np.arange(k))), 1)
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, 1)
    return out


def _family(diffs: dict, fam, n: int) -> dict:
    ps = {}
    for name, *_ in fam:
        d = diffs[name]
        t = d.mean(1) / (d.std(1, ddof=1) / math.sqrt(n))
        ps[name] = 2 * stats.t.sf(np.abs(t), n - 1)
    H = _holm(np.stack([ps[k] for k, *_ in fam], 1))
    out = {}
    t90 = stats.t.ppf(0.95, n - 1)
    for i, (name, *_) in enumerate(fam):
        d = diffs[name]
        m, se = d.mean(1), d.std(1, ddof=1) / math.sqrt(n)
        sig = H[:, i] < C.ALPHA
        out[name] = {"difference_positive": float((sig & (m > 0)).mean()),
                     "difference_negative": float((sig & (m < 0)).mean()),
                     "no_difference": float((~sig & (m - t90 * se > -C.MARGIN) & (m + t90 * se < C.MARGIN)).mean())}
    return out


def _fieller_reading(num, den, exact_ratio, t2_pos, n) -> np.ndarray:
    a, b = num.mean(1), den.mean(1)
    s00 = num.var(1, ddof=1) / n; s11 = den.var(1, ddof=1) / n
    s01 = ((num - a[:, None]) * (den - b[:, None])).sum(1) / (n - 1) / n
    t = stats.t.ppf(0.975, n - 1)
    q = b * b - t * t * s11
    disc = np.maximum((a * b - t * t * s01) ** 2 - q * (a * a - t * t * s00), 0)
    lo = ((a * b - t * t * s01) - np.sqrt(disc)) / np.where(q > 0, q, np.nan)
    hi = ((a * b - t * t * s01) + np.sqrt(disc)) / np.where(q > 0, q, np.nan)
    ok = t2_pos & (q > 0)
    inD, inL = (lo <= exact_ratio) & (exact_ratio <= hi), (lo <= 0.25) & (0.25 <= hi)
    lab = np.full(len(a), "not read", dtype=object)
    lab[ok & inD & ~inL] = "probability mixture"
    lab[ok & inL & ~inD] = "log-odds dilution"
    lab[ok & inL & inD] = "both inside"
    lab[ok & ~inL & ~inD] = "neither"
    return lab


def simulate(exact: dict, f: float, sd: float, n: int, n_sim: int, r_offset: float = 0.0, kappa: float = 0.0,
             mix: str = "prob", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mu = {a: f * exact[a] for a in ("S", "P", "A", "R")}
    mu["R"] += r_offset
    mu["M25"] = f * (exact["M25"] if mix == "prob" else 0.25 * exact["P"])
    u = rng.normal(0, 1.0, (n_sim, n))
    U = {a: mu[a] + u + rng.normal(0, sd / math.sqrt(2), (n_sim, n)) for a in mu}
    N0 = {a: kappa * f * exact.get(a, 0.0) + u + rng.normal(0, SD_SETTLED / math.sqrt(2), (n_sim, n))
          for a in ("S", "P", "A", "R")}
    diffs = {}
    for name, a, b, k in FAM_M + FAM_F:
        if k == "u":
            diffs[name] = U[a] - U[b]
        elif k == "n0":
            diffs[name] = N0[a] - N0[b]
        else:
            diffs[name] = (U[a] - N0[a]) - (U[b] - N0[b])
    out = {**_family(diffs, FAM_M, n), **_family(diffs, FAM_F, n)}
    t2_pos = np.zeros(n_sim, bool)
    d = diffs["T2"]
    tt = d.mean(1) / (d.std(1, ddof=1) / math.sqrt(n))
    t2_pos = (2 * stats.t.sf(np.abs(tt), n - 1) * 4 < C.ALPHA) & (d.mean(1) > 0)   # conservative Holm bound
    lab = _fieller_reading(U["M25"] - U["S"], U["P"] - U["S"], exact["M25"] / exact["P"], t2_pos, n)
    out["mixture"] = {k: float((lab == k).mean()) for k in ("probability mixture", "log-odds dilution", "both inside",
                                                            "neither", "not read")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-json", required=True, help="{arm: mean exact excess over the evaluation U items}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sim", type=int, default=4000)
    a = ap.parse_args(argv)
    exact = json.load(open(a.exact_json))
    res = {"exact": exact, "sds": SDS, "sd_settled": SD_SETTLED, "scenarios": {}}
    for sdn, sd in SDS.items():
        for n in SEEDS:
            for f in FRACTIONS:
                for kappa in KAPPAS:
                    res["scenarios"][f"{sdn}|n{n}|f{f}|kappa{kappa}"] = simulate(exact, f, sd, n, a.n_sim, kappa=kappa)
                res["scenarios"][f"{sdn}|n{n}|f{f}|log-odds mixture"] = simulate(exact, f, sd, n, a.n_sim, mix="lo")
            res["scenarios"][f"{sdn}|n{n}|null"] = simulate(exact, 0.0, sd, n, a.n_sim)
            res["scenarios"][f"{sdn}|n{n}|f0.6|R offset 0.15"] = simulate(exact, 0.6, sd, n, a.n_sim, r_offset=0.15)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
