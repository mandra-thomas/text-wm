"""OB power by simulation (CPU; no model): how often each primary test and the mixture-shape reading reach each
reading, at the planned seed counts, under learned fractions and seed variances taken from DR3 and B2.

Seed-level model. Arm a's U-item excess at seed s is  f * exact_a + b_a + u_s + e_{a,s},  with u_s a seed effect shared
by every arm of the seed (common random numbers make it cancel in paired contrasts) and e_{a,s} ~ N(0, sd^2 / 2), so a
seed-paired difference between two arms has standard deviation sd. f is the learned fraction (common to every arm:
the log-linear pooling learner of the theory note, section 1.5); b_a is a nuisance offset (0 except in the "R offset"
scenarios, where R carries +0.15 nats more than S, a goal-independent level effect leaking into the contrast).

Variance sources (per-seed standard deviation of a paired excess difference, nats): DR3 (Qwen3-1.7B-Base, house) rm1
minus r0 on unsettled probes: about 0.18 (DR3_results.md, T2 paired: 95% CI -1.964 to -1.809 at n = 23); B2 (OLMo 2
1B) settled P - PR per generator: about 0.45 (B2_power.json, test 1 per-generator values); a pessimistic 1.0 for a
harder format. Exact excesses are the means over the evaluation U items (wf.research.ob.exact; passed in).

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
FRACTIONS = (1.0, 0.85, 0.5, 0.25, 0.12)
SEEDS = (6, 8, 10, 12)
TESTS = (("T1", "P", "R"), ("T2", "P", "S"), ("T3", "A", "S"), ("T4", "R", "S"))


def _read(d: np.ndarray, p_holm: np.ndarray, margin: float, n: int) -> tuple:
    m = d.mean(1)
    se = d.std(1, ddof=1) / math.sqrt(n)
    t90 = stats.t.ppf(0.95, n - 1)
    diff_pos = (p_holm < C.ALPHA) & (m > 0)
    diff_neg = (p_holm < C.ALPHA) & (m < 0)
    nodiff = (~(p_holm < C.ALPHA)) & (m - t90 * se > -margin) & (m + t90 * se < margin)
    return diff_pos, diff_neg, nodiff


def simulate(exact: dict, f: float, sd: float, n: int, n_sim: int, r_offset: float = 0.0, mix: str = "prop_d",
             seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mu = {a: f * exact[a] for a in ("S", "P", "A", "R")}
    mu["R"] += r_offset
    mu["M25"] = f * (exact["M25"] if mix == "prop_d" else 0.25 * exact["P"])
    u = rng.normal(0, 1.0, (n_sim, n))
    arms = {a: mu[a] + u + rng.normal(0, sd / math.sqrt(2), (n_sim, n)) for a in mu}
    ps, diffs = {}, {}
    for name, a, b in TESTS:
        d = arms[a] - arms[b]
        diffs[name] = d
        t = d.mean(1) / (d.std(1, ddof=1) / math.sqrt(n))
        ps[name] = 2 * stats.t.sf(np.abs(t), n - 1)
    P = np.stack([ps[k] for k, _, _ in TESTS], 1)
    order = np.argsort(P, 1)
    sortedp = np.take_along_axis(P, order, 1)
    adj = np.maximum.accumulate(np.minimum(1, sortedp * (len(TESTS) - np.arange(len(TESTS)))), 1)
    holm = np.empty_like(adj)
    np.put_along_axis(holm, order, adj, 1)
    out = {}
    for i, (name, _, _) in enumerate(TESTS):
        dp, dn, nd = _read(diffs[name], holm[:, i], C.MARGIN, n)
        out[name] = {"difference_positive": float(dp.mean()), "difference_negative": float(dn.mean()),
                     "no_difference": float(nd.mean())}
    num = (arms["M25"] - arms["S"])
    den = (arms["P"] - arms["S"])
    exact_ratio = exact["M25"] / exact["P"]
    ok = []
    for k in range(min(n_sim, 600)):       # bootstrap reading of the ratio (the analysis' rule), on a subsample
        bi = rng.integers(0, n, (1000, n))
        nb, db = num[k][bi].mean(1), den[k][bi].mean(1)
        r = nb[db != 0] / db[db != 0]
        lo, hi = np.percentile(r, [2.5, 97.5])
        inD, inL = lo <= exact_ratio <= hi, lo <= 0.25 <= hi
        ok.append("D" if inD and not inL else "L" if inL and not inD else "both" if inD and inL else "neither")
    ok = np.array(ok)
    out["mixture"] = {"prop_d_shape": float((ok == "D").mean()), "linear": float((ok == "L").mean()),
                      "both_inside": float((ok == "both").mean()), "neither": float((ok == "neither").mean())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-json", required=True, help="{arm: mean exact excess over the evaluation U items}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sim", type=int, default=4000)
    a = ap.parse_args(argv)
    exact = json.load(open(a.exact_json))
    res = {"exact": exact, "sds": SDS, "scenarios": {}}
    for sdn, sd in SDS.items():
        for n in SEEDS:
            for f in FRACTIONS:
                for mix in ("prop_d", "linear"):
                    res["scenarios"][f"{sdn}|n{n}|f{f}|{mix}"] = simulate(exact, f, sd, n, a.n_sim, mix=mix)
            res["scenarios"][f"{sdn}|n{n}|null"] = simulate(exact, 0.0, sd, n, a.n_sim)
            res["scenarios"][f"{sdn}|n{n}|f0.85|R offset 0.15"] = simulate(exact, 0.85, sd, n, a.n_sim, r_offset=0.15)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
