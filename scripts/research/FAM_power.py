"""FAM power and precision (notes/research/FAM_design.md, section 13), from B2's seed-level OLMo-2-1B values
(notes/research/FAM_b2_reference.json). CPU, seconds.  python scripts/research/FAM_power.py OUT.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import FAM_analysis as F  # noqa: E402

A = F.A
ALPHAS = {"strictest Holm step (0.05/4)": 0.05 / 4, "last Holm step (0.05)": 0.05}
NS = (6, 8)
REPS = 20000


def sd_upper(sd, n, q=0.8):
    return sd * math.sqrt((n - 1) / stats.chi2.ppf(1 - q, n - 1))


def sim_not_replicated(n, sd, true, half, rng):
    """P(F1 is not a positive difference at the strictest step and its 95% upper bound < half of OLMo's)."""
    x = rng.normal(true, sd, size=(REPS, n))
    m, s = x.mean(1), x.std(1, ddof=1)
    se = s / math.sqrt(n)
    up = m + stats.t.ppf(0.975, n - 1) * se
    p = 2 * stats.t.sf(np.abs(m / se), n - 1)
    posdiff = (p <= 0.05 / 4) & (m > 0)        # conservative: the strictest Holm step
    return float(np.mean(~posdiff & (up < half)))


def verdict_resampling(ref) -> dict:
    """The whole pre-specified verdict applied to OLMo-2-1B's own B2 runs (review finding 1): on FAM's planned seed
    sets, and on every subset of B2's 12 seeds of a given size. The key control exists for seeds 3 to 8 only, so in a
    subset with fewer than four of them the best reachable label is "replicated, not attributed"; both labels together
    are "spread against both comparators". Also the share of subsets stopped for competence."""
    from collections import Counter
    from itertools import combinations
    sizes = F.b2_reference_sizes(ref)
    allseeds = sorted({s for (_, _, s) in ref})
    out = {"planned": {}}
    for name, ss in (("seeds 3-5 (no further seed)", (3, 4, 5)), ("seeds 3-6", (3, 4, 5, 6)),
                     ("seeds 3-7", (3, 4, 5, 6, 7)), ("seeds 3-8", (3, 4, 5, 6, 7, 8)),
                     ("seeds 3-10", tuple(range(3, 11))), ("all 12", tuple(allseeds))):
        out["planned"][name] = F.evaluate(ref, list(ss), sizes)["verdict"]["verdict"]
    for k in (5, 6, 8):
        c = Counter(F.evaluate(ref, list(ss), sizes)["verdict"]["verdict"] for ss in combinations(allseeds, k))
        n = sum(c.values())
        out[f"subsets of {k}"] = {"n": n, "shares": {v: c[v] / n for v in sorted(c)},
                                  "spread against both comparators": (c["replicated"] + c["replicated, not attributed"]) / n,
                                  "competence stop": c["not determined: competence"] / n}
    return out


def main():
    out = Path(sys.argv[1])
    ref = F.reference_runs()
    seeds12 = sorted({s for (_, _, s) in ref})
    vals = {
        "F1 (P - PR, retry)": [v["diff"] for v in F.per_seed(ref, "P", "PR", "G_retry", seeds12).values()],
        "F2 (P - S, retry)": [v["diff"] for v in F.per_seed(ref, "P", "S", "G_retry", seeds12).values()],
        "F3 (P - PR, excess)": [v["diff"] for v in F.per_seed(ref, "P", "PR", "E", seeds12).values()],
    }
    s6 = [s for s in seeds12 if s <= 8]
    kc_pm = F.per_seed(ref, "P", "PRm", "G_retry", s6)
    kc_pr = F.per_seed(ref, "P", "PR", "G_retry", s6)
    both = sorted(set(kc_pm) & set(kc_pr))
    vals["P - PRm, retry (6 seeds)"] = [kc_pm[s]["diff"] for s in both]
    res = {"source": "FAM_b2_reference.json (B2 OLMo-2-1B, seeds 3 to 14)", "reps": REPS, "tests": {}}
    for name, v in vals.items():
        n0, m, sd = len(v), float(np.mean(v)), float(np.std(v, ddof=1))
        r = {"n_ref": n0, "olmo_mean": m, "sd": sd, "sd_upper80": sd_upper(sd, n0), "power": {}}
        for k, delta in (("OLMo's effect", m), ("half of OLMo's", m / 2), ("0.5 nats", 0.5)):
            for n in NS:
                for an, a in ALPHAS.items():
                    r["power"][f"{k} | n={n} | {an}"] = [A.power_diff(n, delta, sd, a),
                                                         A.power_diff(n, delta, r["sd_upper80"], a)]
        res["tests"][name] = r
    rng = np.random.default_rng(2026)
    f1 = res["tests"]["F1 (P - PR, retry)"]
    half = f1["olmo_mean"] / 2
    res["not_replicated_branch"] = {
        f"true {t:+.2f} | n={n} | sd {lab}": sim_not_replicated(n, sd, t, half, rng)
        for t in (0.0, 0.5, half, f1["olmo_mean"]) for n in NS
        for lab, sd in (("point", f1["sd"]), ("upper80", f1["sd_upper80"]))}
    # key control: agreement probability when the backbone's effects equal k x OLMo's, with B2's seed covariance
    pm = np.array([kc_pm[s]["diff"] for s in both]); pr = np.array([kc_pr[s]["diff"] for s in both])
    cov = np.cov(np.vstack([pm, pr]))
    kc = {}
    for k in (1.0, 0.5):
        for n in NS:
            x = rng.multivariate_normal([k * pm.mean(), k * pr.mean()], cov, size=(REPS, n))
            mpm, mpr = x[..., 0].mean(1), x[..., 1].mean(1)
            se = x[..., 0].std(1, ddof=1) / math.sqrt(n)
            lo = mpm - stats.t.ppf(0.975, n - 1) * se
            kc[f"effects {k:g} x OLMo's | n={n}"] = float(np.mean((lo > 0) & (mpm >= 0.5 * mpr)))
    res["key_control_agreement"] = kc
    # F4 (dissociated share): no pilot variance exists for this new quantity; assumed seed SDs
    res["F4_assumed"] = {f"effect {d} | sd {s} | n={n} | {an}": A.power_diff(n, d, s, a)
                         for d in (0.10, 0.20) for s in (0.05, 0.10, 0.15) for n in NS for an, a in ALPHAS.items()}
    # cross-family: a seed-paired difference; SD assumed sqrt(2) x B2's F1 SD (no credit for the shared episodes)
    sdx = math.sqrt(2) * f1["sd"]
    res["cross_family_X1"] = {f"difference {d:+.2f} | n={n}": A.power_diff(n, d, sdx, 0.05 / 3)
                              for d in (half, f1["olmo_mean"]) for n in NS}
    res["cross_family_X1"]["P(no difference within 0.5) if equal | n=6, n=8"] = [
        A.prob_equiv(6, sdx, F.CROSS_MARGIN), A.prob_equiv(8, sdx, F.CROSS_MARGIN)]
    res["verdict_resampling"] = verdict_resampling(ref)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
