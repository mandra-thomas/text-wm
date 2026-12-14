"""Power and error rates of DR's primary family by simulation (notes/research/DR_design.md, section 8).

    python scripts/research/DR_power.py OUT.json

Planning standard deviations are B2's seed-level values at LR1 (B2_metrics.json, `describe` block):
  excess E: privileged arm 0.338, uncoupled arms 0.04 to 0.07  ->  sd_E(rho) = 0.05 + 0.29 |rho|
  settled retry effect: uncoupled arms 0.05 to 0.17; privileged arm 1.33
      optimistic  sd_G(rho) = 0.17
      pessimistic sd_G(rho) = 0.17 + 1.16 |rho|
Arms are simulated as independent within a seed (no credit for within-seed correlation, which would help the slopes).
The exact excess per arm is the committed theory value (DR_refs).
"""
import json
import sys

import numpy as np
from scipy import stats

RHO = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
XSTAR = np.array([-1.941, -0.959, 0.0, 0.886, 1.592])        # exact excess per arm (nats), section 5 of the design
MARG_N, MARG_S = 0.25, 0.10
REPS = 2000


def ttest(v):
    n = len(v); m = v.mean(); sd = v.std(ddof=1); se = sd / np.sqrt(n)
    t = m / se
    p = 2 * stats.t.sf(abs(t), n - 1)
    h90 = stats.t.ppf(0.95, n - 1) * se
    return m, p, (m - h90, m + h90)


def holm(ps):
    order = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for i, k in enumerate(order):
        run = max(run, min(1, (m - i) * ps[k])); out[k] = run
    return out


def simulate(n, c, gamma, kappa, pess, rng, floor=False):
    xc = XSTAR - XSTAR.mean()
    res = {k: {"diff": 0, "nodiff": 0, "reversed": 0, "no_reversal": 0} for k in ("T1", "T2", "T3", "T4", "T5")}
    for _ in range(REPS):
        sdE = 0.05 + 0.29 * np.abs(RHO)
        sdG = 0.17 + (1.16 * np.abs(RHO) if pess else 0)
        mu = np.maximum(c * XSTAR, 0) if floor else c * XSTAR
        E = mu + gamma + rng.normal(0, 1, (n, 5)) * sdE
        G = kappa * XSTAR + rng.normal(0, 1, (n, 5)) * sdG
        sl_E = (E - E.mean(1, keepdims=True)) @ xc / (xc @ xc)
        sl_G = (G - G.mean(1, keepdims=True)) @ xc / (xc @ xc)
        tests = {"T1": (ttest(sl_E), MARG_S), "T2": (ttest(E[:, 0]), MARG_N), "T3": (ttest(E[:, 2]), MARG_N),
                 "T4": (ttest(sl_G), MARG_S), "T5": (ttest(G[:, 0]), MARG_N)}
        keys = list(tests)
        ph = holm(np.array([tests[k][0][1] for k in keys]))
        false = False
        for k, p in zip(keys, ph):
            (m, _, (lo, hi)), mg = tests[k]
            if p <= 0.05:
                res[k]["diff"] += 1
            elif -mg < lo and hi < mg:
                res[k]["nodiff"] += 1
            if k in ("T2", "T5"):
                if p <= 0.05 and m < 0 and not (-mg < lo and hi < mg):      # a non-negligible negative difference
                    res[k]["reversed"] += 1
                elif lo > -mg:
                    res[k]["no_reversal"] += 1
    return {k: {kk: vv / REPS for kk, vv in v.items()} for k, v in res.items()}


def main(out):
    rng = np.random.default_rng(2026_12_12)
    result = {"planning": {"sd_E": "0.05 + 0.29|rho|", "sd_G_optimistic": 0.17, "sd_G_pessimistic": "0.17 + 1.16|rho|",
                           "exact_excess": XSTAR.tolist(), "reps": REPS}}
    scen = {
        # B's fraction learned (about 0.65), a settled slope of 0.25 (B2-like spread at a quarter of the excess slope)
        "expected": dict(c=0.65, gamma=0.0, kappa=0.25, floor=False),
        # the smallest effects the design is meant to detect: excess slope 0.3; settled slope 0.15
        "minimum": dict(c=0.30, gamma=0.0, kappa=0.15, floor=False),
        # magnitude tracks the coupling on the positive side only, with a prior of 0.3 nats (no reversal)
        "no_reversal": dict(c=0.65, gamma=0.3, kappa=0.0, floor=True),
        # the same without a prior: the anti-informed arm's excess is exactly 0
        "no_reversal_no_prior": dict(c=0.65, gamma=0.0, kappa=0.0, floor=True),
        # nothing
        "null": dict(c=0.0, gamma=0.0, kappa=0.0, floor=False),
    }
    for platform, n in (("olmo", 8), ("olmo_6_seeds", 6), ("w6", 30)):
        for pess in (False, True):
            for name, s in scen.items():
                result[f"{platform}|{'pessimistic' if pess else 'optimistic'}|{name}"] = simulate(
                    n, s["c"], s["gamma"], s["kappa"], pess, rng, s["floor"])
    # family-wise false 'difference' rate under the null (any test), OLMo 8 seeds, both SD sets
    for pess in (False, True):
        cnt = 0
        for _ in range(REPS):
            sdE = 0.05 + 0.29 * np.abs(RHO); sdG = 0.17 + (1.16 * np.abs(RHO) if pess else 0)
            E = rng.normal(0, 1, (8, 5)) * sdE; G = rng.normal(0, 1, (8, 5)) * sdG
            xc = XSTAR - XSTAR.mean()
            ps = [ttest((E - E.mean(1, keepdims=True)) @ xc / (xc @ xc))[1], ttest(E[:, 0])[1], ttest(E[:, 2])[1],
                  ttest((G - G.mean(1, keepdims=True)) @ xc / (xc @ xc))[1], ttest(G[:, 0])[1]]
            cnt += (holm(np.array(ps)) <= 0.05).any()
        result[f"fwer_null_olmo8|{'pessimistic' if pess else 'optimistic'}"] = cnt / REPS
    json.dump(result, open(out, "w"), indent=1)
    for k, v in result.items():
        print(k, v)


if __name__ == "__main__":
    main(sys.argv[1])
