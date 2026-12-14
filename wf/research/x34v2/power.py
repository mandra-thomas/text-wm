"""Power by simulation for X34 v2 tests T1-T3 in BabyAI (DRAFT, 2026-12-14; not frozen).

Scale: standardized, as in wf.research.x34v2.analysis (design §6.2):
  T1  d_S = mean(delta_S) / sd(delta_S) on v1's settled failures, margin 0.10;
  T2  d_U = mean(delta_U) / sd(delta_U) on uncertain items, margin 0.10;
  T3  (mean delta_U - mean delta_N0) / pooled sd over U and N0, margin 0.10.
Units: every planted mean is in units of sd(delta_N0) = 1; sd(delta_S) = 1; sd(delta_U) = R (the SD ratio, unknown:
R in {0.5, 1, 2} is the stated assumption range). The planted effects are fixed a priori (0, 0.2, 0.3, 0.5 and a
reversal); none was chosen from any earlier effect size. Under the standardized scale a model's per-item SD in nats
cancels, so the committed per-model SDs (below) do not enter the simulation; they are kept as the record of why a nats
margin would not serve every model.

Fast path: one item per world per class (as the builder gives), independent classes, normal-theory intervals and the
same reading rules as the analysis (Holm over the "positive" tests). `bootstrap_check` re-reads a subsample of
replications with the analysis's own world-clustered bootstrap (wf.research.x34v2.analysis.analyse_model) and reports
how often the two label sets agree.

Committed per-item SDs of the goal shift (nats; mean shift / standardized effect), variance calibration only:
  X2 TextWorld (research/X2-textworld, notes/research/X2_analysis/metrics.json, completing-role C1, yn):
    Llama-3.1-8B 0.95, Mistral-7B 1.48, OLMo-2-7B 0.79, Qwen3-8B 4.89.
  X1 ALFWorld (research/X-items, notes/research/X1_analysis/metrics.json, cells/vs_failure/yn):
    Llama-3.1-8B 2.02, Mistral-7B 1.97, OLMo-2-7B 0.71, Qwen3-8B 2.55.
"""
from __future__ import annotations

import json
import math
import sys
import zlib

import numpy as np
from scipy.stats import norm

X2_SD_NATS = {"llama3.1-8b": 0.95, "mistral-7b-v0.3": 1.48, "olmo2-7b-instruct": 0.79, "qwen3-8b": 4.89}
X1_SD_NATS = {"llama3.1-8b": 2.02, "mistral-7b-v0.3": 1.97, "olmo2-7b-instruct": 0.71, "qwen3-8b": 2.55}
MARGIN = 0.10
SD_RATIOS = (0.5, 1.0, 2.0)
SCENARIOS = {  # (mean delta_S, mean delta_U, mean delta_N0), units of sd(delta_N0)
    "null": (0.0, 0.0, 0.0),
    "settled only": (0.3, 0.0, 0.0),
    "uniform shift, no interaction": (0.3, 0.3, 0.3),
    "account, small": (0.3, 0.5, 0.3),
    "account, medium": (0.3, 0.6, 0.2),
    "account, large": (0.5, 1.0, 0.3),
    "uncertain only": (0.0, 0.3, 0.0),
    "reversal on uncertain": (0.3, -0.3, 0.3),
}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, adj, run = len(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def readings(s: np.ndarray, u: np.ndarray, n0: np.ndarray, margin: float = MARGIN) -> dict:
    """Normal-theory version of the analysis's readings."""
    est = {}
    for k, x in (("T1", s), ("T2", u)):
        n, d = len(x), x.mean() / x.std(ddof=1)
        est[k] = (d, math.sqrt(1 / n + d * d / (2 * n)))
    nu, nn = len(u), len(n0)
    sp = math.sqrt(((nu - 1) * u.var(ddof=1) + (nn - 1) * n0.var(ddof=1)) / (nu + nn - 2))
    g = (u.mean() - n0.mean()) / sp
    est["T3"] = (g, math.sqrt(1 / nu + 1 / nn + g * g / (2 * (nu + nn))))
    p_pos = [float(norm.sf((e - margin) / se)) for e, se in est.values()]
    out = {}
    for (k, (e, se)), pa in zip(est.items(), holm(p_pos)):
        if pa < 0.025:
            lab = "positive"
        elif e + 1.96 * se < -margin:
            lab = "negative"
        elif e - 1.645 * se > -margin and e + 1.645 * se < margin:
            lab = "about zero"
        else:
            lab = "not determined"
        out[k] = {"estimate": e, "se": se, "label": lab}
    return out


def draw(rng, n: int, eff: tuple[float, float, float], ratio: float):
    ms, mu, m0 = eff
    return rng.normal(ms, 1.0, n), rng.normal(mu, ratio, n), rng.normal(m0, 1.0, n)


def simulate(n: int, eff: tuple[float, float, float], ratio: float = 1.0, reps: int = 1000, seed: int = 0) -> dict:
    """Share of replications giving each label per test; n items (= worlds) per class."""
    rng = np.random.default_rng(seed)
    counts = {t: {} for t in ("T1", "T2", "T3")}
    for _ in range(reps):
        r = readings(*draw(rng, n, eff, ratio))
        for t, v in r.items():
            counts[t][v["label"]] = counts[t].get(v["label"], 0) + 1
    return {t: {k: c / reps for k, c in sorted(d.items())} for t, d in counts.items()}


def bootstrap_check(n: int, eff: tuple[float, float, float], ratio: float = 1.0, reps: int = 20, b: int = 300,
                    seed: int = 0) -> dict:
    """Agreement of the fast normal-theory labels with the analysis's world-clustered bootstrap labels."""
    from wf.research.x34v2 import analysis as A

    rng = np.random.default_rng(seed)
    agree = {t: 0 for t in ("T1", "T2", "T3")}
    for rep in range(reps):
        s, u, n0 = draw(rng, n, eff, ratio)
        fast = readings(s, u, n0)
        items, rows = [], []
        for cls, xs, base in (("mfail", s, -3.0), ("u", u, -1.5), ("n0", n0, -3.0),
                              ("i1", np.zeros(n), 3.0), ("i0", np.zeros(n), -3.0)):
            for i, d in enumerate(xs):
                tid = f"{cls}{i}"
                items.append({"id": tid, "item_set": cls, "game_id": f"{cls}/{i}", "reference_p": 0.08})
                for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                    rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": 0.9})
        res = A.analyse_model(items, rows, b=b, seed=seed + rep, comp_t1={"yn": {"pass": True}})
        for t in agree:
            agree[t] += res["tests"][t]["label"] == fast[t]["label"]
    return {t: a / reps for t, a in agree.items()}


def grid(reps: int = 1000) -> dict:
    out = {}
    for n in (300, 600):
        for name, eff in SCENARIOS.items():
            for ratio in SD_RATIOS:
                key = f"n={n}|{name}|S,U,N0={eff}|sdU/sdN0={ratio}"
                out[key] = simulate(n, eff, ratio, reps=reps, seed=zlib.crc32(key.encode()))
    return out


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    res = {"grid": grid(reps), "reps": reps,
           "bootstrap_agreement": {k: bootstrap_check(300, eff, reps=20, seed=i)
                                   for i, (k, eff) in enumerate(list(SCENARIOS.items())[:4])}}
    json.dump(res, sys.stdout, indent=1)
