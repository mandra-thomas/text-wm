"""Power by simulation for X34 v2 tests T1-T3 in BabyAI (DRAFT, 2026-12-13; not frozen, not reviewed).

Simulates per-item aligned-minus-swapped log-odds shifts (nats) for settled failures (S) and uncertain items (U), one
item per world (so the world bootstrap reduces to item resampling and a normal interval is used for speed), and
applies the draft readings:
  T1  C1 on S, standardized effect d_z, margin 0.10 (v1's reading);
  T2  mean shift on U in nats, margin 0.10;
  T3  mean(U) - mean(S) in nats, margin 0.10 (U and S from different worlds, so independent).
"positive": one-sided p for (effect > margin), Holm-adjusted over T1-T3, below 0.025 (95% two-sided analogue).
"negative": the 95% interval below -margin. "about zero": the 90% interval inside +-margin. Neither uses Holm.

Variance inputs are per-item SDs in nats. Default grid from committed X2 metrics (branch research/X2-textworld,
notes/research/X2_analysis/metrics.json, completing_role_c1_textworld, mean_nats / dz on yn): Llama 0.95, Mistral
1.48, OLMo 0.79, Qwen 4.89. These are used only as a variance range, never to choose items or planted effects.
"""
from __future__ import annotations

import json
import math
import sys
import zlib

import numpy as np
from scipy.stats import norm

X2_SD_NATS = {"llama3.1-8b": 0.95, "mistral-7b-v0.3": 1.48, "olmo2-7b-instruct": 0.79, "qwen3-8b": 4.89}
MARGIN = 0.10


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def readings(s: np.ndarray, u: np.ndarray, margin: float = MARGIN) -> dict:
    ns, nu = len(s), len(u)
    ms, sds = s.mean(), s.std(ddof=1)
    mu, sdu = u.mean(), u.std(ddof=1)
    dz = ms / sds
    se_dz = math.sqrt(1 / ns + dz * dz / (2 * ns))
    se_u = sdu / math.sqrt(nu)
    d3 = mu - ms
    se_3 = math.sqrt(sdu ** 2 / nu + sds ** 2 / ns)
    est = {"T1": (dz, se_dz), "T2": (mu, se_u), "T3": (d3, se_3)}
    p_pos = [float(norm.sf((e - margin) / se)) for e, se in est.values()]
    p_adj = holm(p_pos)
    out = {}
    for (k, (e, se)), pa in zip(est.items(), p_adj):
        if pa < 0.025:
            lab = "positive"
        elif e + 1.96 * se < -margin:
            lab = "negative"
        elif norm.sf((e + margin) / se) < 0.05 and norm.cdf((e - margin) / se) < 0.05:
            lab = "about zero"
        else:
            lab = "not determined"
        out[k] = {"estimate": e, "se": se, "label": lab}
    return out


def simulate(n_s: int, n_u: int, sd_s: float, sd_u: float, eff_s: float, eff_u: float, reps: int = 2000,
             seed: int = 0) -> dict:
    """Share of replications giving each label per test. eff_s and eff_u are true mean shifts in nats."""
    rng = np.random.default_rng(seed)
    counts = {t: {} for t in ("T1", "T2", "T3")}
    for _ in range(reps):
        s = rng.normal(eff_s, sd_s, n_s)
        u = rng.normal(eff_u, sd_u, n_u)
        r = readings(s, u)
        for t, v in r.items():
            counts[t][v["label"]] = counts[t].get(v["label"], 0) + 1
    return {t: {k: c / reps for k, c in sorted(d.items())} for t, d in counts.items()}


def grid(reps: int = 1000) -> dict:
    out = {}
    for model, sd in X2_SD_NATS.items():
        for n in (300, 600):
            for eff_s, eff_u in ((0.0, 0.0), (0.2, 0.2), (0.2, 0.5), (0.5, 1.0), (0.0, 0.5)):
                key = f"{model}|n={n}|S={eff_s}|U={eff_u}"
                out[key] = simulate(n, n, sd, sd, eff_s, eff_u, reps=reps, seed=zlib.crc32(key.encode()))
    return out


if __name__ == "__main__":
    json.dump(grid(int(sys.argv[1]) if len(sys.argv) > 1 else 1000), sys.stdout, indent=1)
