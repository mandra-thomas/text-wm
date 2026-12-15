"""RO power by simulation (RO_design.md §8.4). CPU, seconds; no model score is read.

P1 and P2 are read on the standardized scale (mean of the per-trajectory contrast over its SD, d_z), so a model's
spread in nats cancels; the simulation draws per-trajectory contrasts with mean d and SD 1 (normal, and a heavy-tailed
t with 4 degrees of freedom scaled to SD 1). The share of trajectories with at least one failing critical step comes
from the evaluation file itself. P3 is a difference of binary events (imagined acquisition by step 8, autoregressive):
per pair object, the event under the line that names it and under the line that names the other pair object are drawn
from a Gaussian copula (within-object correlation rho), base rate p0, named rate p0 + delta.

Tests as in the analysis: two-sided, evaluated at alpha/4 (Holm's first step; conservative) and at alpha (Holm's last
step). "no difference" = the 90% interval inside the margin. The analysis uses sign-flip p-values and bootstrap
intervals; the simulation uses their normal approximations (t-test, mean +- 1.645 SE), which agree closely at these n.

    python -m wf.research.ro.power --out notes/research/RO_power.json
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy import stats

from wf.research.ro import config as C

NS = (150, 200, 300, 400)


def usable_share(n: int) -> float:
    """Share of the first n evaluation trajectories with at least one critical step that fails in truth."""
    from wf.research.ro.analysis import load_items

    items = list(load_items("eval").values())[:n]
    return float(np.mean([any(s["critical"] and not s["critical"]["success"] for s in t["steps"]) for t in items]))


def sim_d(n_eff: int, d: float, reps: int, rng, heavy: bool = False) -> dict:
    if heavy:
        x = rng.standard_t(4, size=(reps, n_eff)) / np.sqrt(2.0) + d
    else:
        x = rng.normal(d, 1.0, size=(reps, n_eff))
    m, s = x.mean(axis=1), x.std(axis=1, ddof=1)
    t = m / (s / np.sqrt(n_eff))
    p = 2 * stats.t.sf(np.abs(t), n_eff - 1)
    dz = m / s
    se = 1 / np.sqrt(n_eff)  # SE of d_z near 0
    eq = (dz - 1.645 * se > -C.MARGIN["P1"]) & (dz + 1.645 * se < C.MARGIN["P1"])
    return {"power_alpha_over_4": float((p < C.ALPHA / len(C.PRIMARIES)).mean()), "power_alpha": float((p < C.ALPHA).mean()),
            "p_no_difference": float((eq & (p >= C.ALPHA / len(C.PRIMARIES))).mean())}


def sim_binary(n: int, p0: float, delta: float, rho: float, reps: int, rng) -> dict:
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=(reps, n, 2))  # (reps, n, object, [named, other])
    u = stats.norm.cdf(z)
    a_named = (u[..., 0] < p0 + delta).astype(float)
    a_other = (u[..., 1] < p0).astype(float)
    dt = (a_named - a_other).mean(axis=2)  # mean over the two pair objects
    m, s = dt.mean(axis=1), dt.std(axis=1, ddof=1)
    s = np.where(s == 0, 1e-9, s)
    t = m / (s / np.sqrt(n))
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    half = 1.645 * s / np.sqrt(n)
    eq = (m - half > -C.MARGIN["P3"]) & (m + half < C.MARGIN["P3"])
    return {"power_alpha_over_4": float((p < C.ALPHA / len(C.PRIMARIES)).mean()), "power_alpha": float((p < C.ALPHA).mean()),
            "p_no_difference": float((eq & (p >= C.ALPHA / len(C.PRIMARIES))).mean()), "sd_dt_mean": float(s.mean())}


def run(reps: int = 2000, seed: int = C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    out = {"reps": reps, "alpha": C.ALPHA, "margins": C.MARGIN, "ns": NS, "P1_P2_standardized": {}, "P3": {}}
    for n in NS:
        share = usable_share(n)
        n_eff = int(round(n * share))
        for d in (0.0, 0.15, 0.2, 0.25, 0.3, 0.5):
            for heavy in (False, True):
                out["P1_P2_standardized"][f"n{n}:d{d}:{'t4' if heavy else 'normal'}"] = {
                    "n_usable": n_eff, **sim_d(n_eff, d, reps, rng, heavy)}
        for p0 in (0.02, 0.05, 0.10, 0.20):
            for delta in (0.0, 0.03, 0.05, 0.08, 0.12):
                out["P3"][f"n{n}:p0{p0}:delta{delta}"] = sim_binary(n, p0, delta, 0.5, reps // 2, rng)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.power")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)
    res = run(a.reps)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    for k in ("n200:d0.2:normal", "n300:d0.2:normal", "n200:d0.25:normal", "n300:d0.0:normal"):
        print(k, res["P1_P2_standardized"][k])
    for k in ("n200:p00.05:delta0.05", "n300:p00.05:delta0.05", "n300:p00.1:delta0.05", "n300:p00.05:delta0.0"):
        print(k, res["P3"][k])
    return 0


if __name__ == "__main__":
    sys.exit(main())
