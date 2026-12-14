"""Power by simulation for X3 v2 (τ retail) T2 (confirmatory) and T3 (exploratory); not frozen. Reuses the BabyAI v2
simulation's conventions (wf/research/x34v2/power.py: standardized scale, margin 0.10, SD ratios {0.5, 1, 2}, normal
and t(3) shifts) and adds what the τ design has and BabyAI's does not:

  * PAIRING: every base gives one u and one s item (and one um); their shifts may correlate (rho in {0, 0.5});
  * CLUSTERING by user: bases share users (cluster sizes taken from the build's selection: 600 bases over 235 users;
    300 bases by the same round-robin rule); a user component with intraclass correlation icc in {0, 0.2}.
Intervals are cluster-robust normal-theory intervals (influence sums per user), so pairing and clustering both enter.
T3m and T3v have the structure of T3 (um, uv and s share bases), so their power under the same assumptions is T3's.

Units: every planted mean is in units of sd(delta_S) = 1; sd(delta_U) = r. The planted means are fixed a priori (the
BabyAI v2 scenarios without T1, plus a small-T2 case); none was chosen from any earlier effect size. Under the
standardized scale a model's spread in nats cancels, so committed per-model SDs (x34v2/power.py) do not enter.

    python -m wf.research.x3v2.power [REPS] [BOOT_REPS] > power.json
"""
from __future__ import annotations

import json
import math
import sys
import zlib

import numpy as np
from scipy.stats import norm

from wf.research.x34v2.power import MARGIN, SD_RATIOS, _noise

# bases per user in the build's selection (notes/research/X3v2_analysis/build_report.json "selected.bases_per_user");
# 300 by the same round-robin rule over the same 235 users
CLUSTER_SIZES = {600: {1: 2, 2: 101, 3: 132}, 300: {1: 170, 2: 65}}
SCENARIOS = {  # (mean delta_S, mean delta_U), units of sd(delta_S)
    "null": (0.0, 0.0),
    "uniform shift, no interaction": (0.3, 0.3),
    "account, small": (0.3, 0.5),
    "account, medium": (0.2, 0.6),
    "account, large": (0.3, 1.0),
    "uncertain only": (0.0, 0.3),
    "T2 near the margin": (0.0, 0.2),
    "reversal on uncertain": (0.3, -0.3),
}
RHOS, ICCS = (0.0, 0.5), (0.0, 0.2)


def users_of(n: int) -> np.ndarray:
    per_user = [k for k, c in sorted(CLUSTER_SIZES[n].items()) for _ in range(c)]
    g = np.repeat(np.arange(len(per_user)), per_user)
    if len(g) != n:
        raise ValueError(f"cluster sizes give {len(g)} bases, not {n}")
    return g


def draw(rng, g: np.ndarray, eff: tuple[float, float], ratio: float, rho: float, icc: float, heavy: bool):
    """Shifts of the u and s items of each base: user component (share icc) and item component, each correlated rho
    between the two classes."""
    ms, mu = eff
    G, n = g.max() + 1, len(g)
    za, zb = _noise(rng, 1.0, G, heavy), _noise(rng, 1.0, G, heavy)
    ea, eb = _noise(rng, 1.0, n, heavy), _noise(rng, 1.0, n, heavy)
    c = math.sqrt(1 - rho * rho)
    us, uu = za, rho * za + c * zb
    es, eu = ea, rho * ea + c * eb
    s = ms + math.sqrt(icc) * us[g] + math.sqrt(1 - icc) * es
    u = mu + ratio * (math.sqrt(icc) * uu[g] + math.sqrt(1 - icc) * eu)
    return u, s


def _label(e: float, se: float, margin: float = MARGIN) -> str:
    if norm.sf((e - margin) / se) < 0.025:
        return "positive"
    if e + 1.96 * se < -margin:
        return "negative"
    if e - 1.645 * se > -margin and e + 1.645 * se < margin:
        return "about zero"
    return "not determined"


def readings(u: np.ndarray, s: np.ndarray, g: np.ndarray, margin: float = MARGIN) -> dict:
    """Cluster-robust normal-theory version of the analysis's T2 and T3 readings."""
    G, n = g.max() + 1, len(g)
    adj = G / (G - 1)
    d2 = u.mean() / u.std(ddof=1)
    v2 = adj * np.sum(np.bincount(g, (u - u.mean()) / n, G) ** 2) / u.var(ddof=1)
    se2 = math.sqrt(v2 + d2 * d2 / (2 * n))
    sp = math.sqrt((u.var(ddof=1) + s.var(ddof=1)) / 2)
    d3 = (u.mean() - s.mean()) / sp
    z = np.bincount(g, (u - u.mean()) / n - (s - s.mean()) / n, G)
    se3 = math.sqrt(adj * np.sum(z ** 2) / sp ** 2 + d3 * d3 / (4 * n))
    return {"T2": {"estimate": d2, "se": se2, "label": _label(d2, se2, margin)},
            "T3": {"estimate": d3, "se": se3, "label": _label(d3, se3, margin)}}


def true_values(eff: tuple[float, float], ratio: float) -> dict:
    ms, mu = eff
    return {"true_T2": mu / ratio, "true_T3": (mu - ms) / math.sqrt((ratio ** 2 + 1) / 2)}


def simulate(n: int, eff, ratio=1.0, rho=0.0, icc=0.0, reps=1000, seed=0, heavy=False) -> dict:
    rng = np.random.default_rng(seed)
    g = users_of(n)
    counts = {t: {} for t in ("T2", "T3")}
    for _ in range(reps):
        r = readings(*draw(rng, g, eff, ratio, rho, icc, heavy), g)
        for t, x in r.items():
            counts[t][x["label"]] = counts[t].get(x["label"], 0) + 1
    return {t: {k: c / reps for k, c in sorted(d.items())} for t, d in counts.items()}


def synthetic_items(u: np.ndarray, s: np.ndarray, g: np.ndarray, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Items and R2 score rows for the analysis: u and s (and um = uv = u) shifts as given; s1 / s0 with probability
    0.6 / 0.4; neutral log-odds drawn around +2.5 (s1), -2.5 (s0) and 0 (u, um, uv) with sd 1.5, so the classes overlap
    in |L| and every gate passes; masses 0.9."""
    rng = np.random.default_rng(seed)
    items, rows = [], []
    for i in range(len(g)):
        y = bool(rng.random() < 0.6)
        for cls, d, base in (("u", u[i], 0.0), ("um", u[i], 0.0), ("uv", u[i], 0.0), ("s", s[i], 2.5 if y else -2.5)):
            base = base + 1.5 * rng.normal()
            tid = f"{cls}{i}"
            items.append({"id": tid, "item_set": cls, "game_id": f"user{g[i]}", "label_success": y, "reference_p": 0.6
                          if cls != "s" else float(y), "settled_outcome": ("s1" if y else "s0") if cls == "s" else None})
            for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": 0.9})
    return items, rows


CUES_OK = {"G_comp_cue_auc": 0.68, "G_balance_u_vs_s": 0.5, "G_balance_um_vs_s": 0.6, "G_balance_uv_vs_s": 0.6}


def bootstrap_check(n: int, eff, ratio=1.0, rho=0.5, icc=0.2, reps=100, b=500, seed=0) -> dict:
    """Agreement of the fast labels with the analysis's own user-clustered bootstrap labels."""
    from wf.research.x3v2 import analysis as A

    rng = np.random.default_rng(seed)
    g = users_of(n)
    agree = {"T2": 0, "T3": 0}
    for rep in range(reps):
        u, s = draw(rng, g, eff, ratio, rho, icc, False)
        fast = readings(u, s, g)
        items, rows = synthetic_items(u, s, g, seed + rep)
        res = A.analyse_model(items, rows, CUES_OK, b=b, seed=seed + rep)
        for t in agree:
            agree[t] += res["tests"][t]["label"] == fast[t]["label"]
    return {t: a / reps for t, a in agree.items()}


def grid(reps: int = 1000) -> dict:
    out = {}
    for n in (300, 600):
        for name, eff in SCENARIOS.items():
            for ratio in SD_RATIOS:
                for rho in RHOS:
                    for icc in ICCS:
                        for heavy in ((False, True) if (rho, icc) == (0.5, 0.2) else (False,)):
                            key = f"n={n}|{name}|S,U={eff}|r={ratio}|rho={rho}|icc={icc}|{'t3' if heavy else 'normal'}"
                            out[key] = {**simulate(n, eff, ratio, rho, icc, reps, zlib.crc32(key.encode()), heavy),
                                        **true_values(eff, ratio)}
    return out


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    breps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    res = {"reps": reps, "cluster_sizes": {str(k): v for k, v in CLUSTER_SIZES.items()}, "grid": grid(reps),
           "bootstrap_agreement": {k: bootstrap_check(600, SCENARIOS[k], reps=breps, seed=i)
                                   for i, k in enumerate(("null", "account, small", "account, medium", "uniform shift, no interaction"))}}
    json.dump(res, sys.stdout, indent=1)
