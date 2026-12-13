"""W2s2 power and precision (design notes/research/W2s2_design.md, section 7). CPU, seconds.

    python scripts/research/W2s2_power.py

Seed-level model from W2s (stored primary values, notes/research/W2s_analysis/W2s_metrics.json): absent arm, take
failures decided by position, effect above the backbone. Sham: mean 0.926, SD 0.198; broken: SD 0.231; correlation
of the two within a seed 0.466. Scenarios vary the coded sham effect (mu) and the true kept fraction r. Variance
settings: "W2s" (W2s's SDs whatever the mean), "scaled" (SDs proportional to mu / 0.926, with W2s's SDs as the
floor-free reference) and "W2s x1.5" (a noisier coded world). Readings use the frozen W2s thresholds through
scripts/research/W2s2_analysis.py, so the simulation and the analysis share one reading function.
"""
from __future__ import annotations

import json
import math
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import W2s2_analysis as Z  # noqa: E402

SD_DEN, SD_NUM, RHO, MU_W2S = 0.198, 0.231, 0.466, 0.926
NAT_NUM = [0.69, 0.398, 0.3, 0.686, 0.204, 0.861, 0.334, 0.256, 0.37]  # W2s per-seed values (rounded to 3 places)
NAT_DEN = [0.873, 0.634, 1.059, 1.328, 0.809, 1.014, 0.812, 0.83, 0.978]


def draw(rng, n, mu, r, sd_den, sd_num):
    out_n, out_d = [], []
    for _ in range(n):
        z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
        d = mu + sd_den * z1
        x = r * mu + sd_num * (RHO * z1 + math.sqrt(1 - RHO * RHO) * z2)
        out_n.append(x)
        out_d.append(d)
    return out_n, out_d


def sim(n, mu, r, setting, reps, rng):
    if setting == "W2s":
        sdd, sdn = SD_DEN, SD_NUM
    elif setting == "scaled":
        sdd, sdn = SD_DEN * mu / MU_W2S, SD_NUM * mu / MU_W2S
    else:
        sdd, sdn = 1.5 * SD_DEN, 1.5 * SD_NUM
    counts, ex = {}, {}
    for _ in range(reps):
        num, den = draw(rng, n, mu, r, sdd, sdn)
        res = Z.primary_reading(num, den, relative=False)
        counts[res["reading"]] = counts.get(res["reading"], 0) + 1
        e = res["existence"]["reading"]
        ex[e] = ex.get(e, 0) + 1
    out = {k: round(v / reps, 3) for k, v in sorted(counts.items(), key=lambda x: -x[1])}
    out["_existence"] = {k: round(v / reps, 3) for k, v in sorted(ex.items(), key=lambda x: -x[1])}
    out["_reps"] = reps
    return out


def sim_cross(n, mu, r_c, reps, rng, r_n=0.5):
    """The secondary test with BOTH worlds sampled (methods review S3): coded n pairs at (mu, r_c), natural nine pairs
    at (0.926, r_n), W2s SDs in both."""
    counts = {}
    for _ in range(reps):
        cn, cd = draw(rng, n, mu, r_c, SD_DEN, SD_NUM)
        nn, nd = draw(rng, 9, MU_W2S, r_n, SD_DEN, SD_NUM)
        k = Z.cross_world(cn, cd, nn, nd)["reading"]
        counts[k] = counts.get(k, 0) + 1
    out = {k: round(v / reps, 3) for k, v in sorted(counts.items(), key=lambda x: -x[1])}
    out["_reps"] = reps
    return out


def main() -> int:
    rng = random.Random(20261213)
    res = {}
    for n in (6, 9, 12):
        for setting in ("W2s", "scaled", "W2s x1.5"):
            for mu in (0.93, 0.6, 0.4, 0.25, 0.1, 0.0):
                for r in ((0.0, 0.25, 0.5, 1.0) if mu > 0.1 else (0.0,)):
                    key = f"n={n} | {setting} | mu={mu} | r={r}"
                    res[key] = sim(n, mu, r, setting, 2000 if setting == "W2s" else 600, rng)
                    print(key, json.dumps(res[key]), flush=True)
    for n in (6, 9):  # the secondary test, both worlds sampled; true r_n = 0.5
        for mu, r in ((0.93, 0.5), (0.6, 0.5), (0.4, 0.5), (0.93, 0.5 + 1 / 3), (0.6, 0.5 + 1 / 3), (0.93, 1.0), (0.6, 1.0),
                      (0.4, 1.0), (0.93, 0.0), (0.6, 0.0)):
            key = f"cross-world n={n} | mu={mu} | r_c={round(r, 3)} | r_n=0.5"
            res[key] = sim_cross(n, mu, r, 2000, rng)
            print(key, json.dumps(res[key]), flush=True)
    Path(ROOT / "notes" / "research" / "W2s2_power.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
