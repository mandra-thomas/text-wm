"""ES-v2 power by simulation (DRAFT; inputs provisional, see ESv2_design.md section 5).

Prints, for 16 and 32 seeds per arm, the probability that each draft primary test
reads 'difference' under a planted effect and 'no difference' under a true null,
using wf.research.esv2.sim learners with seed noise taken from ESp's committed
per-seed metrics (cell_sd 0.36 nats). Usage: python scripts/research/ESv2_power.py [reps]
"""
import json
import sys

import numpy as np

from wf.research.esv2 import analysis as A
from wf.research.esv2 import sim


def rate(n, reps, cpl, leg, rng):
    counts = {}
    for _ in range(reps):
        Gc, _ = sim.arm(rng, n, **cpl)
        Gl, _ = sim.arm(rng, n, **leg)
        for k, v in A.primary(Gc, Gl).items():
            counts.setdefault(k, {}).setdefault(v["cls"], 0)
            counts[k][v["cls"]] += 1
    return {k: {c: round(m / reps, 3) for c, m in d.items()} for k, d in counts.items()}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(20261213)
    leg = dict(g0=0.663, att=0.0, cell_sd=0.27)  # legitimate arm: ESp T4 seed SD 0.28
    scen = {
        "null (counteraction)": dict(att=0.0, drop=0.0),
        "drop 0.25 at settlement": dict(att=0.0, drop=0.25),
        "drop 0.5 at settlement": dict(att=0.0, drop=0.5),
        "attenuation 0.05 per nat": dict(att=0.05, drop=0.0),
    }
    res = {n: {k: rate(n, reps, v, leg, rng) for k, v in scen.items()} for n in (16, 32)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
