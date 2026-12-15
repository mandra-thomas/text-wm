"""Power of RB's primary changes by simulation, before any RB score (design note, section 8). CPU, about a minute.

    python -m wf.research.rb.power --out notes/research/RB_power.json

What is simulated: per item, the task-line contrast D = p(task names A) - p(task names B) at budget 0 and at the main
budget. Budget-0 means and item SDs are LS's measured thinking-off values for the same cell type (other items, public in
notes/research/LS_analysis). At the main budget one sampled trace usually commits, so its probability is taken as 0.99
or 0.01 with a Yes-propensity that varies over items (SD 0.15) around 0.5 +- D/2: the largest trace noise a cell can have
(the pessimistic case); "quiet" centres the propensity at 0.05 instead, as LS's capped traces did. Each item
contributes the mean of K traces. The test is the paired t test at the first Holm step of five (0.05 / 5).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sps

# cell -> {model: (mean, item SD) of D in probability at budget 0}, from LS (96 items, thinking off)
LS_OFF = {"random": {"qwen3-8b": (0.621, 0.400), "qwen3.8-27b": (0.167, 0.042)},
          "success": {"qwen3-8b": (0.648, 0.440), "qwen3.8-27b": (0.009, 0.004)}}
DESIGNS = ((48, 1), (48, 2), (64, 1), (64, 2), (96, 1), (96, 2), (137, 1))


def contrast(rng, n: int, k: int, d: float, centre: float, sims: int) -> np.ndarray:
    out = 0.0
    for sign in (1, -1):
        q = np.clip(centre + sign * d / 2 + rng.normal(0, 0.15 * min(1, 4 * centre * (1 - centre)), (sims, n)), 0, 1)
        out = out + sign * (0.01 + 0.98 * rng.binomial(k, q) / k)
    return out


def power(rng, n: int, k: int, start: tuple[float, float], end: float, centre: float, sims: int = 4000) -> float:
    d0 = rng.normal(start[0], start[1], (sims, n))
    x = contrast(rng, n, k, end, centre, sims) - d0
    t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(n))
    return float((np.abs(t) > sps.t.ppf(1 - 0.05 / 5 / 2, n - 1)).mean())


def run(seed: int = 20261215) -> dict:
    rng, rows = np.random.default_rng(seed), []
    for cell, by in LS_OFF.items():
        for model, st in by.items():
            for fall in (1.0, 0.5, 0.0):                # the share of the budget-0 effect that reasoning removes
                for centre, name in ((0.5, "pessimistic"), (0.05, "quiet")):
                    if name == "quiet" and st[0] * (1 - fall) > 0.1:
                        continue                         # a contrast this large does not fit a propensity near 0.05
                    for n, k in DESIGNS:
                        rows.append({"cell": cell, "model": model, "removed": fall, "noise": name, "n": n, "k": k,
                                     "traces": n * k, "power": round(power(rng, n, k, st, st[0] * (1 - fall), centre), 3)})
    return {"rows": rows, "alpha": "two-sided 0.05 / 5", "sims": 4000, "seed": seed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.power")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run()
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    head = [f"{n}x{k}" for n, k in DESIGNS]
    print(f"{'cell':8} {'model':12} {'removed':>7} {'noise':12} " + " ".join(f"{h:>6}" for h in head))
    for i in range(0, len(r["rows"]), len(DESIGNS)):
        x = r["rows"][i]
        print(f"{x['cell']:8} {x['model']:12} {x['removed']:7} {x['noise']:12} "
              + " ".join(f"{y['power']:6.2f}" for y in r["rows"][i:i + len(DESIGNS)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
