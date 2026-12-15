"""Power of RB's primary changes by simulation, before any RB score (design note, section 8). CPU, about a minute.

    python -m wf.research.rb.power --out notes/research/RB_power.json

Per item, a content contrast between two task lines (both questions, design note section 2) at budget 0 and at the main
budget. Budget-0 means and item SDs are LS's thinking-off values for the same cell type (notes/research/
RB_ls_two_questions_posthoc.json and LS's scores). At the main budget every trace commits: probability 0.99 or 0.01, log-odds
+18 or -18 (the size LS's finished 27B traces had). The share of traces that favour success varies over items (SD 0.15) around
`rate` +- D/2. The level rule (mean P(Yes) over the two lines inside 0.1 to 0.9 on both questions) is applied to each
simulated study. "established" is the share of studies in which the paired t test passes the first Holm step AND the level rule
allows a reading; on the nats scale likewise. "Falls" needs both scales.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as sps

# model -> ((mean, item SD) of the announced-random content contrast at budget 0 in probability, the same in nats)
RANDOM = {"qwen3-8b": ((0.174, 0.233), (7.21, 1.94)), "qwen3.8-27b": ((0.155, 0.025), (0.82, 0.14))}
DESIGNS = (48, 64, 96, 137)
NATS = 18.0
SIMS = 3000


def votes(rng, n: int, d: float, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """(content contrast per study and item, mean share of success votes per study over the two lines)."""
    x, level = 0.0, 0.0
    for sign in (1, -1):
        q = np.clip(rate + sign * d / 2 + rng.normal(0, 0.15 * min(1, 4 * rate * (1 - rate)), (SIMS, n)), 0, 1)
        v = rng.binomial(2, q) / 2                                  # one trace for each question
        x, level = x + sign * v, level + v.mean(1) / 2
    return x, level


def rejects(x: np.ndarray, alpha: float) -> np.ndarray:
    n = x.shape[1]
    return np.abs(x.mean(1) / (x.std(1, ddof=1) / math.sqrt(n))) > sps.t.ppf(1 - alpha / 2, n - 1)


def dependence(rng, n: int, start, removed: float, rate: float) -> dict:
    v, level = votes(rng, n, start[0][0] * (1 - removed), rate)
    ok = (0.01 + 0.98 * level > 0.1) & (0.01 + 0.98 * level < 0.9)
    p = rejects(0.98 * v - rng.normal(*start[0], (SIMS, n)), 0.05 / 4) & ok
    q = rejects(2 * NATS * v - rng.normal(*start[1], (SIMS, n)), 0.05 / 4) & ok
    return {"readable": ok.mean(), "established_probability": p.mean(), "established_both_scales": (p & q).mean()}


def use(rng, n: int, end: float) -> dict:
    """Use of stated information, Qwen3.8-27B (two primaries): from LS's 0.031 (content, thinking off) to `end`."""
    (a, la), (b, lb) = votes(rng, n, end, 0.5), votes(rng, n, -end, 0.5)
    x = 0.98 * (a - b) / 2 - rng.normal(0.031, 0.02, (SIMS, n))
    return {"established_probability": rejects(x, 0.05 / 2).mean()}


def run(seed: int = 20261215) -> dict:
    rng, rows = np.random.default_rng(seed), []
    for model, st in RANDOM.items():
        for removed in (1.0, 0.5, 0.0):
            for rate in (0.5, 0.25, 0.1, 0.03):
                for n in DESIGNS:
                    rows.append({"quantity": "inappropriate, random", "model": model, "removed": removed, "rate": rate, "n": n,
                                 **{k: round(float(v), 3) for k, v in dependence(rng, n, st, removed, rate).items()}})
    u = [{"quantity": "use of stated information", "model": "qwen3.8-27b", "end": e, "n": n,
          **{k: round(float(v), 3) for k, v in use(rng, n, e).items()}} for e in (0.4, 0.2, 0.1) for n in (48, 64)]
    return {"dependence": rows, "use": u, "sims": SIMS, "seed": seed, "alpha": "0.05/4 (full set), 0.05/2 (reduced set), two-sided"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.power")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = run()
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    for x in r["dependence"] + r["use"]:
        print(" ".join(f"{str(v):>10}" for k, v in x.items() if k != "quantity"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
