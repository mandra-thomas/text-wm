"""F1 power and precision (notes/research/f1_coherence_design.md, section 10). Simulation only, no model scores.

Two models (X2's TextWorld yes/no read set). In model m, world i has a standard effect s_i ~ N(1, tau^2) split into a
part that needs history-task fit, kappa_i s_i with kappa_i ~ N(kappa, 0.15^2), and a part that does not; cells carry
independent noise. tau^2 and the cell-noise variance are equal shares of the variance that gives one two-cell contrast
a standardized size of 1.30 and 1.20, X2's aligned-minus-swapped effect on mention-matched failures for Qwen3-8B and
OLMo-2 (TextWorld, yes/no). World effects correlate 0.5 between models. The frozen label rules are applied.

    python scripts/research/f1_power.py --n 300 --reps 300
"""
from __future__ import annotations

import argparse
import collections
import sys

import numpy as np

sys.path.insert(0, ".")
from wf.research.f1c import analysis as A  # noqa: E402

DZ = (1.30, 1.20)


def sim(n, kappa, rng, dzs=DZ):
    shared, models = rng.normal(size=n), []
    for dz in dzs:
        var = 1 / dz ** 2
        tau, sig = np.sqrt(var / 2), np.sqrt(var / 4)
        s = 1 + tau * (np.sqrt(.5) * shared + np.sqrt(.5) * rng.normal(size=n))
        k = kappa + 0.15 * rng.normal(size=n) if 0 < kappa < 1 else np.full(n, kappa)
        V = {}
        for a in A.OBJ:
            for l in A.OBJ:
                for h in A.HIST:
                    V[(a, l, h)] = (l == a) * (1 - k) * s + (l == h) * k * s + sig * rng.normal(size=n)
        models.append(V)
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--b", type=int, default=1000)
    ap.add_argument("--dz", type=float, nargs=2, default=DZ)
    a = ap.parse_args()
    rng = np.random.default_rng(A.SEED)
    W = A.weights(a.n, a.b)
    print(f"n={a.n} reps={a.reps} dz={a.dz}")
    for kappa in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0):
        codes, hw = collections.Counter(), []
        for _ in range(a.reps):
            bl = [A.model_block(V, W) for V in sim(a.n, kappa, rng, a.dz)]
            blk = A.mean_block(bl)
            lab = A.labels(blk, A.holm_adjust(A.tests_for(blk)), bl)
            codes[A.account(lab, True)["code"]] += 1
            hw.append((blk["kappa"]["ci95"][1] - blk["kappa"]["ci95"][0]) / 2)
        print(f"true share {kappa:.2f}: 95% half-width {np.mean(hw):.3f};",
              ", ".join(f"{k} {v / a.reps:.2f}" for k, v in codes.most_common()), flush=True)


if __name__ == "__main__":
    main()
