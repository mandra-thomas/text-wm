"""F1 power and wrong-reading rates (notes/research/f1_coherence_design.md, section 10). Simulation only, no scores.

Two models. In world i the own-object effect is s_i ~ N(1, tau^2), made of three parts: object match (whatever the
history), line fit (whatever the action), and own (only when history, line and action concern one object). Each share
varies over worlds with SD 0.15. tau^2 and the cell noise are equal parts of the variance that gives one two-cell
contrast the standardized size `--dz` (default 1.30 and 1.20: X2's yes/no effect on mention-matched failures for
Qwen3-8B and OLMo-2). World effects correlate 0.5 between models. The frozen label rules and account table are applied,
taking the manipulation as perceived.

    python scripts/research/f1_power.py [--n 300] [--reps 100] [--dz 1.30 1.20]
"""
from __future__ import annotations

import argparse
import collections
import sys

import numpy as np

sys.path.insert(0, ".")
from wf.research.f1c import analysis as A  # noqa: E402

# (match, fit, own) shares of the own-object effect; own-object share = fit + own, line-fit share = fit
SCEN = {"object match only": (1, 0, 0), "fit 0.10": (.9, .1, 0), "fit 0.15": (.85, .15, 0), "fit 0.20": (.8, .2, 0),
        "fit 0.30": (.7, .3, 0), "fit 0.40": (.6, .4, 0), "fit 0.50": (.5, .5, 0), "coherence only": (0, 1, 0),
        "own 0.40, no line fit": (.6, 0, .4), "plan fit only": (0, 0, 1), "line fit not added (1, 0.5, -0.5)": (1, .5, -.5)}


def sim(n, shares, rng, dzs):
    shared, out = rng.normal(size=n), []
    for dz in dzs:
        var = 1 / dz ** 2
        tau, sig = np.sqrt(var / 2), np.sqrt(var / 4)
        s = 1 + tau * (np.sqrt(.5) * shared + np.sqrt(.5) * rng.normal(size=n))
        f, w = (x + (0.15 * rng.normal(size=n) if x else 0) for x in shares[1:])
        out.append({(a, l, h): s * ((l == a) * (1 - f - w) + (l == h) * f + (l == h == a) * w) + sig * rng.normal(size=n)
                    for a in A.OBJ for l in A.OBJ for h in A.HIST})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--b", type=int, default=600)
    ap.add_argument("--dz", type=float, nargs=2, default=(1.30, 1.20))
    a = ap.parse_args()
    rng = np.random.default_rng(A.SEED)
    W = A.weights(a.n, a.b)
    print(f"n={a.n} reps={a.reps} dz={tuple(a.dz)}")
    for name, sh in SCEN.items():
        codes, hw = collections.Counter(), []
        for _ in range(a.reps):
            bl = [A.model_block(V, W) for V in sim(a.n, sh, rng, a.dz)]
            blk = A.mean_block(bl)
            codes[A.account(A.labels(blk, A.holm_adjust(A.tests_for(blk)), bl), True)["code"]] += 1
            hw.append([(blk[q]["ci95"][1] - blk[q]["ci95"][0]) / 2 for q in A.SHARES])
        h = np.mean(hw, axis=0)
        print(f"{name}: half-widths {h[0]:.3f} {h[1]:.3f};",
              ", ".join(f"{k} {v / a.reps:.2f}" for k, v in codes.most_common()), flush=True)


if __name__ == "__main__":
    main()
