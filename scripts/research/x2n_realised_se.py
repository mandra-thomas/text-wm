"""X2N's realised standard error (notes/research/x2n_name_design.md, section 9; confirming check N2): the analysis's own
pooled ratio and multiway variance (wf.research.x2n.analysis.pooled, multiway_var) on the real item structure (worlds,
X/Z/W names per condition of a built items directory), with simulated scores: four models whose per-item goal effect
G(a) has mean g_m and SD s_m (the mechanism battery's yes/no spreads), a contrast with true fraction 0 and per-item SD
`ratio_sd` times g_m, noise shared between models with correlation `rho_m`, a world component (share `icc_w`) and name
components (share `icc_n` per name factor). Reports the true SD of R over replicates, the mean multiway SE and its
coverage of the truth. No score is used.

    python scripts/research/x2n_realised_se.py ITEMS_DIR [--reps 300]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.x2n import analysis as A  # noqa: E402

G = {"qwen3-8b": (4.2, 4.4), "llama3.1-8b": (2.6, 2.2), "mistral-7b-v0.3": (2.7, 2.8), "olmo2-7b-instruct": (2.6, 2.6)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items_dir"); ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    items = {n: [json.loads(l) for l in open(Path(a.items_dir) / f"items_x2n_{n}.jsonl")] for n in A.CONDITIONS}
    data = A.Data(items, {}, b=200)
    N = len(data.base)
    rng = np.random.default_rng(20261208)
    for name, ratio_sd in (("D_a", 0.9), ("N_c", 0.8)):
        fk = data.factor_keys(name)
        for icc_n in (0.0, 0.03):
            est, ses = [], []
            for _ in range(a.reps):
                shared = rng.standard_normal(N)
                world = rng.standard_normal(int(data.factors["world"].max()) + 1)[data.factors["world"]]
                names = sum(rng.standard_normal(int(data.factors[f].max()) + 1)[data.factors[f]] for f in fk[1:])
                vals = {}
                for m, (g, s) in G.items():
                    own = rng.standard_normal(N)
                    z = np.sqrt(0.4) * shared + np.sqrt(0.6) * own
                    z = np.sqrt(1 - 0.15 - icc_n * (len(fk) - 1)) * z + np.sqrt(0.15) * world + np.sqrt(icc_n) * names
                    ga = g + s * rng.standard_normal(N)
                    c = ratio_sd * g * z
                    vals[m] = (c, ga)
                # the pooled ratio and its multiway variance, as in analysis.summarize
                C = sum(v[0] for v in vals.values()); Gs = sum(v[1] for v in vals.values())
                R = C.sum() / Gs.sum(); psi = (C - R * Gs) / Gs.sum()
                var, _ = A.multiway_var(psi, [data.factors[f] for f in fk])
                est.append(R); ses.append(np.sqrt(var))
            est, ses = np.array(est), np.array(ses)
            cover = np.mean(np.abs(est) <= 1.96 * ses)
            q = A.tq(min(len(set(data.factors[f])) for f in fk[1:]) - 1)[0]
            cover_t = np.mean(np.abs(est) <= q * ses)
            print(f"{name} name share {icc_n:.2f} per factor ({len(fk)} factors): true SD {est.std():.3f}, "
                  f"mean multiway SE {ses.mean():.3f} (ratio {ses.mean() / est.std():.2f}), coverage normal "
                  f"{cover:.0%}, t ({q:.3f}) {cover_t:.0%}")


if __name__ == "__main__":
    main()
