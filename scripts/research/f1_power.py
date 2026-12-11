"""F1 power and precision (notes/research/f1_coherence_design.md, section 10). CPU, simulation only, no model scores.

Per world and model, the yes/no cell values are simulated as
    V[h, line] = world level + naming x [line = lx] x (1 - gate x [h = take]) + coh x [line = lb] x [h = take] + e,
with e a normal error per cell whose SD is set so that the naming contrast in the control history has the standardized
size seen on X2's TextWorld original failures (yes/no, aligned minus swapped: d_z 1.15 for Qwen3-8B, 0.93 for
OLMo-2-7B-Instruct; computed from X2's archived scores, already read). Cells of one world share a correlated component
(rho) so that contrasts across histories are correlated. Two models are simulated (the expected yes/no read set) with
a between-model correlation of the errors of 0.3. The full analysis rule (bootstrap, Holm, interval labels) is applied
through wf.research.f1c.analysis on each simulated data set.

    python scripts/research/f1_power.py --n 600 --reps 100 --b 400
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from wf.research.f1c import analysis as A  # noqa: E402

LINES = ("lx", "lb", "lc", "ld", "neutral")
HISTS = ("skip", "exam", "take")


def simulate(n, rng, dz_g, gate, coh_frac, rho_hist, between=0.3):
    """Two models' Units. Error SD 1 per cell; the naming effect is set so the control contrast has d_z = dz_g."""
    units = {}
    shared = rng.normal(0, 1, size=(n, len(HISTS), len(LINES)))
    for m, d in enumerate(dz_g):
        own = rng.normal(0, 1, size=(n, len(HISTS), len(LINES)))
        e = np.sqrt(between) * shared + np.sqrt(1 - between) * own
        # correlate the same line across histories (a world x line component), so G and N_T correlate by rho_hist
        wl = rng.normal(0, 1, size=(n, 1, len(LINES)))
        e = np.sqrt(1 - rho_hist) * e + np.sqrt(rho_hist) * wl
        sd_contrast = np.sqrt(2.0)  # errors of different lines are independent, so a within-history contrast has var 2
        naming = d * sd_contrast
        cells = {}
        for hi, h in enumerate(HISTS):
            for li, ln in enumerate(LINES):
                v = e[:, hi, li] + naming * (ln == "lx") * (1 - gate * (h == "take")) \
                    + coh_frac * naming * (ln == "lb") * (h == "take") - 3
                cells[(h, ln)] = v
        units[(f"m{m}", "yn")] = A.Unit(cells)
    return units


SCEN = {
    "naming only (no reduction, no coherence)": dict(gate=0.0, coh_frac=0.0),
    "naming reduced by a quarter under pursuit": dict(gate=0.25, coh_frac=0.0),
    "naming halved under pursuit": dict(gate=0.5, coh_frac=0.0),
    "naming removed under pursuit": dict(gate=1.0, coh_frac=0.0),
    "naming plus coherence of a quarter of the naming effect": dict(gate=0.0, coh_frac=0.25),
}


def one(n, rng, b, scen, rho, dz):
    units = simulate(n, rng, dz, scen["gate"], scen["coh_frac"], rho)
    bs = A.bootstrap(units, n, int(rng.integers(1 << 30)), b)
    blk = A.mean_block(list(bs.values()))
    r = A.readings(blk)
    return r["labels"], A.account_reading(r["labels"], "positive")["code"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--b", type=int, default=400)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    dz = (1.15, 0.93)
    out = {"n_worlds": a.n, "reps": a.reps, "bootstrap_draws": a.b, "rho_same_line_across_histories": a.rho,
           "dz_control_naming_per_model": dz, "scenarios": {}}
    for name, sc in SCEN.items():
        labs = collections.Counter(); codes = collections.Counter()
        for _ in range(a.reps):
            lab, code = one(a.n, rng, a.b, sc, a.rho, dz)
            for q, l in lab.items():
                labs[f"{q}:{l}"] += 1
            codes[code] += 1
        out["scenarios"][name] = {"labels": {k: v / a.reps for k, v in sorted(labs.items())},
                                  "account": {k: v / a.reps for k, v in codes.most_common()}}
        print(name, json.dumps(out["scenarios"][name]), flush=True)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
