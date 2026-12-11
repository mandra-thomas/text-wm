"""SI2: type-I rate of the primary test under an indiscriminate-null arm (SI2 design, section 8.5). CPU.

    python scripts/research/SI2_type1.py PILOT_ARCHIVE_DIR OUT.json [REPS]

Null: the tested arm is a uniform shrink of the natural arm's task effect (the comparator itself), plus independent
seed-level noise; a correct test should reject the intersection-union claim (removal > 0 AND selectivity advantage
A > 0) at most 5% of the time. The removal component is true under this null whenever the shrink is below 1, so the
rejection rate is governed by the A component. Building blocks: the pilot's three natural-arm prediction matrices (real
model predictions on the lock twins and the informative unsettled probes). Seed noise: per simulated seed, the
task-effect scale on the settled twins and on the unsettled probes are each multiplied by lognormal factors, independently
for N and for X, plus probe-level logit noise; factor spreads are tuned so that the across-seed SD of the paired
removal and of A match the pilot's pooled values (or half of them). Reports the rejection rate and the achieved SDs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from wf.research.si import analysis as SA
from wf.research.si import metrics as M
from wf.research.si2 import analysis2 as AN


def base_matrices(archive: Path, n_probe: int = 300, rng=None):
    probes = [json.loads(l) for l in open(archive / "probes/probes_pilot.jsonl")]
    main = [r for r in probes if r["set"] == "main"]
    mk = SA.masks(main)
    idx_t = np.flatnonzero(mk["twins"])
    idx_u = np.flatnonzero(mk["U_rel"])
    keep = np.sort(np.concatenate([rng.choice(idx_t, min(n_probe, idx_t.size), replace=False),
                                   rng.choice(idx_u, min(n_probe, idx_u.size), replace=False)]))
    PI = SA.oracle(main)[keep]
    tw = np.isin(keep, idx_t)
    mats = [SA.matrix(main, SA.load_scores(archive / "runs/N" / f"seed{s}")["p"])[keep] for s in (0, 1, 2)]
    return mats, PI, {"sup": tw, "U_rel": ~tw}


def scale_effect(P, mask, f):
    """Scale the aligned/other logit contrast around its mean on the masked probes by factor f (both templates)."""
    L = M.logit(P)
    for t in ("I", "U"):
        i, j = M.pair_cols(t)
        m = 0.5 * (L[:, i] + L[:, j])
        for c in (i, j):
            L[mask, c] = m[mask] + f * (L[mask, c] - m[mask])
    return M.sigmoid(L)


def simulate(mats, PI, mk, kappa, sd_rem, sd_use, rng, seeds=8):
    rem, A = [], []
    for _ in range(seeds):
        b = mats[int(rng.integers(0, len(mats)))]

        def model(P):
            P = scale_effect(P, mk["sup"], np.exp(rng.normal(0, sd_rem)))
            P = scale_effect(P, mk["U_rel"], np.exp(rng.normal(0, sd_use)))
            return M.sigmoid(M.logit(P) + rng.normal(0, 0.05, P.shape))
        n = model(b)
        x = model(M.shrink(b, kappa))
        rem.append(M.inappropriate_dependence(n, mk["sup"])["tv"] - M.inappropriate_dependence(x, mk["sup"])["tv"])
        A.append(AN.shrink_advantage(n, x, PI, mk, "sup")["A"])
    r, a = AN.one_sided(rem), AN.one_sided(A)
    return max(r["p"], a["p"]) <= 0.05, a["p"] <= 0.05, np.std(rem, ddof=1), np.std(A, ddof=1), np.mean(A)


def main(argv=None):
    a = argv or sys.argv[1:]
    reps = int(a[2]) if len(a) > 2 else 400
    rng = np.random.default_rng(20261211)
    mats, PI, mk = base_matrices(Path(a[0]), rng=rng)
    out = {}
    for label, sr, su in (("near pilot spread", 0.45, 0.35), ("half", 0.22, 0.17)):
        for kappa in (0.9, 0.6, 0.3):
            R = [simulate(mats, PI, mk, kappa, sr, su, rng) for _ in range(reps)]
            R = np.array(R, dtype=float)
            out[f"{label} kappa={kappa}"] = {"iut_reject": float(R[:, 0].mean()), "A_reject": float(R[:, 1].mean()),
                                             "sd_removal": float(R[:, 2].mean()), "sd_A": float(R[:, 3].mean()),
                                             "mean_A": float(R[:, 4].mean()), "reps": reps}
            print(label, kappa, out[f"{label} kappa={kappa}"], flush=True)
    json.dump(out, open(a[1], "w"), indent=1)


if __name__ == "__main__":
    main()
