"""PB-E3.0 check: Monte Carlo episodes from the episode-level and step-level 10% mixtures against the exact
conditionals of wf/research/theory_ae/mixture_arms.py. CPU, a few minutes.

    python scripts/research/pb_e3_mc_check.py --n 150000 --n3 40000 --out notes/research/PB_E3_analysis/mc_check.json

(1) Two-step episodes; every sample whose second action is a take is grouped by (world, task, first action, first
reply, take). Pearson's chi-square of the success counts against (i) the generator's own exact conditional and (ii) the
other mixture's, over groups whose expected success and failure counts are both at least 5 (tightened after the
independent review, finding 6).
(2) Added after the review: four-step episodes (histories of length 3), where the two conditionals diverge more. Per
sample whose last action is a take: a calibration z = sum(y - p) / sqrt(sum p(1 - p)) against each formula, and a
directional z on samples where the two formulas differ by more than 0.02, signed by sign(p_step - p_episode). Under the
generator's own formula both are standard normal; under the other formula the directional z is large.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import mixture_arms as MA  # noqa: E402


def grouped(comps, kind, n, rng):
    groups = defaultdict(lambda: [0, 0])
    for gen in ("LR1", "LR9"):
        for _ in range(n):
            task, st = MA.sample_episode(gen, comps, kind, 2, rng)
            (a1, o1), (a2, o2) = st
            if a2[0] != "take":
                continue
            key = (gen, task, a1, frozenset(o1) if a1[0] == "look" else o1, a2)
            groups[key][0] += 1
            groups[key][1] += int(o2)
    out = {}
    for ref in ("episode", "step"):
        chi, df, zs = 0.0, 0, []
        for (gen, task, a1, o1, a2), (m, k) in groups.items():
            p = MA.success_prob(gen, task, [(a1, o1)], a2, comps, ref)
            if (p <= 0 and k > 0) or (p >= 1 and k < m):
                chi = float("inf"); continue
            if m * p < 5 or m * (1 - p) < 5:
                continue
            chi += (k - m * p) ** 2 / (m * p * (1 - p)); df += 1
            zs.append((k - m * p) / np.sqrt(m * p * (1 - p)))
        out[ref] = {"chi2": chi, "df": df, "p_value": float(stats.chi2.sf(chi, df)) if df else None,
                    "max_abs_z": float(np.max(np.abs(zs))) if zs else None}
    return out


def per_sample(comps, kind, n, rng, steps=4):
    y, pe, ps = [], [], []
    for gen in ("LR1", "LR9"):
        for _ in range(n):
            task, st = MA.sample_episode(gen, comps, kind, steps, rng)
            q, o = st[-1]
            if q[0] != "take":
                continue
            h = st[:-1]
            y.append(int(o)); pe.append(MA.success_prob(gen, task, h, q, comps, "episode"))
            ps.append(MA.success_prob(gen, task, h, q, comps, "step"))
    y, pe, ps = map(np.array, (y, pe, ps))
    sg = np.sign(ps - pe); m = np.abs(ps - pe) > 0.02
    out = {"n_takes": int(len(y)), "n_differing": int(m.sum())}
    for ref, p in (("episode", pe), ("step", ps)):
        out[ref] = {"calibration_z": float((y - p).sum() / np.sqrt((p * (1 - p)).sum())),
                    "directional_z": float((sg[m] * (y[m] - p[m])).sum() / np.sqrt((p[m] * (1 - p[m])).sum()))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--n3", type=int, default=40000)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    comps = MA.episode_mix(a.eta)
    res = {"n_per_generator_per_world": a.n, "n_length3_per_generator_per_world": a.n3, "eta": a.eta}
    for gi, kind in enumerate(("episode", "step")):
        res[kind + "_generator"] = {"one_step_grouped": grouped(comps, kind, a.n, np.random.default_rng([2026, 12, 22, gi])),
                                    "three_step_per_sample": per_sample(comps, kind, a.n3, np.random.default_rng([2026, 12, 23, gi]))}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
