"""PB-E3.0 check: Monte Carlo episodes from the episode-level and step-level 10% mixtures against the exact
conditionals of wf/research/theory_ae/mixture_arms.py. CPU, about a minute.

    python scripts/research/pb_e3_mc_check.py --n 300000 --out notes/research/PB_E3_analysis/mc_check.json

Two-step episodes; every sample whose second action is a take is grouped by (world, task, first action, first reply,
take). For each generator, Pearson's chi-square of the empirical success counts against (i) its own exact
conditional and (ii) the other mixture's, over groups with at least 30 samples. (i) should be near its degrees of
freedom; (ii) much larger wherever the two conditionals differ.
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    comps = MA.episode_mix(a.eta)
    res = {"n_per_generator_per_world": a.n, "eta": a.eta}
    for gi, kind in enumerate(("episode", "step")):
        rng = np.random.default_rng([2026, 12, 22, gi])
        groups = defaultdict(lambda: [0, 0])
        for gen in ("LR1", "LR9"):
            for _ in range(a.n):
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
            for (gen, task, a1, o1, a2), (n, k) in groups.items():
                if n < 30:
                    continue
                p = MA.success_prob(gen, task, [(a1, o1)], a2, comps, ref)
                if p <= 0 or p >= 1:
                    if (p <= 0 and k > 0) or (p >= 1 and k < n):
                        chi += float("inf")
                    continue
                chi += (k - n * p) ** 2 / (n * p * (1 - p))
                df += 1
                zs.append((k - n * p) / np.sqrt(n * p * (1 - p)))
            out[ref] = {"chi2": chi, "df": df, "p_value": float(stats.chi2.sf(chi, df)) if df else None,
                        "max_abs_z": float(np.max(np.abs(zs))) if zs else None}
        res[kind + "_generator"] = {"n_groups_ge30": out["episode"]["df"], "vs_exact": out}
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
