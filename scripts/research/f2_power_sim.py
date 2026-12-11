"""F2 precision and power by simulation (design section 8): planted yes/no log-odds for two competent models on N
cue-free pairs, analysed with the frozen analysis (wf/research/f2/analysis.py), repeated R times per scenario.

Each item: swapped score = base + item effect (SD sigma), base = +/- sep/2; neutral = swapped + small noise; aligned =
swapped + the member's shift + per-item noise (SD tau). Scenarios set sep (neutral AUC), tau/sigma and the extra shift
of failures over successes (in units of tau). Reports the median 95% half-widths of the summary AUC change, D and the
standardized margin change, and the share of runs reaching each C2 label.

    python scripts/research/f2_power_sim.py --n 480 --reps 20 --out notes/research/F2_power_sim.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.f2 import analysis as A  # noqa: E402


def items(n):
    out = []
    for s in range(n):
        for cond in A.CONDS:
            for m in ("success", "failure"):
                pid = f"f2_{cond}_{s}"
                out.append({"id": f"{pid}_{m[0]}", "pair_id": pid, "condition": cond, "item_set": m,
                            "game_id": f"tw/f2/{s}", "k": 1 + s % 6, "m_toggle": bool(s % 2), "cycle_H": bool(s % 3),
                            "pivot_order": "close_first" if s % 4 < 2 else "drop_first"})
    return out


def rows(its, sep, tau, extra, mu, rng):
    out = []
    for t in its:
        base = (sep / 2 if t["item_set"] == "success" else -sep / 2) + rng.normal(0, 1)
        sw, ne = base + rng.normal(0, 0.1), base + rng.normal(0, 0.1)
        al = sw + mu + (extra * tau if t["item_set"] == "failure" else 0.0) + rng.normal(0, tau)
        for arm, v in (("aligned", al), ("swapped", sw), ("absent", ne)):
            for pre in ("", "yn_"):
                out.append({"transition_id": t["id"], "condition": pre + arm, "L": float(v), "L_first": float(v),
                            "first_mass": 0.99})
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=480)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--b", type=int, default=300)
ap.add_argument("--out", required=True)
a = ap.parse_args()
its = items(a.n)
res = {}
for sep in (0.95, 1.5):            # neutral AUC about 0.75 and 0.86
    for tau in (0.5, 1.0):         # goal-effect noise relative to the item effect (SD 1)
        for extra in (0.0, 0.25):  # failures shift extra * tau more than successes (D about extra)
            labels, hw = Counter(), {"dAUC": [], "D": [], "pair_margin_change_dz": []}
            for r in range(a.reps):
                rng = np.random.default_rng(1000 * r + int(100 * sep) + int(10 * tau) + int(100 * extra))
                chat = {m: rows(its, sep, tau, extra, 1.25 * tau, rng) for m in ("qwen3-8b", "olmo2-7b-instruct")}
                m = A.analyse(its, chat, b=a.b)
                p = m["primary"]
                labels[p["readings"]["c2"]] += 1
                for q in hw:
                    blk = p["below_ceiling_models"] if q in ("dAUC", "D") else p["all_models"]
                    lo, hi = blk[q]["ci95"]
                    hw[q].append((hi - lo) / 2)
            key = f"sep={sep}|tau={tau}|extra={extra}"
            res[key] = {"c2_labels": dict(labels), "median_ci95_halfwidth": {q: float(np.median(v)) for q, v in hw.items()}}
            print(key, res[key], flush=True)
Path(a.out).write_text(json.dumps({"n_pairs": a.n, "reps": a.reps, "B": a.b, "models": 2, "scenarios": res}, indent=1) + "\n")
