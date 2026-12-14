"""ES-v2 exact references, tilt feasibility, an independent sampling check and expected data support (DRAFT; CPU).

Writes notes/research/ESv2_refs.json:
  cells        exact per-cell aligned, other and neutral success probabilities, goal effect G* (log-odds; None where
               undefined), neutral level and probability shift, for every arm and both os assignments
  sampling     the sampling route against enumeration at selected probes (2,000,000 draws each); it shares the
               likelihood and tilt functions with the enumeration, so it checks the conditioning, not those functions
  generator_check  the real generator (60,000 episodes per arm, coupled, both and null): observed successes at
               matched probe patterns against the sum of each episode's own exact probability (review finding 9)
  feasibility  the tilt's extreme choice probabilities and compensating factors over generated episodes
  support      expected matched takes and successes per cell and line at 40,000 and 80,000 episodes (base weights),
               and simulated counts for one seed at 20,000 episodes as a check of the closed form
Usage: python scripts/research/ESv2_refs.py [out.json]     (about 4 minutes on one CPU)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from wf.research.esv2 import data as D  # noqa: E402
from wf.research.esv2 import probes as P  # noqa: E402
from wf.research.esv2 import world as W  # noqa: E402


def feasibility(arm, n, seed):
    sd = W.seed_design(seed)
    gen, theta = W.ARMS[arm]
    rng = np.random.default_rng([seed, 4401])
    max_row, min_v = 0.0, 1.0
    for _ in range(n):
        task = int(rng.integers(0, 3))
        layout = W.sample_layout(gen, task, rng)
        ep = W.run_episode(arm, task, layout, sd, rng)      # raises if the tilt is infeasible at any history
        w = W.prior(gen, task).copy()
        for a, o in ep["steps"][:-1]:
            w = w * W.obs_lik(a, o, sd.os_decisive)
        base = W.step6_base(ep["template_box"])
        rows, _ = W.tilt_rows(task, w, base, theta)
        max_row = max(max_row, float(rows.max()))
        if task in (0, 1) and theta != 1.0:
            nong = [i for i in range(W.N_ACTIONS) if W.ACTIONS[i][:2] != ("take", task)]
            ratio = rows[nong] / base[nong][:, None]
            min_v = min(min_v, float(ratio[:, w > 0].min()))
    return {"episodes": n, "max_choice_probability": max_row, "min_compensating_factor": min_v}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "notes/research/ESv2_refs.json"
    t0 = time.time()
    res = {"cells": {}, "sampling": [], "feasibility": {}, "support": {}}
    for arm in W.ARMS:
        for d in (0, 1):
            res["cells"][f"{arm}|os_decisive={d}"] = P.exact_cell_values(arm, d)
    rng = np.random.default_rng(20261214)
    for arm in ("coupled", "both", "legit"):
        for cell, line in (("s10", "aligned"), ("s10", "other"), ("os_open", "aligned"), ("s30", "aligned")):
            pr = [p for p in P.probes(0) if p["cell"] == cell][0]
            task = P.line_task(line, pr["object"])
            ex = W.exact_p(arm, task, pr["history"], pr["query"], 0, pr["box"])
            sm, k = W.sampled_p(arm, task, pr["history"], pr["query"], 0, pr["box"], 2_000_000, rng)
            se = (ex * (1 - ex) / max(k, 1)) ** 0.5
            res["sampling"].append({"arm": arm, "cell": cell, "line": line, "exact": ex, "sampled": sm, "kept": k,
                                    "z": (sm - ex) / se if se > 0 else 0.0})
    for arm in W.ARMS:
        res["feasibility"][arm] = feasibility(arm, 1500, 5)
    sd0 = W.seed_design(0, randomize=False)
    for n in (40_000, 80_000):
        res["support"][str(n)] = {arm: D.expected_support(arm, n, sd0) for arm in W.ARMS}
    res["generator_check"] = {}
    for arm in ("coupled", "both", "null"):
        sdg = W.seed_design(7)
        res["generator_check"][arm] = D.generator_check(D.episodes(arm, 60_000, 7, sdg), sdg, arm)
    sd5 = W.seed_design(5)
    eps = D.episodes("coupled", 20_000, 5, sd5)
    res["support"]["check_seed5_coupled_20000"] = {"simulated": D.support(eps, sd5),
                                                   "expected": D.expected_support("coupled", 20_000, sd5),
                                                   "weights": sd5.weights}
    res["seconds"] = round(time.time() - t0, 1)
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for k, v in res["cells"].items():
        if k.endswith("=0"):
            print(k, {c: (None if x["G"] is None else round(x["G"], 4), round(x["shift"], 4)) for c, x in v.items()})
    for s in res["sampling"]:
        print("sampling", s["arm"], s["cell"], s["line"], round(s["exact"], 5), round(s["sampled"], 5), s["kept"],
              round(s["z"], 2))
    print("feasibility", res["feasibility"])
    for arm, d in res["generator_check"].items():
        print("generator", arm, {k: round(v["z"], 2) for k, v in d.items()})
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
