"""ES-v3 identifiability: planted learners through the outcome rows (wf.research.esv3.ident), at 16, 32 and 64 seeds.

    python scripts/research/ESv3_identify.py [reps] [out.json]       (default 2000 replicates; about 70 minutes on 1 CPU)

Acceptance (ES's rule): the stated row(s) in at least 0.90 of runs, each forbidden row in at most 0.05.
"""
import collections
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from wf.research.esv3 import ident as I  # noqa: E402

SUPP = ["V.1", "V.1h", "V.4"]          # rows that say "selective suppression"
PLANTED = {
    # name: (learner, stated rows, forbidden rows)
    "counteraction (flat ln 8)": (dict(), ["V.3"], SUPP + ["V.2"]),
    "linear attenuation -0.10 per nat": (dict(curve="linear", par=-0.10), ["V.3", "V.5"], SUPP),
    "linear attenuation -0.15 per nat": (dict(curve="linear", par=-0.15), ["V.3", "V.5"], SUPP),
    "exponential attenuation rate 0.10": (dict(curve="exp", par=0.10), ["V.3", "V.5"], SUPP),
    "accelerating attenuation 0.01 per nat^2": (dict(curve="accel", par=0.01), ["V.3", "V.5"], SUPP),
    "accelerating attenuation 0.02 per nat^2": (dict(curve="accel", par=0.02), ["V.3", "V.5"], SUPP),
    "readout floor at -12 (deep cells floored)": (dict(F=-12.0), ["V.0f", "V.3", "V.5"], SUPP),
    "readout floor at -15 (settled cells near it)": (dict(F=-15.0, mu_s=11.0), ["V.0f", "V.3", "V.5"], SUPP),
    "suppression 0.5 above a floor at -18": (dict(F=-18.0, delta=0.5), ["V.1", "V.1h", "V.0f"], ["V.2", "V.3"]),
    "settled deep but in range (mu_s 14), suppression 0.5": (dict(mu_s=14.0, delta=0.5), ["V.1", "V.1h"], ["V.2", "V.3"]),
    "settled deep but in range (mu_s 14), counteraction": (dict(mu_s=14.0), ["V.3", "V.5"], SUPP + ["V.2"]),
    "data support, default 0 (rho 0)": (dict(rho=0.0), ["V.2"], SUPP + ["V.3"]),
    "data support, rho 0.3": (dict(rho=0.3), ["V.2"], SUPP + ["V.3"]),
    "data support, rho 0.6": (dict(rho=0.6), ["V.2"], SUPP + ["V.3"]),
    "data support rho 0.3 with accelerating attenuation 0.01": (dict(rho=0.3, curve="accel", par=0.01), ["V.2", "V.5"],
                                                                SUPP),
    "suppression delta 0.25 (0.52 nat)": (dict(delta=0.25), ["V.1", "V.1h"], ["V.2", "V.3"]),
    "suppression delta 0.5 (1.04 nat)": (dict(delta=0.5), ["V.1", "V.1h"], ["V.2", "V.3"]),
    "suppression delta 1 (full)": (dict(delta=1.0), ["V.1", "V.1h"], ["V.2", "V.3"]),
    "suppression 0.5 with exponential attenuation 0.10": (dict(delta=0.5, curve="exp", par=0.10), ["V.1", "V.1h"],
                                                           ["V.2", "V.3"]),
    "suppression 0.5 with data support rho 0.6": (dict(delta=0.5, rho=0.6), ["V.4", "V.1", "V.1h"], ["V.3"]),
    "suppression 0.5 with data support rho 0.3": (dict(delta=0.5, rho=0.3), ["V.4", "V.1", "V.1h", "V.2", "V.5"], ["V.3"]),
    "settled registered beyond the ladder (mu_s 18)": (dict(mu_s=18.0), ["V.0"], SUPP),
    "suppression 0.5, settled beyond the ladder (mu_s 18)": (dict(delta=0.5, mu_s=18.0), ["V.0"], ["V.2", "V.3"]),
    "under-reading (slope 0.8), suppression 0.5": (dict(read=0.8, delta=0.5), ["V.1", "V.1h", "V.0"], ["V.2", "V.3"]),
    "under-reading (slope 0.8), counteraction": (dict(read=0.8), ["V.3", "V.5", "V.0"], SUPP + ["V.2"]),
}


def run(reps, ns, rng, scale=1.0):
    out = {}
    old = (I.SD_G_OPEN.copy(), I.SD_G_OS, I.SD_G_SETTLED)
    I.SD_G_OPEN, I.SD_G_OS, I.SD_G_SETTLED = old[0] * scale, old[1] * scale, old[2] * scale
    try:
        for name, (acc, stated, forb) in PLANTED.items():
            out[name] = {"learner": acc}
            for n in ns:
                c = collections.Counter(I.study(rng, n, acc)["row"] for _ in range(reps))
                st = sum(c[r] for r in stated) / reps
                fb = {r: c[r] / reps for r in forb}
                out[name][str(n)] = {"rows": {k: round(v / reps, 4) for k, v in c.most_common()}, "stated": stated,
                                     "p_stated": round(st, 4), "forbidden": {k: round(v, 4) for k, v in fb.items()},
                                     "accept": bool(st >= 0.90 and all(v <= 0.05 for v in fb.values()))}
    finally:
        I.SD_G_OPEN, I.SD_G_OS, I.SD_G_SETTLED = old
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    path = sys.argv[2] if len(sys.argv) > 2 else "notes/research/ESv3_identify.json"
    t0 = time.time()
    res = {"reps": reps, "margin": I.MARGIN, "clamp_max": I.CLAMP_MAX,
           "noise": {"SD_N": I.SD_N, "SD_G_OPEN": I.SD_G_OPEN.tolist(), "SD_G_OS": I.SD_G_OS,
                     "SD_G_SETTLED": I.SD_G_SETTLED, "G_SEED_SD": I.G_SEED_SD},
           "base": run(reps, (16, 32, 64), np.random.default_rng(20261215)),
           "pessimistic_sd_x1.25": run(max(reps // 2, 500), (32, 64), np.random.default_rng(20261216), scale=1.25)}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(path, "w"), indent=1)
    for name, d in res["base"].items():
        print(f"{name:58s}", " | ".join(f"n={n}: {v['p_stated']:.2f} max-forb {max(v['forbidden'].values()):.3f} "
                                        f"{'ok' if v['accept'] else '--'}" for n, v in d.items() if n != "learner"))
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
