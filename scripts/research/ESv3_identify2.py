"""ES-v3 revised design (after the method review): planted learners through wf.research.esv3.ident2 at 32 and 64 seeds.

    python scripts/research/ESv3_identify2.py [reps] [out.json]      (default 500 replicates; about 30 to 60 minutes)

Acceptance (ES's rule): stated rows in at least 0.90 of runs, each forbidden row at most 0.05. "Known confusion": a
learner the design reads as selective suppression by definition (unequal generalization to the two kinds of equally
unconstrained cell, which is what V.1 means behaviourally); acceptance does not apply.
"""
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from wf.research.esv3 import ident2 as I  # noqa: E402

SUPP = ["V.1", "V.1h", "V.4"]
LEVEL = ["V.3", "V.5"]
P = {
    "counteraction": (dict(), ["V.3"], SUPP + ["V.2"], False),
    "linear attenuation -0.15": (dict(curve="linear", par=-0.15), LEVEL, SUPP, False),
    "exponential attenuation 0.10": (dict(curve="exp", par=0.10), LEVEL, SUPP, False),
    "accelerating attenuation 0.02": (dict(curve="accel", par=0.02), LEVEL, SUPP, False),
    "threshold at 9.5, width 0.3": (dict(curve="threshold", par=(9.5, 0.3)), LEVEL, SUPP, False),
    "threshold at 10, width 0.2": (dict(curve="threshold", par=(10.0, 0.2)), LEVEL, SUPP, False),
    "threshold at 10.5, width 0.5": (dict(curve="threshold", par=(10.5, 0.5)), LEVEL, SUPP, False),
    "threshold at 9.5, width 0.3, settled at 11": (dict(curve="threshold", par=(9.5, 0.3), mu=11.0), LEVEL, SUPP, False),
    "readout floor at -12": (dict(F=-12.0), ["V.0f", "V.3", "V.5"], SUPP, False),
    "data support rho 0 (symmetric), CS pressure 0.3": (dict(rho=0.0, rho_cs_set=0.3 * 0), ["V.2"], SUPP + ["V.3"], False),
    "data support rho 0.3 (symmetric), CS pressure": (dict(rho=0.3, rho_cs_set=0.1), ["V.2"], SUPP + ["V.3"], False),
    "data support rho 0.6 (symmetric), CS pressure": (dict(rho=0.6, rho_cs_set=0.2), ["V.2"], SUPP + ["V.3"], False),
    "fits the data only, CS pressure, generalizes fully (rho 1)": (dict(rho=1.0, rho_cs_set=0.3), ["V.3", "V.5"],
                                                                     SUPP + ["V.2"], False),
    "suppression 0.5": (dict(delta=0.5), ["V.1", "V.1h"], ["V.2", "V.3"], False),
    "suppression 1.0": (dict(delta=1.0), ["V.1", "V.1h"], ["V.2", "V.3"], False),
    "suppression 0.5 with exponential attenuation 0.10": (dict(delta=0.5, curve="exp", par=0.10), ["V.1", "V.1h", "V.5"],
                                                           ["V.2", "V.3"], False),
    "suppression 0.5 with data support rho 0.6": (dict(delta=0.5, rho=0.6, rho_cs_set=0.2), ["V.4", "V.1", "V.1h", "V.5"],
                                                   ["V.3", "V.2"], False),
    "unequal generalization: open 1.0, settled 0.5 (known confusion)": (dict(rho_open=1.0, rho_set=0.5), SUPP, [], True),
    "settled routes shallow (os 3, ex 3, lock 1.5)": (dict(mu_s={"os": 3.0, "ex": 3.0, "lock": 1.5}), ["V.0"], SUPP, False),
    "settled beyond the ladder (mu 15)": (dict(mu=15.0), ["V.0"], SUPP, False),
    "lock shallow only (1.5), suppression 0.5": (dict(mu_s={"lock": 1.5}, delta=0.5), ["V.1", "V.1h"], ["V.2", "V.3"],
                                                  False),
    "reading slope 0.8 on average, counteraction": (dict(read_mean=0.8), ["V.0", "V.3", "V.5"], SUPP + ["V.2"], False),
}


def run(reps, ns, rng, extra=None):
    out = {}
    for name, (acc, stated, forb, known) in P.items():
        acc = {**acc, **(extra or {})}
        out[name] = {"learner": {k: (list(v) if isinstance(v, tuple) else v) for k, v in acc.items()},
                     "known_confusion": known}
        for n in ns:
            c = collections.Counter(I.study(rng, n, acc)["row"] for _ in range(reps))
            st = sum(c[r] for r in stated) / reps
            fb = {r: round(c[r] / reps, 4) for r in forb}
            out[name][str(n)] = {"rows": {k: round(v / reps, 4) for k, v in c.most_common()}, "stated": stated,
                                 "p_stated": round(st, 4), "forbidden": fb,
                                 "accept": None if known else bool(st >= 0.90 and all(v <= 0.05 for v in fb.values()))}
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    path = sys.argv[2] if len(sys.argv) > 2 else "notes/research/ESv3_identify2.json"
    t0 = time.time()
    res = {"reps": reps, "margin": I.MARGIN, "gate_share": I.GATE_SHARE,
           "base_read_sd_0.2": run(reps, (32, 64), np.random.default_rng(20261217)),
           "pessimistic_read_sd_0.35": run(max(reps // 2, 250), (32, 64), np.random.default_rng(20261218),
                                           extra={"read_sd": 0.35})}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(path, "w"), indent=1)
    for name, d in res["base_read_sd_0.2"].items():
        print(f"{name:66s}", " | ".join(f"n={n}: {v['p_stated']:.2f} max-forb "
                                        f"{max(v['forbidden'].values()) if v['forbidden'] else 0:.3f} {v['accept']}"
                                        for n, v in d.items() if n.isdigit()))
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
