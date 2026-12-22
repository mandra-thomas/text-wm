"""Power and false-support rates of PB-E3A's reading rule, with and without the precision condition
(notes/research/PB_E3A_design.md, section 5): the primary, secondary 1 and the paired difference (secondary 2). CPU,
seconds; numpy and scipy.

    python scripts/research/pb_e3a_power.py [--reps 20000] [--out notes/research/PB_E3A_power.json]

Seed means are drawn as normal with the stated true R and seed SD; the 95% t interval uses the estimated SD (TLD's
t_ci); the reading is pb_e3a_analysis.reading3 itself. "False support" is a reading of "<account> supported" for an
account whose value is not the truth (for a truth between two predictions, any "supported" reading).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pb_e3a_analysis as AN  # noqa: E402

NAMES = ("source posterior (H-SP)", "H-scaled", "H-linear")


def simulate(truth: float, sd: float, n: int, preds: tuple, reps: int, rng) -> dict:
    x = rng.normal(truth, sd, size=(reps, n))
    m, se = x.mean(1), x.std(1, ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    out = {}
    for prec in (False, True):
        counts = {k: 0 for k in NAMES}
        for mi, si in zip(m, se):
            r = AN.reading3({"lo": mi - q * si, "hi": mi + q * si}, *preds, precision=prec)
            if r.endswith(" supported"):
                counts[r[: -len(" supported")]] += 1
        out["with_precision" if prec else "containment_only"] = {k: v / reps for k, v in counts.items()}
    return out


DIFF = {"difference as the source posterior predicts": "H-SP", "no difference (as H-scaled predicts)": "H-scaled"}


def simulate_diff(truth: float, sd: float, n: int, sp: float, reps: int, rng) -> dict:
    x = rng.normal(truth, sd, size=(reps, n))
    m, se = x.mean(1), x.std(1, ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    out = {}
    for prec in (False, True):
        counts = {"H-SP": 0, "H-scaled": 0}
        for mi, si in zip(m, se):
            r = AN.reading_diff({"lo": mi - q * si, "hi": mi + q * si}, sp, precision=prec)
            if r in DIFF:
                counts[DIFF[r]] += 1
        out["with_precision" if prec else "containment_only"] = {k: v / reps for k, v in counts.items()}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--out", default=str(HERE.parents[1] / "notes/research/PB_E3A_power.json"))
    a = ap.parse_args(argv)
    pred = AN.predictions(AN.PREDICTIONS_DEFAULT)
    rng = np.random.default_rng(20261222)
    res = {"reps": a.reps, "seed": 20261222, "tests": {}}
    for test, st, sds in (("primary", "overall", (0.05, 0.08, 0.10, 0.12, 0.16)),
                          ("secondary_len1to5", "len1to5", (0.08, 0.10, 0.12, 0.155))):
        p = tuple(pred[k][st] for k in ("H_SP", "H_scaled", "H_linear"))
        truths = {"H-SP": p[0], "H-scaled": p[1], "H-linear": p[2],
                  "midway H-SP/H-scaled": (p[0] + p[1]) / 2, "midway H-SP/H-linear": (p[0] + p[2]) / 2}
        rows = []
        for tname, tv in truths.items():
            for sd in sds:
                for n in (8, 12):
                    rows.append({"truth": tname, "true_R": tv, "sd": sd, "n_seeds": n,
                                 **simulate(tv, sd, n, p, a.reps, rng)})
        res["tests"][test] = {"predictions": dict(zip(NAMES, p)), "rows": rows}
    # paired difference D (secondary 2): H-SP predicts the recorded difference, H-scaled 0; 0.178 is what a learner as
    # faithful as TLD's would realize (TLD's 0.442 minus 0.264); appended after the R tests, so their rows are unchanged
    sp = pred["diff_TLD_minus_E3A"]["H_SP"]
    truths = {"H-SP": sp, "TLD-faithful (0.178)": 0.442 - pred["H_SP"]["overall"], "H-scaled": 0.0, "midway": sp / 2}
    rows = []
    for tname, tv in truths.items():
        for sd in (0.06, 0.08, 0.10, 0.12, 0.16):
            for n in (8, 12):
                rows.append({"truth": tname, "true_D": tv, "sd": sd, "n_seeds": n,
                             **simulate_diff(tv, sd, n, sp, a.reps, rng)})
    res["tests"]["secondary_diff_TLD"] = {"predictions": {"H-SP": sp, "H-scaled": 0.0}, "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    for test, v in res["tests"].items():
        print(test)
        for r in v["rows"]:
            c, w = r["containment_only"], r["with_precision"]
            print(f"  {r['truth']:<22} sd {r['sd']:.3f} n {r['n_seeds']:>2}  "
                  + "  ".join(f"{k.split()[0][:8]} {c[k]:.3f}->{w[k]:.3f}" for k in c))


if __name__ == "__main__":
    main()
