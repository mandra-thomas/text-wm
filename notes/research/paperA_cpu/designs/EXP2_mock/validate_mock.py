"""Validate the calibrated NGC4666 mock against stored half-widths (design EXP2, section 11; review finding B1).

For every stored share in NGC4666_mock_calibration.json that the mock can reproduce, this plants the stored means
(G and the numerator's share), builds the mock structure from that source's own estimates (G's SD and ICC on the
contrast's items; the numerator's SD ratio, ICC and item- and game-level correlations with G), uses the stored item
set's game sizes, simulates `n` datasets and computes the 98.33% game-clustered half-width of the share with the
study's own `Readout.share` (B = 2000, the study's seed). It reports the mean and the 5th to 95th percentile range of
the mock half-widths, the stored half-width, and the same for the legacy mock (independent noise, ICC 0.2, item SD of
every condition difference = G's SD).

Stored share -> mock share:
  waveB  swapped_vs_neutral -> (swapped - neutral) / G;  real_vs_neutral -> (real - neutral) / G
  rq1    existence -> (swapped+both - swapped) / G;      both_named -> (real+both - swapped+both) / G  (role)
  lexsem assert_cc -> assertion share (control items);  use_cc -> listed-word share;
         assert_unc -> (swapped+assert X - swapped) / G  (= carrier + assertion contrasts: also tests the
         conditional-independence assumption of the condition tree)

  PYTHONPATH=<checkout> python validate_mock.py --n 30 --out NGC4666_mock_validation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from wf.research.ngc import analysis as An
from wf.research.ngc import mock as M

LEVEL = 1 - 0.05 / 3
FILLER = {"sd_ratio": 1.0, "icc": 0.2, "rho_item": 0.0, "rho_game": 0.0}  # contrasts not in the validated share
# stored share -> (mock numerator, subset, {mock contrast: stored analog}, {Truth field: stored share})
MAP = {
    ("waveB", "swapped_vs_neutral"): (("swapped", "neutral"), None, {"swapped_vs_neutral": "swapped_vs_neutral"},
                                      {"swapped_vs_neutral": "swapped_vs_neutral"}),
    ("waveB", "real_vs_neutral"): (("real", "neutral"), None, {"swapped_vs_neutral": "swapped_vs_neutral"},
                                   {"swapped_vs_neutral": "swapped_vs_neutral"}),
    ("rq1", "existence"): (("swapped_both", "swapped"), None, {"swapped_both": "existence"},
                           {"swapped_both_shift": "existence"}),
    ("rq1", "both_named"): (("real_both", "swapped_both"), None, {"swapped_both": "existence", "role": "both_named"},
                            {"swapped_both_shift": "existence", "role": "both_named"}),
    ("lexsem", "assert_cc"): (("swapped_assert_x", "swapped_assert_c"), "control",
                              {"carrier_assert": "carrier_assert", "assert": "assert_cc"},
                              {"assert_carrier": "carrier_assert", "assert_share": "assert_cc"}),
    ("lexsem", "use_cc"): (("swapped_word_x", "swapped_word_c"), "control",
                           {"carrier_word": "carrier_use", "word": "use_cc"},
                           {"word_carrier": "carrier_use", "word_share": "use_cc"}),
    ("lexsem", "assert_unc"): (("swapped_assert_x", "swapped"), None,
                               {"carrier_assert": "carrier_assert", "assert": "assert_cc"},
                               {"assert_carrier": "carrier_assert", "assert_share": "assert_cc"}),
}


def cases(cal: dict) -> list[dict]:
    out = []
    for key, e in sorted(cal["estimates"].items()):
        src = key.split("|")[0]
        for (s, name), (num, sub, analogs, shares) in MAP.items():
            if s != src or name not in e["contrasts"]:
                continue
            c = e["contrasts"][name]
            if not all(a in e["contrasts"] for a in analogs.values()):
                continue
            contrasts = {v[1]: FILLER for v in M.TREE.values() if v[1] != "G"}
            for mc, an in analogs.items():
                contrasts[mc] = {k: e["contrasts"][an][k] for k in FILLER}
            structure = {"G": {"sd": c["G_sd"], "icc": c["G_icc"]}, "contrasts": contrasts}
            kw = {f: e["contrasts"][an]["share"] for f, an in shares.items()}
            out.append({"key": key, "share_name": name, "num": num, "subset": sub, "G": c["G_mean"],
                        "sd": c["G_sd"], "structure": structure, "shares": kw, "game_sizes": c["game_sizes"],
                        "stored_share": c["share"], "stored_half_width": c["stored_half_width"]})
    return out


def half_width(case: dict, seed: int, legacy: bool) -> tuple[float, float]:
    tr = M.Truth(G=case["G"], sd=case["sd"], structure=None if legacy else case["structure"], **case["shares"])
    d = M.simulate({"cand": tr, "yn": tr}, seed=seed, game_sizes=case["game_sizes"], icc=0.2)
    R = An.Readout(An.table_from_mock(d, "cand"), {}, 2000, An.RNG_SEED, permutations=False)
    sub = d.meta["control"].astype(bool) if case["subset"] == "control" else None
    s = R.share(case["num"], sub, LEVEL)
    return (s["ci"][1] - s["ci"][0]) / 2, s["estimate"]


def validate(n: int = 30, seed0: int = 70_000) -> dict:
    cal = M.calibration()
    rows = []
    for c in cases(cal):
        r = {k: c[k] for k in ("key", "share_name", "stored_share", "stored_half_width")}
        r["items"], r["games"] = int(sum(c["game_sizes"])), len(c["game_sizes"])
        for label, legacy in (("calibrated", False), ("legacy", True)):
            hw, est = zip(*(half_width(c, seed0 + k, legacy) for k in range(n)))
            hw = np.array(hw)
            r[label] = {"mean_half_width": float(hw.mean()), "p05": float(np.percentile(hw, 5)),
                        "p95": float(np.percentile(hw, 95)), "mean_share": float(np.mean(est)),
                        "ratio_to_stored": float(hw.mean() / c["stored_half_width"])}
        rows.append(r)
    return {"study": "NGC4666", "what": "mock half-widths vs stored half-widths (no NGC4666 score)", "n_datasets": n,
            "level": LEVEL, "bootstrap_B": 2000, "calibration_sha256": M.calibration_sha256(), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = validate(a.n)
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {a.out} in {out['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
