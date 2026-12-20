"""NGC4666 (design EXP2, section 11 "Analysis on planted mock scores"): reading rates under planted truths and the
expected 98.33% half-widths of every primary estimand, on mock scores only (no model output is read).

Mock generator: the calibrated one of wf.research.ngc.mock (implementation clarification 8, review finding B1): G
and its item SD and game ICC per model and readout from the stored wave B G2 targets on the frozen sample; every
numerator contrast with the SD ratio, ICC and item- and game-level correlation with G of its stored analog
(EXP2_mock/NGC4666_mock_calibration.json, written by EXP2_mock/calibrate_mock.py; transfer rule fixed there; the
file's SHA-256 is recorded in the output). Validated against stored half-widths by EXP2_mock/validate_mock.py.
The previous output (legacy generator: independent noise, ICC 0.2, every numerator uncorrelated with G) is kept as
EXP2_mock/NGC4666_mock_rates_v1_independent.json.

Planted truths (shares of the planted reference effect G; the frozen sample's 125 game sizes, or the population's):
  full_and_zero      assertion share 1 (carrier-controlled), role share 0   -> assertion "full", role "about zero"
  role_half          role share 0.5                                         -> role "partial", never "about zero"
  role_minus_half    role share -0.5                                        -> role "reversed"
  G_zero             G = 0                                                  -> reference rule fails, "share not readable"
  readouts_differ    role 0 on the two-candidate readout, 1 on yes/no       -> "readout-dependent"
  split_same         swapped and real both above neutral (G split)          -> "same direction"
Every reading uses the code of wf.research.ngc.analysis (analyse_readout for the primaries; Readout.share/nats,
reading, robustness and split_reading otherwise) at the model's decision level (98.33%) and the shared bootstrap
(B = 2000). The split uses the secondary 95% level.

  python scripts/ngc_mock_rates.py --n 200 --out notes/research/paperA_cpu/designs/EXP2_mock/NGC4666_mock_rates.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wf.research.ngc import analysis as An  # noqa: E402
from wf.research.ngc import mock as M  # noqa: E402
from wf.research.ngc.params import PRIMARIES, READOUTS, SECONDARY_LEVEL, Params  # noqa: E402

MODELS = ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "ministral3-8b-it")
LEVEL = 1 - 0.05 / 3
BOUNDS = (-0.25, 0.25, 0.75, 1.25)
PARAMS = Params(100.0, "included", "plain_only", BOUNDS, {m: LEVEL for m in MODELS}, "mock")

CASES = {
    "full_and_zero": ({"assert_share": 1.0, "role": 0.0}, {"assert_share": 1.0, "role": 0.0}),
    "role_half": ({"role": 0.5}, {"role": 0.5}),
    "role_minus_half": ({"role": -0.5}, {"role": -0.5}),
    "G_zero": ({"G": 0.0}, {"G": 0.0}),
    "readouts_differ": ({"role": 0.0}, {"role": 1.0}),
    "split_same": ({}, {}),
}


def truths(model: str, case: str, items_scale: dict | None = None) -> dict:
    kc, ky = CASES[case]
    out = {}
    for r, kw in zip(READOUTS, (kc, ky)):
        kw = dict(kw)
        if "G" in kw:
            G = kw.pop("G")
            out[r] = M.replace(M.stored_truth(model, r, **kw), G=G)
        else:
            out[r] = M.stored_truth(model, r, **kw)
    return out


def one_dataset(model: str, case: str, seed: int, items: str = "sample", B: int = 2000) -> dict:
    """Readings of one planted dataset: per readout, the role and assertion-share labels (and kinds), the reference
    rule, the G split; and the role robustness label."""
    d = M.simulate(truths(model, case), items=items, seed=seed)
    res: dict = {"readouts": {}}
    rd = {}
    for r in READOUTS:
        tab = An.table_from_mock(d, r)
        a = An.analyse_readout(tab, model, r, PARAMS, False, B=B, seed=An.RNG_SEED, secondary=False,
                               permutations=False)
        R = An.Readout(tab, {}, B, An.RNG_SEED, permutations=False)
        ctrl = tab.meta["control"].astype(bool)
        out = {"G3_pass": a["G3_reference_rule"]["pass"]}
        for e in ("role", "assert_share"):
            if e in a["primaries"]:
                out[e] = a["primaries"][e]["reading"]
            else:  # not primary for this model: the same share and rule at the decision level
                (x, y), sub = An.SHARES[e]
                s = R.share((x, y), ctrl if sub == "control" else None, LEVEL)
                out[e] = (An.reading(s["ci"], BOUNDS) if a["G3_reference_rule"]["pass"]
                          else An.status_reading("share not readable", "G3"))
        if case == "split_same":
            n1, n2 = (R.nats(*s, level=SECONDARY_LEVEL) for s in An.SPLITS["G_vs_neutral"])
            out["split_G_vs_neutral"] = An.split_reading(n1["ci"], n2["ci"])
        rd[r] = out["role"]
        res["readouts"][r] = {k: (v["label"] if isinstance(v, dict) else v) for k, v in out.items()}
    res["role_robustness"] = An.robustness(rd["cand"], rd["yn"])
    return res


def half_widths(model: str, value: float, items: str, seed: int, B: int = 2000) -> dict:
    """98.33% half-widths of the model's primaries (shares) at the planted value, per readout."""
    tr = {r: M.stored_truth(model, r, role=value, assert_share=value, word_share=value) for r in READOUTS}
    d = M.simulate(tr, items=items, seed=seed)
    out = {}
    for r in READOUTS:
        R = An.Readout(An.table_from_mock(d, r), {}, B, An.RNG_SEED, permutations=False)
        ctrl = d.meta["control"].astype(bool)
        for e in PRIMARIES[model]:
            (x, y), sub = An.SHARES[e]
            s = R.share((x, y), ctrl if sub == "control" else None, LEVEL)
            out[f"{r}/{e}"] = (s["ci"][1] - s["ci"][0]) / 2
    return out


def _rates_job(args):
    model, case, seeds = args
    return model, case, [one_dataset(model, case, s) for s in seeds]


def _hw_job(args):
    model, value, items, seeds = args
    return model, value, items, [half_widths(model, value, items, s) for s in seeds]


def summarise(results: list[dict]) -> dict:
    n = len(results)
    out = {"n_datasets": n, "role_robustness": dict(Counter(r["role_robustness"] for r in results))}
    for ro in READOUTS:
        keys = results[0]["readouts"][ro].keys()
        out[ro] = {k: dict(Counter(str(r["readouts"][ro][k]) for r in results)) for k in keys}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="datasets per model and planted truth")
    ap.add_argument("--n-hw", type=int, default=100, help="datasets per half-width cell")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    chunks = 10
    jobs = [(m, c, list(range(k, a.n, chunks))) for m in MODELS for c in CASES for k in range(chunks)]
    hw_jobs = [(m, v, it, list(range(10_000 + k, 10_000 + a.n_hw, chunks)))
               for m in MODELS for v in (0.0, 0.5) for it in ("sample", "all") for k in range(chunks)]
    raw: dict = {}
    hw: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for m, c, res in ex.map(_rates_job, jobs):
            raw.setdefault(m, {}).setdefault(c, []).extend(res)
        for m, v, it, res in ex.map(_hw_job, hw_jobs):
            hw.setdefault(m, {}).setdefault(f"{it}|{v}", []).extend(res)
    rates = {m: {c: summarise(v) for c, v in cs.items()} for m, cs in raw.items()}
    widths = {m: {k: {e: float(np.mean([x[e] for x in v])) for e in v[0]} for k, v in cs.items()}
              for m, cs in hw.items()}
    out = {"study": "NGC4666", "what": "mock-score reading rates and expected 98.33% half-widths (no model output)",
           "decision_level": LEVEL, "zone_bounds": list(BOUNDS), "bootstrap_B": 2000,
           "generator": "calibrated (wf.research.ngc.mock, condition tree; clarification 8)",
           "calibration_file": "notes/research/paperA_cpu/designs/EXP2_mock/NGC4666_mock_calibration.json",
           "calibration_sha256": M.calibration_sha256(),
           "planted_G_and_item_sd": {m: {r: [M.STORED[m][r][0], M.stored_truth(m, r).sd] for r in READOUTS}
                                     for m in MODELS},
           "G_icc": {m: {r: M.stored_truth(m, r).structure["G"]["icc"] for r in READOUTS} for m in MODELS},
           "primary_structure_provenance": {
               m: {r: {k: {f: M.stored_truth(m, r).structure["contrasts"][k][f] for f in
                           ("analog", "rule", "sd_ratio", "icc", "rho_item", "rho_game")}
                       for k in ("role", "assert", "word")} for r in READOUTS} for m in MODELS},
           "cases": {c: {"cand": kc, "yn": ky} for c, (kc, ky) in CASES.items()},
           "rates": rates, "half_widths": widths,
           "half_width_key": "'<items>|<planted share>' -> '<readout>/<estimand>': mean (hi - lo) / 2 on the share "
                             "scale; items 'sample' = 1,594, 'all' = 4,666",
           "seconds": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {a.out} in {out['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
