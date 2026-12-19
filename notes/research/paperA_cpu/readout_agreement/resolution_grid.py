"""EXPLORATORY add-on to readout_agreement.py: how coarse are the stored yes/no scores?

For every part A checkpoint (4,666 settled failures) and every part D model (prompt-format archive, reference
rendering), the yes/no change real minus swapped task line is rebuilt from the same per-item inputs and with the
same item selection as readout_agreement.py (its loader, checkpoint list and record readers are imported), and
three numbers are written per row:
  share_on_0125_grid       share of changes (exact zeros included) that are integer multiples of 0.125 nats,
                           within 1e-9 nats
  n_distinct_changes       number of distinct change values
  share_on_0125_grid_by_tolerance   the same share at tolerances 1e-9 to 1e-5 nats (stored scores carry float
                           rounding noise of about 1e-7 to 1e-6 nats, so the 1e-9 share can miss on-grid values)
  min_nonzero_abs_change   smallest nonzero absolute change (not a measure of resolution: a few off-grid
                           items make it small even when nearly all items lie on the grid)
The item count and the smallest nonzero change are checked against metrics.json of this folder.

Usage (same paths as readout_agreement.py; run from outside this folder):
  RUNS_DIR=text-wm-runs-archive/text-wm-fix18/runs FROZEN_WF=<frozen> \
    text-wm-pilot/.venv/bin/python -I <this folder>/resolution_grid.py --archive text-wm-runs-archive \
    --bundle <repro_bundle> --work <scratch> --out <this folder>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I does not put the script folder on the path
import readout_agreement as ra  # noqa: E402  (also puts the frozen wf export on the path)
from wf import families, rq1x, rq2  # noqa: E402

GRID, TOL = 0.125, 1e-9
TOLS_SENS = (1e-9, 1e-7, 1e-6, 1e-5)  # sensitivity: stored scores carry float rounding of about 1e-7 to 1e-6 nats


def grid_stats(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    on = np.abs(d - GRID * np.round(d / GRID)) <= TOL
    nz = np.abs(d[d != 0])
    return {"n_items": int(len(d)), "share_on_0125_grid": float(on.mean()),
            "share_on_0125_grid_nonzero_only": float(on[d != 0].mean()) if len(nz) else None,
            "share_on_0125_grid_by_tolerance": {f"{t:g}": float(np.mean(np.abs(d - GRID * np.round(d / GRID)) <= t))
                                                for t in TOLS_SENS},
            "share_on_00625_grid_tol_1e-05": float(np.mean(np.abs(d - GRID / 2 * np.round(d / (GRID / 2))) <= 1e-5)),
            "share_exact_zero": float(np.mean(d == 0)), "n_distinct_changes": int(len(np.unique(d))),
            "min_nonzero_abs_change": float(nz.min()) if len(nz) else None,
            "p05_nonzero_abs_change": float(np.percentile(nz, 5)) if len(nz) else None}


def self_test() -> None:
    s = grid_stats(np.array([0.0, 0.125, -0.25, 1.0 + 5e-10, 0.3, 0.3]))
    assert s["n_items"] == 6 and abs(s["share_on_0125_grid"] - 4 / 6) < 1e-12, s
    assert s["n_distinct_changes"] == 5 and s["min_nonzero_abs_change"] == 0.125, s
    assert abs(s["share_on_0125_grid_nonzero_only"] - 3 / 5) < 1e-12 and abs(s["share_exact_zero"] - 1 / 6) < 1e-12


def part_a(arch: Path) -> dict:
    sets = rq1x.rq1x_sets(rq2.load_items(rq2.SOURCES))
    primary, successes = sets["primary"], sets["successes"]
    out = {}
    for label, src, _ in ra.CHECKPOINTS:  # selection as in readout_agreement.part_a
        s, _ = families.same_population(ra.load(arch, src, {}), primary, successes)
        by = {(x["transition_id"], x["condition"]): x for x in s}
        ids = [t["id"] for t in primary if all((t["id"], c) in by and by[(t["id"], c)]["L"] == by[(t["id"], c)]["L"]
                                               for c in ra.ALL6)]
        dyn = np.array([by[(i, "yn_aligned")]["L"] - by[(i, "yn_swapped")]["L"] for i in ids], dtype=float)
        out[label] = grid_stats(dyn)
    return out


def part_d(xgf: Path) -> dict:
    r = xgf / "generation_formats"
    out = {}
    for mdir in sorted((r / "scores").iterdir()):
        recs = list(ra.fmt_records(r, mdir.name, "ref").values())
        out[mdir.name] = grid_stats(np.array([ra.YN(x, "aligned") - ra.YN(x, "swapped") for x in recs]))
    return out


def check(res: dict, metrics: dict) -> None:
    for part, key, blk in (("A", "part_A_crossmodel_4666", "agreement"), ("D", "part_D_generation_formats_ref", "readouts")):
        for row, st in res[part].items():
            b = metrics[key][row][blk]
            if not isinstance(b, dict):
                st["metrics_json_check"] = "readouts not assessable in metrics.json; no stored values to compare"
                continue
            m = b["yes_no_floor_and_resolution"]["min_nonzero_abs_yes_no_change"]
            assert b["n_items"] == st["n_items"], (part, row, b["n_items"], st["n_items"])
            assert abs(m - st["min_nonzero_abs_change"]) <= 1e-12, (part, row, m, st["min_nonzero_abs_change"])
            st["metrics_json_check"] = "n_items and min_nonzero_abs_change equal metrics.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("--archive", "--bundle", "--work", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    self_test()
    out = Path(a.out)
    res = {"A": part_a(Path(a.archive)),
           "D": part_d(ra.safe_extract(Path(a.bundle) / "per_item/generation_formats.tar.gz", Path(a.work) / "xgf"))}
    check(res, json.load(open(out / "metrics.json")))
    doc = {"status": "EXPLORATORY add-on to readout_agreement.py; descriptive",
           "quantity": "yes/no readout change, real minus swapped task line (log-odds, nats), per item",
           "grid": {"step_nats": GRID, "tolerance_nats": TOL, "sensitivity_tolerances_nats": list(TOLS_SENS), "zeros": "exact zeros count as on the grid"},
           "inputs": "as readout_agreement.py: part A per-item scoring files listed in metrics.json inputs_sha256 "
                     "(archive-relative); part D per_item/generation_formats.tar.gz, reference rendering",
           "part_A_crossmodel_4666": res["A"], "part_D_generation_formats_ref": res["D"]}
    (out / "resolution_grid.json").write_text(json.dumps(doc, indent=1) + "\n")
    for p, rows in res.items():
        for k, v in rows.items():
            print(f"{p} {k[:30]:30s} n {v['n_items']:5d} grid {v['share_on_0125_grid']:.3f} distinct {v['n_distinct_changes']:5d} "
                  f"min {v['min_nonzero_abs_change']:.3g} bytol {[round(x, 3) for x in v['share_on_0125_grid_by_tolerance'].values()]}")


if __name__ == "__main__":
    main()
