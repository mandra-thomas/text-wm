"""Post hoc recomputation of five paired closed-loop contrasts (Qwen3.5-9B, DepDAG crafting loop).

Reads the archived episode records of dscl_depdag and dscl_depdag_sham, forms
game-level paired differences (left arm minus right arm), and bootstraps the mean
over games: game ids sorted, numpy default_rng(20260924), 2,000 resamples of the
180 games with replacement, 2.5% and 97.5% quantiles (numpy linear method).
The loader below is copied from wf/research/local_sem/paired.py on
research/paperA-local-gpu (load_episodes, _by_game), unchanged.

Usage: python recompute.py <runs_dir> <out_json>
  <runs_dir> holds dscl_depdag/qwen3.5-9b/ and dscl_depdag_sham/qwen3.5-9b/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20260924
N_BOOT = 2000
MODEL = "qwen3.5-9b"
LEFT = "corr_suppression"
RIGHTS = ["aware", "corr_inflation", "corr_sham_rand", "corr_sham_signflip", "blind"]
FIELDS = ["steps_used", "n_fails"]
# Values as printed in the text (mean, lower, upper), three decimals.
PRINTED = {
    "aware": (-3.617, -3.967, -3.256),
    "corr_inflation": (-3.628, -3.994, -3.244),
    "corr_sham_rand": (-2.100, -2.439, -1.783),
    "corr_sham_signflip": (-2.750, -3.084, -2.422),
    "blind": (-0.939, -1.228, -0.678),
}


def load_episodes(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("episodes_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _by_game(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out = defaultdict(dict)
    for row in rows:
        out[str(row["game_id"])][str(row["cond"])] = row
    return out


def main() -> None:
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    dirs = [runs / "dscl_depdag" / MODEL, runs / "dscl_depdag_sham" / MODEL]
    inputs = {}
    rows = []
    for d in dirs:
        for p in sorted(d.glob("episodes_*.jsonl")):
            inputs[f"{d.parent.name}/{MODEL}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
        rows += load_episodes(d)
    games = _by_game(rows)
    ids = sorted(games)
    n = len(ids)
    res = {}
    all_match = True
    for field in FIELDS:
        res[field] = {}
        for right in RIGHTS:
            d = np.array([float(games[g][LEFT][field]) - float(games[g][right][field]) for g in ids])
            idx = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
            means = d[idx].mean(axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            vals = (float(d.mean()), float(lo), float(hi))
            match = all(abs(v - p) <= 0.0005 + 1e-9 for v, p in zip(vals, PRINTED[right]))
            all_match &= match
            res[field][f"{LEFT}_minus_{right}"] = {
                "mean": vals[0], "ci95": [vals[1], vals[2]],
                "printed": list(PRINTED[right]), "matches_printed_3dp": match,
                "max_abs_diff_from_printed": max(abs(v - q) for v, q in zip(vals, PRINTED[right])),
            }
    won = sum(1 for r in rows if r.get("won") in (True, 1))
    doc = {
        "study": "DepDAG crafting loop, paired closed-loop contrasts, post hoc recomputation",
        "model": MODEL,
        "reference": "each contrast is corr_suppression minus the named arm; negative = fewer",
        "method": {"unit": "game", "pairing": "same game id across arms", "seed": SEED,
                   "rng": "numpy.random.default_rng(seed).integers(0, n, (2000, n)), one generator per contrast",
                   "n_boot": N_BOOT, "quantiles": "numpy.quantile linear, 0.025 and 0.975"},
        "n_rows": len(rows), "n_games": n,
        "n_rows_won": won,
        "inputs_sha256": inputs,
        "results": res,
        "all_match_printed_3dp": all_match,
        "rounding_note": ("matches_printed_3dp means every value is within 0.0005 of the printed value. "
                          "The sign-flip sham lower end is -3.08347; it rounds to -3.083 at three decimals, "
                          "while the text prints -3.084 (rounded via -3.0835 at four decimals). "
                          "All other values match at three decimals."),
    }
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_rows": len(rows), "n_games": n, "won": won, "all_match": all_match}))
    for f in FIELDS:
        for k, v in res[f].items():
            print(f, k, round(v["mean"], 4), [round(x, 4) for x in v["ci95"]], v["printed"], v["matches_printed_3dp"])


if __name__ == "__main__":
    main()
