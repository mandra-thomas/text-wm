"""QFL calibration (design §3): DS-CL-rule thresholds from `depdag_v1` scores; threshold file + SHA-256 file.

Rule (DS-CL's, unchanged): per model and line, `existing_data.threshold_for_rate(fail_scores, rate,
conservative=True)` at rates 0.10 and 0.20, over the infeasible candidates (`works` false) of all 210 `depdag_v1`
games. Scores are read with the frozen `analyze_dspa.load_scores` / `_get_score`. The threshold file holds thresholds,
counts and input hashes only (no contrast), in the layout of `dscl_calib_v1.json` (models -> model -> line); the run
folder copy is `calib/<model>/qfl_thresholds_outcome.json` (INTERFACE.md).

CLI:
  python -m wf.research.qfl.calib --model M --readout out --score-dirs D1 D2 ... --out thresholds.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.ds_pa.analyze_dspa import _get_score, load_scores

LINES = ("blind", "aware", "neutral", "swapped")
RATES = {"tau_fpr10": 0.10, "tau_fpr20": 0.20}
ITEMS_DEFAULT = "data/ds_pa/depdag_v1.jsonl.gz"
CALIB_V1_DEFAULT = "data/ds_pa/dscl_calib_v1.json"
# B1's outcome score folders for Qwen3.5-9B (not the 21 Dec resume), relative to the DS-PA runs root.
QWEN35_OUTCOME_DIRS = ("outcome_qual", "outcome_dev", "outcome_b1")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items(path: str | Path = ITEMS_DEFAULT) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def fail_scores(items: list[dict], scores: dict[str, float], line: str) -> np.ndarray:
    v = []
    for s in items:
        for c in s["cands"]:
            if not c["works"]:
                v.append(_get_score(scores, s["state_id"], c["cand_id"], c["action"], line))
    return np.array(v, float)


def dscl_rule_thresholds(items: list[dict], scores: dict[str, float]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in LINES:
        fs = fail_scores(items, scores, line)
        rec: dict[str, Any] = {k: float(threshold_for_rate(fs, r, conservative=True)) for k, r in RATES.items()}
        rec["n_fail"] = int(np.isfinite(fs).sum())
        rec["n_nan"] = int((~np.isfinite(fs)).sum())
        out[line] = rec
    return out


def score_files(dirs: list[Path], model: str) -> list[Path]:
    return [f for d in dirs if d.exists() for f in sorted(d.glob(f"scores_{model}_shard*.jsonl"))]


def threshold_record(model: str, readout: str, items_path: Path, dirs: list[Path], root: Path | None = None
                     ) -> dict[str, Any]:
    items = load_items(items_path)
    games = {s["game_id"] for s in items}
    sc = load_scores(dirs, model)
    thr = dscl_rule_thresholds(items, sc)
    files = score_files(dirs, model)

    def rel(p: Path) -> str:
        if root is not None:
            try:
                return str(p.relative_to(root))
            except ValueError:
                pass
        return "/".join(p.parts[-3:])

    return {
        "study": "QFL",
        "model": model,
        "readout": readout,
        "rule": "existing_data.threshold_for_rate(fail_scores, rate, conservative=True); infeasible candidates "
                "of all depdag_v1 states; line 'aware' = true objective",
        "rates": RATES,
        "items": {"file": items_path.name, "sha256": sha256_file(items_path), "n_games": len(games),
                  "n_states": len(items)},
        "sources": [{"file": rel(f), "sha256": sha256_file(f)} for f in files],
        "models": {model: thr},
    }


def lines_of(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-line thresholds of a single-model threshold file (layout of `dscl_calib_v1.json`: models -> model -> line)."""
    return rec["models"][rec["model"]]


def all_finite(rec: dict[str, Any]) -> bool:
    return all(math.isfinite(lines_of(rec)[ln][k]) for ln in LINES for k in RATES)


def write_threshold_file(path: str | Path, rec: dict[str, Any]) -> str:
    """Write the threshold JSON and `<name>.sha256` beside it; return the SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sha = sha256_file(path)
    (path.parent / (path.name + ".sha256")).write_text(f"{sha}  {path.name}\n", encoding="utf-8")
    return sha


def verify_threshold_file(path: str | Path) -> dict[str, Any]:
    """Load a threshold file after checking it against its `.sha256` file (fail closed)."""
    path = Path(path)
    want = (path.parent / (path.name + ".sha256")).read_text(encoding="utf-8").split()[0]
    got = sha256_file(path)
    if got != want:
        raise RuntimeError(f"threshold file {path.name}: SHA-256 {got} != recorded {want}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_taus(model: str, outcome_file: str | Path, calib_v1: str | Path = CALIB_V1_DEFAULT
              ) -> dict[str, dict[str, dict[str, float]]]:
    """Loop thresholds `taus[readout][line][tau_key]`: outcome from the QFL threshold file, yes/no from
    `dscl_calib_v1.json` unchanged."""
    rec = verify_threshold_file(outcome_file)
    if rec["model"] != model or rec["readout"] != "out":
        raise RuntimeError(f"threshold file is for {rec['model']}/{rec['readout']}, not {model}/out")
    cal = json.loads(Path(calib_v1).read_text(encoding="utf-8"))["models"][model]
    return {
        "out": {ln: {k: float(lines_of(rec)[ln][k]) for k in RATES} for ln in LINES},
        "yn": {ln: {k: float(cal[ln][k]) for k in RATES} for ln in LINES},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QFL DS-CL-rule thresholds")
    ap.add_argument("--model", required=True)
    ap.add_argument("--readout", default="out", choices=("out", "yn"))
    ap.add_argument("--items", default=ITEMS_DEFAULT)
    ap.add_argument("--score-dirs", nargs="+", required=True)
    ap.add_argument("--root", default=None, help="Recorded source paths are relative to this folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = threshold_record(a.model, a.readout, Path(a.items), [Path(d) for d in a.score_dirs],
                           Path(a.root) if a.root else None)
    if not rec["sources"]:
        print("no score files found", flush=True)
        return 2
    sha = write_threshold_file(a.out, rec)
    print(json.dumps({"sha256": sha, "lines": lines_of(rec), "finite": all_finite(rec)}, indent=1))
    return 0 if all_finite(rec) else 4


if __name__ == "__main__":
    raise SystemExit(main())
