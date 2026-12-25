"""Run both offline analyses in a temporary directory and check the saved tables."""
import csv
from gzip import open as gzip_open
from itertools import zip_longest
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REFERENCES = HERE / "results"
ROWS = {
    "cells.csv": 504, "fitted_thresholds.csv": 168, "floating_decision_changes.csv": 28,
    "held_out_threshold.csv": 504, "laws.csv": 24, "matched_models.csv": 24,
    "ordering.csv": 168, "paired_scores.csv": 16128, "pairs.csv": 168,
    "primary14.csv": 14, "primary84.csv": 84, "threshold_summary.csv": 672,
    "thresholds.csv.gz": 74124,
}


def check_csv(reference, actual):
    reader = gzip_open if reference.suffix == ".gz" else open
    count = 0
    with reader(reference, "rt", newline="") as left, reader(actual, "rt", newline="") as right:
        for line, (saved, fresh) in enumerate(zip_longest(csv.reader(left), csv.reader(right)), 1):
            if saved is None or fresh is None or len(saved) != len(fresh):
                raise ValueError(f"Different shape in {reference.name} on line {line}")
            if line == 1:
                if saved != fresh:
                    raise ValueError(f"Different header in {reference.name}")
                fields = saved
                continue
            count += 1
            for key, expected, observed in zip(fields, saved, fresh, strict=True):
                if expected == observed:
                    continue
                # Preserve exact labels, counts, decisions, cutoffs, and near-zero tie traces.
                if key not in {"strict_cutoff", "best_threshold", "threshold", "floating",
                               "exact", "L_A", "L_B"} and "." in expected:
                    if math.isclose(float(expected), float(observed), rel_tol=0, abs_tol=1e-12):
                        continue
                raise ValueError(f"{reference.name} line {line} field {key}: {expected} vs {observed}")
    if count != ROWS[reference.name]:
        raise ValueError(f"Unexpected row count in {reference.name}: {count}")


def check_json(saved, fresh, key):
    if type(saved) is not type(fresh):
        raise ValueError(f"Type changed at {key}")
    if isinstance(saved, dict) and saved.keys() == fresh.keys():
        for field in saved:
            check_json(saved[field], fresh[field], f"{key}.{field}")
    elif isinstance(saved, list) and len(saved) == len(fresh):
        for i, (a, b) in enumerate(zip(saved, fresh)):
            check_json(a, b, f"{key}[{i}]")
    elif isinstance(saved, float) and math.isclose(saved, fresh, abs_tol=1e-12, rel_tol=0):
        return
    elif saved != fresh:
        raise ValueError(f"Mismatch at {key}")


def main():
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "replay"
        for script in ("replay.py", "fit_threshold.py"):
            subprocess.run([sys.executable, "-I", str(HERE / script), str(out)], check=True)
        for filename in ROWS:
            check_csv(REFERENCES / filename, out / filename)
        for filename in ("qualification.json", "run.json"):
            saved, fresh = [json.loads((p / filename).read_text()) for p in (REFERENCES, out)]
            if filename == "run.json":
                for version in ("numpy", "scipy"):
                    saved.pop(version)
                    fresh.pop(version)
            check_json(saved, fresh, filename)
        exact = sum(f.read_bytes() == (out / f.name).read_bytes() for f in REFERENCES.iterdir()
                    if f.name in ROWS or f.name in {"qualification.json", "run.json"})
        print(f"Verified 13 tables and two JSON files. {exact} of 15 were byte-identical.")


if __name__ == "__main__":
    main()
