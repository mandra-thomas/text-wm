"""Score the matched public-cost harm gap when the learned Gemma factor is unsupported."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_game", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.per_game.read_text())
    records = data["metrics"]
    n = len(data["games"])
    samples = np.random.Generator(np.random.PCG64(2026122404)).integers(n, size=(4000, n))
    errors = {}
    for arm in ("independent_public", "covariance_public"):
        r = records["gap/harm/error/" + arm]
        errors[arm] = np.asarray(r["sum"])/r["n"]
    ind, cov = errors.values()
    paired = abs(ind[samples].mean(1))-abs(cov[samples].mean(1))
    with args.output.open("x") as f:
        json.dump({"scope": "exploratory public-cost harm supplement on matched 81 games",
                   "absolute_gap_error_gain": float(abs(ind.mean())-abs(cov.mean())),
                   "paired_95_percent_interval": np.quantile(paired, [.025, .975]).tolist()},
                  f, indent=2)
        f.write(chr(10))


if __name__ == "__main__":
    main()
