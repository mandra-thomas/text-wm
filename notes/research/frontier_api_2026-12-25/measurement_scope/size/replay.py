"""Retrospective neutral screen and whole-game intervals from anonymous sufficient statistics."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 25122026
DRAWS = 5000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(record):
    x = np.array(record["games"], dtype=float)
    require(x.shape == (125, 8) and np.isfinite(x).all(), "game layout")
    require((x[:, 0] > 0).all() and (x[:, 1] >= 0).all() and
            (x[:, 1] <= x[:, 0]).all() and (np.floor(x[:, :2]) == x[:, :2]).all(),
            "event counts")
    require((x[:, 5] * x[:, 0] >= x[:, 4] ** 2 - 1e-7).all(), "moments")
    failures = int(x[:, 0].sum())
    successes = record["n_success"]
    require((failures, successes) == (4666, 292), "population")
    win = record["strict_auc_wins"]
    tie = record["auc_ties"]
    require(0 <= win <= win + tie <= failures * successes, "AUROC pair counts")
    masses = record["middle_masses"]
    require(len(masses) == 2 and 0 <= masses[0] <= masses[1] <= 1, "median inputs")
    require(0 <= record["yes_failure"] <= failures and
            0 <= record["yes_success"] <= successes, "Yes counts")
    neutral = dict(auroc=(win + 0.5 * tie) / (failures * successes),
                   yes_failure=record["yes_failure"] / failures,
                   yes_success=record["yes_success"] / successes,
                   median_mass=sum(masses) / 2)
    passes = (neutral["auroc"] >= 0.70 and neutral["yes_failure"] <= 0.95 and
              neutral["yes_success"] >= 0.05 and neutral["median_mass"] >= 0.50)

    g = len(x)
    w = np.random.default_rng(SEED).multinomial(g, np.full(g, 1 / g), size=DRAWS)
    # Retain the observed sample in the first row. Keep game multiplicities across arms.
    n, positive, da, db, b, b2, qa, qb = np.vstack([x.sum(axis=0), w @ x]).T
    sd = np.sqrt((b2 - b * b / n) / (n - 1))
    require(np.all(sd > 0), "undefined standardization")
    measures = {}
    for key, v in (("share", positive / n), ("reply", (da - db) / n / sd),
                   ("reply_matching_minus_neutral", da / n),
                   ("reply_other_minus_neutral", db / n),
                   ("question_matching_minus_neutral", qa / n),
                   ("question_other_minus_neutral", qb / n)):
        measures[key] = dict(estimate=round(float(v[0]), 10),
                             ci=np.quantile(v[1:], [0.025, 0.975]).round(10).tolist())
    return dict(neutral=neutral, retrospective_pass=passes, measures=measures)


def main():
    records = json.loads((ROOT / "aggregates.json").read_text())
    require(set(records) == {"qwen3-4b", "qwen3-14b"}, "model coverage")
    models = {k: replay(v) for k, v in records.items()}
    for model, targets in [("qwen3-4b", [0.49, 0.69]), ("qwen3-14b", [0.70, 0.56])]:
        result = models[model]
        require(result["retrospective_pass"], model)
        require([round(result["measures"][k]["estimate"], 2)
                 for k in ("share", "reply")] == targets, "point estimate")
    out = dict(draws=DRAWS, seed=SEED, models=models)
    (ROOT / "metrics.json").write_text(json.dumps(out, indent=2, sort_keys=True,
                                                  allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
