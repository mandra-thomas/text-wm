"""Exact finite examples for weighting, acquisition and evaluation targets."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path


def binary(probability, value):
    return probability if value else 1.0 - probability


def outcome_probability(states):
    return sum(mass * success for mass, success, *_ in states) / sum(
        mass for mass, *_ in states)


def expected_log_loss(target, prediction):
    return -target * math.log(prediction) - (1 - target) * math.log1p(-prediction)


def two_step_paths(history_action, query):
    """Hidden state stays fixed, first observation is constant, final reply is Bernoulli."""
    for state in (0, 1):
        chosen = 0.1 + 0.8 * state
        previous = binary(chosen, history_action)
        current = binary(chosen, query)
        yield (0.5 * previous * current, 0.2 + 0.6 * state,
               0.5 / current, 0.25 / (previous * current))


def targets():
    rows = []
    for history_action, query in itertools.product((0, 1), repeat=2):
        paths = list(two_step_paths(history_action, query))
        raw = outcome_probability(paths)
        current = outcome_probability([(mass * weight, success) for mass, success, weight, _ in paths])
        cumulative = outcome_probability([(mass * weight, success) for mass, success, _, weight in paths])
        clipped = outcome_probability([(mass * min(weight, 2), success) for mass, success, _, weight in paths])
        total_mass = sum(row[0] for row in paths)
        ess = sum(mass * weight for mass, _, _, weight in paths) ** 2 / (
            total_mass * sum(mass * weight ** 2 for mass, _, _, weight in paths))
        rows.append({"history_action": history_action, "query": query,
                     "logged": raw, "current_only": current, "cumulative": cumulative,
                     "cumulative_clipped_at_2": clipped, "conditional_ess_fraction": ess,
                     "excess_logged_if_interventional": expected_log_loss(raw, cumulative)
                     - expected_log_loss(raw, raw),
                     "excess_interventional_if_logged": expected_log_loss(cumulative, raw)
                     - expected_log_loss(cumulative, cumulative)})
    assert all(math.isclose(r["cumulative"], 0.5) for r in rows)
    assert math.isclose(rows[-1]["current_only"], 0.74)
    assert math.isclose(rows[-1]["cumulative_clipped_at_2"], 0.102 / 0.135)
    return rows


def nonidentification():
    """A causal action model matches the confounded model's positive data law."""
    confounded = [[sum(0.5 * binary(0.1 + 0.8 * z, a) * binary(0.2 + 0.6 * z, y)
                       for z in (0, 1)) for y in (0, 1)] for a in (0, 1)]
    causal = [[0.5 * binary(0.26 + 0.48 * a, y) for y in (0, 1)] for a in (0, 1)]
    assert all(math.isclose(c, d) for u, v in zip(confounded, causal, strict=True)
               for c, d in zip(u, v, strict=True))
    return {"observable_joint": confounded, "causal_action_interventional": [0.26, 0.74],
            "hidden_confounder_interventional": [0.5, 0.5]}


def expected_brier_excess(target, prior_mean, prior_count, count):
    """Risk of the posterior-mean estimator from independent randomized labels."""
    bias = prior_count * (prior_mean - target) / (prior_count + count)
    variance = count * target * (1 - target) / (prior_count + count) ** 2
    return bias ** 2 + variance


def intervention_allocation():
    """Equal-cost balanced acquisition vs a predeclared high-risk priority."""
    # Both strata occur equally often during evaluation. The score flags one stratum.
    observational_means = (0.74, 0.50)
    patterns = {"aligned_alert": (0.50, 0.50), "misleading_alert": (0.74, 0.26)}
    prior_count = 8
    results = []
    for scenario, true in patterns.items():
        for budget in (0, 4, 8, 16, 32, 64):
            allocations = {"uniform": (budget // 2, budget // 2), "targeted": (budget, 0)}
            risks = {name: sum(expected_brier_excess(q, p, prior_count, n)
                               for q, p, n in zip(true, observational_means, allocation, strict=True)) / 2
                     for name, allocation in allocations.items()}
            results.append({"scenario": scenario, "budget": budget, "excess_brier": risks})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as file:
        json.dump({"targets": targets(), "nonidentification": nonidentification(),
                   "acquisition": intervention_allocation()}, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
