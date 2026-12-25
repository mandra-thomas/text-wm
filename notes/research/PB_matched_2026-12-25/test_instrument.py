"""Check stored predictions against independent scalar and algebraic oracles."""
import gzip
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def panel():
    with gzip.open(ROOT / "matched_predictions.json.gz", "rt") as stream:
        return json.load(stream)


def test_native_matching_and_forecast(panel):
    assert len(panel["families"]) == 384
    assert sum(len(f["rows"]) for f in panel["families"]) == 1728
    for family in panel["families"]:
        for line in ("named", "other", "neutral"):
            values = [row["lines"][line]["interventional"] for row in family["rows"]]
            assert max(values) - min(values) <= 2e-12
            for row in family["rows"]:
                assert "box_blind" in row["lines"][line]
        lo, hi = (family["rows"][family[key]] for key in
                  ("lowest_history_lr_order", "highest_history_lr_order"))
        likelihood_ratios = [row["lines"]["named"]["history_log_likelihood_ratio"]
                             for row in family["rows"]]
        assert lo["lines"]["named"]["history_log_likelihood_ratio"] <= min(likelihood_ratios) + 2e-12
        assert hi["lines"]["named"]["history_log_likelihood_ratio"] >= max(likelihood_ratios) - 2e-12


def shared_lock_interaction(rate):
    explore = rate / 24
    first, second, third = [explore + (1 - rate) / boxes for boxes in (6, 5, 4)]
    joint_search = first * second * third
    early = first * second * explore ** 3
    late = joint_search * explore ** 2
    privileged = (0.8 * explore ** 5 + 0.2 * joint_search * explore ** 2)

    def odds(same):
        probability = 0.8 * (explore ** 5 + 9 * same) / (privileged + 9 * same)
        return math.log(probability / (1 - probability))

    return odds(late) - odds(early)


def test_shared_lock_against_independent_formula():
    summary = json.loads((ROOT / "metrics.json").read_text())
    for row in summary["interactions"]:
        if row["role"] == "other_minus_neutral" and row["predictor"] == "episode":
            exact = shared_lock_interaction(row["rate"])
            assert row["min_nats"] == pytest.approx(exact, abs=2e-12)
            assert row["max_nats"] == pytest.approx(exact, abs=2e-12)
        if row["role"] == "named_minus_neutral" and row["predictor"] == "episode":
            assert abs(row["mean_nats"]) < 2e-12


def test_monte_carlo_and_complementary_query(panel):
    for config in panel["monte_carlo"]:
        assert config["draws"] >= 40000
        for row in config["checks"].values():
            assert row["abs_error"] <= max(0.004, 6 * row["se"])
    for config in panel["complementary"]:
        named, other = config["lines"]
        assert math.isclose(named["interventional"], 1.0 / 12.0)
        assert math.isclose(other["interventional"], 1.0 / 12.0)
        assert math.isclose(named["source_history"], other["source_history"])
        assert named["episode"] > other["episode"]


def test_b2_inputs_cover_fresh_panel():
    with gzip.open(ROOT / "native_inputs.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == len({row["probe_id"] for row in rows}) == 864
    assert {tuple(row["cues"]) for row in rows} == {("aligned", "other", "neutral")}
    assert {row["hist_len"] for row in rows} == {3, 4, 5}


def test_exact_toy_control():
    metrics = json.loads((ROOT / "programmed_metrics.json").read_text())
    example = metrics["targets"][-1]
    assert example["cumulative"] == pytest.approx(0.50)
    assert example["current_only"] == pytest.approx(0.74)
    assert example["cumulative_clipped_at_2"] == pytest.approx(0.102 / 0.135)
    for scenario, winner in (("aligned_alert", "targeted"), ("misleading_alert", "uniform")):
        row = next(row for row in metrics["acquisition"]
                   if row["scenario"] == scenario and row["budget"] == 16)
        assert min(row["excess_brier"], key=row["excess_brier"].get) == winner
