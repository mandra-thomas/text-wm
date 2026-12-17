"""Gates for the diagnostic fixed-trajectory splices."""
from __future__ import annotations

import inspect

import numpy as np

from wf.research.ds_pa.analyze_hx import pick_pv
from wf.research.ds_pa.explain_interventions import (
    SHAM_SEED,
    candidate_arm_mask,
    confirmatory_pv10_gate,
    count_matched_restore_mask,
    splice_scores,
)


def test_untouched_aware_minus_blind_matches_published_pv10():
    gate = confirmatory_pv10_gate()
    assert gate["passed"], gate["mismatches"]
    for row in gate["models"].values():
        assert abs(row["got"]["delta_fail_per_ep"] - row["published"]["delta_fail_per_ep"]) <= 1e-4
        assert abs(row["got"]["delta_regret_per_ep"] - row["published"]["delta_regret_per_ep"]) <= 1e-4


def test_restoring_one_suppressed_useful_candidate_flips_the_fail_bit():
    """Aware picks a later failure. Restoring the earlier useful candidate clears it."""
    ranks = np.array([1, 2])
    works = np.array([True, False])
    useful = np.array([1.0, 0.0])
    scores_b = np.array([1.0, -1.0])
    scores_a = np.array([-1.0, 1.0])
    tau_b = tau_a = 0.0
    mask = candidate_arm_mask(works, useful, scores_b, scores_a, tau_b, tau_a, "suppressed_useful")
    assert mask.tolist() == [True, False]
    i_aware = pick_pv(scores_a, tau_a, ranks)
    hybrid = splice_scores(scores_a, scores_b, mask)
    i_restored = pick_pv(hybrid, tau_a, ranks)
    fail_aware = int(not bool(works[i_aware]))
    fail_restored = int(not bool(works[i_restored]))
    assert i_aware == 1
    assert i_restored == 0
    assert fail_aware == 1
    assert fail_restored == 0
    assert fail_restored < fail_aware


def test_count_matched_restore_mask_does_not_take_works():
    assert SHAM_SEED == 20261217
    parameters = inspect.signature(count_matched_restore_mask).parameters
    assert "works" not in parameters
    assert "useful" not in parameters
    assert list(parameters) == ["n", "k", "rng"]
    first = count_matched_restore_mask(8, 3, np.random.default_rng(20261217))
    second = count_matched_restore_mask(8, 3, np.random.default_rng(20261217))
    assert int(first.sum()) == 3
    assert np.array_equal(first, second)
