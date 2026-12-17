"""Synthetic checks for the HX decision rules. No archived scores."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wf.research.ds_pa.analyze_hx import (
    LOCKED_DEPDAG_CLASS,
    classify_change,
    interaction_regret,
    margin_to_tau_class,
    random_restore_mask,
    state_decision_regret,
)

ROOT = Path(__file__).resolve().parents[1]


def test_restore_failures_changes_pv10_pick_and_sham_count_does_not():
    # State 0: aware's first accepted action is a failure; restoring blind on failures
    # moves the pick to the working action. State 1: aware accepts nobody and falls back.
    s0_b = np.array([-1.0, -1.0, 1.0])
    s0_a = np.array([1.0, 0.5, 0.2])
    works = np.array([False, False, True])
    regret = np.array([3.0, 1.0, 0.0])
    ranks = np.array([1, 2, 3])
    rb, ra, rh, ib, ia, ih = state_decision_regret(s0_b, s0_a, works, regret, ranks, 0.0, 0.0, mask=None)
    assert ib == 2 and ia == 0
    assert classify_change("pv10", ib, ia, works, s0_b, s0_a, ranks, 0.0, 0.0) == "inflation"
    fail_mask = ~works
    _, _, rh_f, _, _, ih_f = state_decision_regret(s0_b, s0_a, works, regret, ranks, 0.0, 0.0, mask=fail_mask)
    assert ih_f != ia
    assert ih_f == 2
    assert rh_f == 0.0

    s1_b = np.array([-1.0, 1.0])
    s1_a = np.array([-1.0, -0.5])
    w1 = np.array([False, True])
    r1 = np.array([2.0, 0.0])
    k1 = np.array([1, 2])
    rb1, ra1, _, ib1, ia1, _ = state_decision_regret(s1_b, s1_a, w1, r1, k1, 0.0, 0.0)
    assert ib1 == 1 and ia1 == 0
    assert classify_change("pv10", ib1, ia1, w1, s1_b, s1_a, k1, 0.0, 0.0) == "fallback"
    assert ra == 3.0 and rb == 0.0


def test_count_matched_sham_does_not_use_the_label():
    works = np.array([False, True, False, True, False])
    k = int((~works).sum())
    flipped = ~works
    assert int((~flipped).sum()) != k
    rng_a = np.random.default_rng([20261217, 0])
    rng_b = np.random.default_rng([20261217, 0])
    mask_from_fail_count = random_restore_mask(len(works), k, rng_a)
    mask_same_count = random_restore_mask(len(works), k, rng_b)
    assert np.array_equal(mask_from_fail_count, mask_same_count)
    assert not np.array_equal(mask_from_fail_count, ~works)
    assert "works" not in random_restore_mask.__code__.co_varnames


def test_two_category_restores_are_not_assumed_to_add():
    scores_b = np.array([-1.0, -1.0, 1.0])
    scores_a = np.array([1.0, 0.5, 0.2])
    works = np.array([False, False, True])
    regret = np.array([3.0, 1.0, 0.0])
    ranks = np.array([1, 2, 3])
    cat_a = np.array([True, False, False])
    cat_b = np.array([False, True, False])
    rows = []
    for mask in (None, cat_a, cat_b, cat_a | cat_b):
        rows.append(state_decision_regret(scores_b, scores_a, works, regret, ranks, 0.0, 0.0, mask=mask)[:3])
    r_blind, r_aware, _ = rows[0]
    r_a = rows[1][2]
    r_b = rows[2][2]
    r_union = rows[3][2]
    assert r_aware == 3.0 and r_a == 1.0 and r_b == 3.0 and r_union == 0.0
    additive_prediction = r_a + r_b - r_aware
    assert r_union != additive_prediction
    assert interaction_regret(r_aware, r_a, r_b, r_union) == 1.0
    assert interaction_regret(r_aware, r_a, r_b, r_union) == interaction_regret(
        (r_aware + r_aware) / 2, (r_a + r_a) / 2, (r_b + r_b) / 2, (r_union + r_union) / 2
    )
    assert r_blind == 0.0


def test_locked_dev_rule_is_unchanged():
    feats = json.loads((ROOT / "notes/research/DS/hx/dev_features.json").read_text())
    for model, expected in LOCKED_DEPDAG_CLASS.items():
        block = feats["models"][model]
        got = margin_to_tau_class(
            block["within_state_margin_blind"],
            block["within_state_margin_aware"],
            block["frac_within_0.5nat_of_tau"]["aware"]["failing"],
            block["frac_within_0.5nat_of_tau"]["aware"]["useful"],
        )
        assert got == expected
