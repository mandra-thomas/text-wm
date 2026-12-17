"""Gates for the decision-level explanatory analysis."""
from __future__ import annotations

import numpy as np

from wf.research.ds_pa.explain_decision import (
    CLASSES,
    QWEN_PV10_EXPECTED,
    chosen_pair_margin_change,
    class_severity,
    depdag_reproduction_gate,
    mean_margin_change,
    qwen35_pv10_class_counts,
)


def test_reproduction_gate_matches_published_depdag():
    gate = depdag_reproduction_gate()
    assert gate["passed"], gate["mismatches"]
    assert gate["n_ok"] == 40


def test_class_sum_identity():
    labels = np.array(["fallback", "inflation", "unchanged", "suppression", "other", "inflation"])
    fail = np.array([1.0, 1.0, 0.0, -1.0, 0.5, 1.0])
    regret = np.array([2.0, -1.0, 0.0, 0.25, 0.0, 0.5])
    got = class_severity(labels, fail, regret, n_games=4, use_regret=True)
    assert abs(got["identity"]["fail_sum_residual"]) < 1e-12
    assert abs(got["identity"]["regret_sum_residual"]) < 1e-12
    assert abs(sum(got["classes"][name]["contribution_fail_per_ep"] for name in CLASSES) - fail.sum() / 4) < 1e-12
    assert abs(sum(got["classes"][name]["sum_regret_gap"] for name in CLASSES) - regret.sum()) < 1e-12
    inflation = got["classes"]["inflation"]
    assert inflation["n"] == 2
    assert inflation["mean_fail_gap"] == inflation["sum_fail_gap"] / inflation["n"]
    assert got["net"]["contribution_fail_per_ep"] == fail.sum() / 4


def test_qwen35_pv10_class_counts_match_frozen_table():
    gate = qwen35_pv10_class_counts()
    assert gate["passed"], gate["mismatches"]
    assert gate["got"]["n_changed"] == QWEN_PV10_EXPECTED["n_changed"]
    assert gate["got"]["fail_harm"] == 129
    assert gate["got"]["fail_benefit"] == 53
    assert gate["got"]["class_fail_harm"]["fallback"] == 68
    assert gate["got"]["class_fail_benefit"]["other"] == 53


def test_margin_definitions_are_aware_minus_blind_contrasts():
    works = np.array([True, True, False, False])
    blind = np.array([1.0, 1.0, 0.0, 0.0])
    aware = np.array([1.0, 0.0, 1.0, 0.0])
    assert mean_margin_change(blind, aware, works) == -1.0
    assert chosen_pair_margin_change(blind, aware, 0, 2) == -1.0
    assert mean_margin_change(blind, aware, np.ones(4, dtype=bool)) is None
    assert chosen_pair_margin_change(np.array([np.nan, 1.0]), np.array([0.0, 1.0]), 0, 1) is None
