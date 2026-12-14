"""Planted-effect, size and bookkeeping tests for the policy-structure simulation and the costing (CPU, seconds)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from wf.research.natcons.cost import RATES, plans
from wf.research.natcons.policy_sim import (ANCHORS, PolicyScenario, evaluate, margin_from_cost, read_p1,
                                            scale_exposure, simulate, stress_scenario)


def test_anchor_arithmetic_matches_optionc_check():
    # expected pivotal failing goal-object proposals per episode and the implied decision change at Option C's shift
    sc = PolicyScenario()
    e = sc.pi_f * sc.mu_f * sc.rho
    assert abs(e - (264 / 402) * ANCHORS["rho_override_share_blind"][0]) < 1e-9
    assert 0.33 < e < 0.36
    assert 0.08 < e * ANCHORS["accept_failing_goal_shift_logodds0"][0] < 0.11
    assert all(isinstance(s, str) and s for _, s in ANCHORS.values())


def test_planted_decision_effect_recovered():
    sc = PolicyScenario(n_games=300, pi_f=1.0, mu_f=4.0, rho=0.5, p_b=0.1, delta=0.3)
    r = evaluate(sc, sims=40, seed=1)
    assert abs(r["mean_p1_estimate"] - 4.0 * 0.5 * 0.3) < 0.05
    assert r["p1_power_reject"] > 0.95


def test_null_size_independent_coupling():
    sc = PolicyScenario(n_games=200, pi_f=0.6, mu_f=4.0, delta=0.0, coupling="independent")
    r = evaluate(sc, sims=200, seed=2)
    assert abs(r["mean_p1_estimate"]) < 0.02
    assert r["p1_power_reject"] <= 0.09  # nominal 0.05, Monte Carlo SE about 0.015


def test_planted_success_cost_recovered():
    sc = PolicyScenario(n_games=400, pi_f=1.0, mu_f=6.0, rho=1.0, p_b=0.0, delta=0.5, h=0.08, pi_w=0.0,
                        coupling="monotone", kappa=0.0, s0=0.6)
    r = evaluate(sc, sims=40, seed=3)
    assert r["mean_success_diff_points"] < -8.0
    assert r["p2_readings"].get("cost", 0) > 0.9


def test_benefit_channel_has_opposite_sign():
    base = PolicyScenario(n_games=300, pi_f=0.0, pi_w=1.0, mu_w=6.0, rho=1.0, r_b=0.5, delta_w=-0.4, h=0.08,
                          kappa=0.0, s0=0.5)
    r = evaluate(base, sims=30, seed=4)
    assert r["mean_success_diff_points"] > 5.0


def test_scale_exposure_and_feasibility():
    base = PolicyScenario()
    for e in (0.1, 0.35, 2.0, 8.0):
        sc = scale_exposure(base, e)
        assert sc is not None and abs(sc.pi_f * sc.mu_f * sc.rho - e) < 1e-9 and sc.mu_f >= 1.0
    assert scale_exposure(base, 25.0) is None  # more failing proposals than steps in the budget


def test_stress_every_insertion_pivotal():
    sc = stress_scenario(PolicyScenario(n_games=100), insertions_per_episode=5.7, share_games=111 / 134)
    assert sc.rho == 1.0 and sc.pi_w == 0.0
    d = simulate(np.random.default_rng(5), sc)
    assert abs(d["pivotal_failing"].mean() - 5.7) < 1.0


def test_margin_and_readings():
    assert margin_from_cost(2.0, 5.0) == 0.4
    small = np.r_[np.zeros(190), np.ones(10) * 0.5]
    assert read_p1(small, 0.01, 0.4) == "increase_within_margin"
    assert read_p1(np.zeros(50), 1.0, 0.4) == "within_margin"
    wide = np.r_[np.full(10, 5.0), np.full(10, -5.0)]
    assert read_p1(wide, 0.9, 0.4) == "not_determined"


def test_costing_reads_sources_and_orders_plans():
    p = plans()
    assert all("source" in v for v in RATES.values())
    assert p["minimal_p1_only"]["total"]["central"] < p["minimal"]["total"]["central"] < p["full"]["total"]["central"]
    assert p["minimal"]["total"]["central"] <= p["minimal"]["total"]["cap"]


def test_optionc_rates():
    from wf.research.natcons.exposure import optionc_rates

    r = optionc_rates()
    assert abs(r["failing_goal_proposals_per_episode"] - 264 / 402) < 1e-12
    assert 0.025 < r["failing_goal_proposals_per_step"] < 0.035
    assert 0.33 < r["pivotal_failing_goal_proposals_per_episode"] < 0.36
