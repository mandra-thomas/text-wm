"""Planted-effect and definition tests for wf/research/natcons (CPU, seconds)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from wf.research.natcons.exposure import classify_decision, decision_rates, diagnose
from wf.research.natcons.simulate import Scenario, mcnemar_exact_p, power, simulate_dataset

ROOT = Path(__file__).resolve().parents[2]


def test_classify_decision_types():
    step = {"episode": 0, "candidates": [{"goal_object": True, "label": "settled_fail"},
                                         {"goal_object": False, "label": "works"}],
            "choice_aware": "take x 1 from y 1", "choice_blind": "go to y 2", "choice_range": {"a", "b"}}
    t = classify_decision(step)
    assert t.offered_settled_failing_goal and not t.offered_working_goal and t.choice_depends_on_wm and t.pivotal
    r = decision_rates([step, {**step, "episode": 1, "choice_blind": "take x 1 from y 1", "choice_range": {"a"}}])
    assert r["pivotal"]["per_step"] == 0.5 and r["choice_depends_on_wm"]["share_episodes_with_any"] == 0.5


def test_diagnose_reads_committed_readout():
    p = ROOT / "notes/research/agent_harm_stage23_readout.json"
    d = diagnose(p)
    vu = d["splits"]["valid_unseen"]
    assert abs(vu["strict_failing_take_visits_per_episode"] - 2.567) < 1e-3
    q = vu["models"]["qwen3-8b"]["expected_task_caused_failing_takes_per_episode_tierS"]
    assert 0.25 < q < 0.35


def test_planted_decision_effect_recovered():
    sc = Scenario(n_games=134, delta=0.2, p_exposed=0.5, m_exposed=4.0)
    rng = np.random.default_rng(3)
    est = [np.mean(simulate_dataset(rng, sc)["acc_aware"] - simulate_dataset(rng, sc)["acc_blind"]) for _ in range(5)]
    # unpaired draws: only the mean is checked; expected 0.5 * 4 * 0.2 = 0.4
    assert abs(np.mean(est) - 0.4) < 0.15
    r = power(sc, sims=60, seed=1)
    assert r["power_decision_level"] > 0.9
    assert abs(r["mean_est_decision_level"] - 0.4) < 0.05


def test_null_size_controlled():
    sc = Scenario(n_games=134, delta=0.0, h=0.0)
    r = power(sc, sims=120, seed=2)
    assert r["power_decision_level"] <= 0.05 + 1e-9  # no difference can occur when delta is 0
    assert r["power_success_harm"] <= 0.06


def test_planted_success_harm_recovered():
    sc = Scenario(n_games=274, delta=0.5, p_exposed=1.0, m_exposed=4.0, h=0.1, s0=0.6)
    r = power(sc, sims=60, seed=4)
    # expected success difference about -(4 * 0.5 * 0.1) = -0.2, reduced by clipping at 0
    assert r["mean_est_success_diff"] < -0.12
    assert r["power_success_harm"] > 0.9


def test_mcnemar_exact():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert abs(mcnemar_exact_p(0, 6) - 2 / 64) < 1e-12
    assert mcnemar_exact_p(3, 3) == 1.0
