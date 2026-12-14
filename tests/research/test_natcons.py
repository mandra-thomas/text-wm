"""Planted-effect and definition tests for wf/research/natcons (CPU, seconds)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from wf.research.natcons.exposure import classify_decision, decision_rates, diagnose, pivotal_exposure
from wf.research.natcons.simulate import Scenario, mcnemar_exact_p, power, signflip_p, simulate_dataset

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
    assert r["power_decision_level"] <= 0.05 + 1e-9  # trivially: no difference can occur when delta is 0
    assert r["power_success_two_sided"] <= 0.06


def test_signflip_size_with_symmetric_differences():
    """Real size check (review finding 17): symmetric non-zero per-game differences under the null."""
    rng = np.random.default_rng(7)
    rej = 0
    for _ in range(300):
        diff = rng.choice((-2.0, -1.0, 0.0, 1.0, 2.0), size=134, p=(0.1, 0.2, 0.4, 0.2, 0.1))
        rej += signflip_p(diff, rng, 499) < 0.05
    assert 0.02 <= rej / 300 <= 0.08


def test_independent_coupling_lowers_power():
    base = Scenario(n_games=134, delta=0.015)
    mono = power(base, sims=80, seed=5)["power_decision_level"]
    ind = power(replace(base, coupling="independent"), sims=80, seed=5)["power_decision_level"]
    assert ind < mono


def test_pivotal_exposure_counts_only_decision_changing_settled_failures():
    sf = {"goal_object": True, "label": "settled_fail"}
    wk = {"goal_object": True, "label": "works"}
    # greedy proposal is the settled failure and a later working candidate is accepted: accepting the failure executes
    # it (index 0), rejecting it executes the working candidate (index 1), so it is pivotal
    assert pivotal_exposure({"candidates": [{**sf, "blind_accept": False}, {**wk, "blind_accept": True}]}) == 1
    # greedy failure and nothing else accepted: rejected -> fallback executes it anyway; not pivotal
    assert pivotal_exposure({"candidates": [{**sf, "blind_accept": False}, {**wk, "blind_accept": False}]}) == 0
    # a lower-ranked failure behind an accepted candidate never matters
    assert pivotal_exposure({"candidates": [{**wk, "blind_accept": True}, {**sf, "blind_accept": False}]}) == 0
    # a lower-ranked failure with everything above rejected is pivotal
    assert pivotal_exposure({"candidates": [{**wk, "blind_accept": False}, {**sf, "blind_accept": False}]}) == 1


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
