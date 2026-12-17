"""Identity and published-point-estimate checks for the closed-loop decomposition."""
from __future__ import annotations

from wf.research.ds_pa.explain_closedloop import (
    GATE_ATOL,
    PUBLISHED_DSCL_STEPS_AB,
    PUBLISHED_LLM_AB,
    confirmatory_gate_numbers,
    kitagawa,
    summarize_episode,
)


def _step(ok, fb, cands, chosen, feas, acc, action):
    scores = {} if acc is None else {"acc": acc}
    return {
        "t": 0,
        "ok": ok,
        "fb": fb,
        "cands": cands,
        "chosen_idx": chosen,
        "feas": feas,
        "scores": scores,
        "action": action,
    }


def _llm_fixture() -> dict:
    """Four steps: infeasible-accepted fail, fallback success, singleton fail, feasible-accepted success."""
    return {
        "game_id": "fix",
        "cond": "aware",
        "depth": 2,
        "obs_mode": "explicit",
        "won": True,
        "censored": False,
        "goal_item": "goal",
        "steps_used": 4,
        "n_fails": 2,
        "n_unnecessary_actions": 1,
        "opt_steps": 1,
        "n_decision_steps": 4,
        "n_all_rejected_fallback": 1,
        "n_premature_goal_craft": 0,
        "n_feas_acc": 1,
        "n_infeas_acc": 1,
        "n_feas_tot": 3,
        "n_infeas_tot": 3,
        "n_errors_followed_by_ok": 2,
        "n_useful_rejected": 0,
        "proposer": "llm",
        "trace": [
            _step(False, False, ["gather a", "craft z"], 1, [True, False], [False, True], "craft z"),
            _step(True, True, ["gather a", "craft z"], 0, [True, False], [False, False], "gather a"),
            _step(False, False, ["craft z"], 0, [False], None, "craft z"),
            _step(True, False, ["gather a", "craft z"], 0, [True, False], [True, False], "gather a"),
        ],
    }


def _topdown_fixture() -> dict:
    """Won topdown episode with the unnecessary counter omitted. steps = fails + opt."""
    return {
        "game_id": "fix-td",
        "cond": "blind",
        "depth": 2,
        "obs_mode": "explicit",
        "won": True,
        "censored": False,
        "goal_item": "goal",
        "steps_used": 3,
        "n_fails": 1,
        "opt_steps": 2,
        "n_all_rejected_fallback": 0,
        "n_premature_goal_craft": 0,
        "n_feas_acc": 2,
        "n_infeas_acc": 1,
        "n_feas_tot": 3,
        "n_infeas_tot": 3,
        "n_useful_rejected": 0,
        "trace": [
            _step(False, False, ["gather a", "craft z"], 1, [True, False], [False, True], "craft z"),
            _step(True, False, ["gather a", "craft z"], 0, [True, False], [True, False], "gather a"),
            _step(True, False, ["craft goal", "craft z"], 0, [True, False], [True, False], "craft goal"),
        ],
    }


def _max_residual(row: dict, regime: str) -> int:
    _rec, residuals = summarize_episode(row, regime)
    return max(abs(int(v)) for v in residuals.values())


def test_kitagawa_orders_sum_to_the_count_gap():
    raw = kitagawa(4.0, 2.0, 10.0, 8.0)
    assert abs(raw["blind_base_volume"] + raw["blind_base_rate"] - 2.0) < 1e-12
    assert abs(raw["aware_base_volume"] + raw["aware_base_rate"] - 2.0) < 1e-12


def test_identity_residual_zero_on_fixture():
    llm = _llm_fixture()
    rec, residuals = summarize_episode(llm, "llm")
    assert _max_residual(llm, "llm") == 0
    assert sum(rec[f"step_{k}"] for k in (
        "fallback", "feasible_accepted", "infeasible_accepted", "singleton", "unthresholded"
    )) == rec["steps_used"]
    assert rec["n_progress"] == 1
    assert rec["steps_used"] == rec["n_fails"] + llm["n_unnecessary_actions"] + rec["n_progress"]
    assert _max_residual(_topdown_fixture(), "topdown_chain") == 0


def test_broken_trace_has_nonzero_residual():
    row = _llm_fixture()
    row["trace"].pop()
    assert _max_residual(row, "llm") != 0


def test_confirmatory_logs_identity_and_published_deltas():
    got = confirmatory_gate_numbers()
    assert got["max_abs_residual"] == 0
    assert got["development_max_abs_residual"] == 0
    assert got["singleton_steps_primary_qwen"] > 0
    assert got["qwen_primary_steps"] > got["qwen_primary_four_kinds"]
    for model, target in PUBLISHED_DSCL_STEPS_AB.items():
        exact = got["dscl"][model]["steps_aware_minus_blind"]
        assert abs(exact - target) < GATE_ATOL
        assert got["dscl"][model]["n"] == 180
        assert got["dscl"][model]["censored"]["aware"] == 0
    llm = got["llm"]
    assert llm["n"] == 120
    assert llm["censored"]["aware"] > 0
    assert abs(llm["steps_used"] - PUBLISHED_LLM_AB["steps_used"]) < GATE_ATOL
    assert abs(llm["n_fails"] - PUBLISHED_LLM_AB["n_fails"]) < GATE_ATOL
    assert abs(llm["n_unnecessary_actions"] - PUBLISHED_LLM_AB["n_unnecessary_actions"]) < GATE_ATOL
