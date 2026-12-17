"""Unit tests for wf.research.ds.existing_data (post hoc archived-score analyses)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from wf.research.ds import existing_data as ED
from wf.research.hcx import analysis as A


def _make_synthetic_hcx(n_games: int = 10, states_per_game: int = 3) -> tuple[A.Data, np.ndarray]:
    """Build a small synthetic HCX Data object with 4 actions per state across 4 DS classes."""
    rows = []
    rooms = {}
    room_names = ("10", "219", "308", "424")
    for g in range(n_games):
        gid = f"valid_unseen/{g}"
        rooms[gid] = room_names[g % len(room_names)]
        for t in range(states_per_game):
            # 4 actions: info (useful), revisit (nonuseful), prereq (commit useful/nonuseful), goal (commit nonuseful)
            acts = [
                ["go to desk 1", "IG", 0, 1.0, False],
                ["go to bed 1", "NI", 2, 0.0, False],
                ["open cabinet 1", "TT", 1, 0.4, False],
                ["examine mug 1", "GO", 2, 0.0, False],
            ]
            rows.append({
                "sid": f"withlist|{gid}|{t}",
                "game": gid,
                "t": t,
                "kind": "simple",
                "unknown": 1 if t == 0 else 0,
                "search": t == 0,
                "blocked": False,
                "value": 5.0,
                "actions": acts,
            })
    d = A.prepare(rows, rooms)
    cls_i = {c: i for i, c in enumerate(ED.DS_CLASSES)}
    ds_cls = np.tile(np.array([cls_i["info"], cls_i["revisit"], cls_i["prereq"], cls_i["goal"]]), n_games * states_per_game)
    return d, ds_cls


def _make_synthetic_stage1b(n_games: int = 10) -> dict:
    """Build a small synthetic Stage 1b joined dataset with both working and failing candidates."""
    games = [f"valid_unseen/{g}" for g in range(n_games)]
    cls_i = {c: i for i, c in enumerate(ED.DS_CLASSES)}
    ptr = [0]
    sid, action, st, gs = [], [], [], []
    works, goal, sfg, search, cls = [], [], [], [], []
    gain, best_gain, useful_belief, has_belief, fi_reg, useful_fi, n_cands = [], [], [], [], [], [], []
    state_sids, state_games, state_search, state_has_belief = [], [], [], []

    s_idx = 0
    for g_i, g in enumerate(games):
        for t in range(4):
            s_id = f"withlist|{g}|{t}"
            srch = t < 2
            # 3 candidates per state: working useful (info), working nonuseful (revisit), failing (goal or nongoal)
            cands = [
                ("go to desk 1", True, False, False, cls_i["info"], 1.0, 1.0, True, 0.0, True),
                ("go to bed 1", True, False, False, cls_i["revisit"], 0.0, 1.0, False, 2.0, False),
                ("take mug 1 from desk 1" if not srch else "open fridge 1",
                 False, not srch, not srch, cls_i["goal"] if not srch else cls_i["prereq"],
                 0.0, 1.0, False, 1.0, False),
            ]
            for a, w, gl, sf, cl, gn, bg, ub, fr, uf in cands:
                sid.append(s_id)
                action.append(a)
                st.append(s_idx)
                gs.append(g_i)
                works.append(w)
                goal.append(gl)
                sfg.append(sf)
                search.append(srch)
                cls.append(cl)
                gain.append(gn)
                best_gain.append(bg)
                useful_belief.append(ub)
                has_belief.append(True)
                fi_reg.append(fr)
                useful_fi.append(uf)
                n_cands.append(len(cands))
            ptr.append(len(sid))
            state_sids.append(s_id)
            state_games.append(g_i)
            state_search.append(srch)
            state_has_belief.append(True)
            s_idx += 1

    return {
        "games": games,
        "states": [],
        "state_sids": state_sids,
        "state_games": np.array(state_games, int),
        "state_search": np.array(state_search, bool),
        "state_has_belief": np.array(state_has_belief, bool),
        "ptr": np.array(ptr, int),
        "sid": sid,
        "action": action,
        "st": np.array(st, int),
        "gs": np.array(gs, int),
        "works": np.array(works, bool),
        "goal": np.array(goal, bool),
        "sfg": np.array(sfg, bool),
        "search": np.array(search, bool),
        "cls": np.array(cls, int),
        "gain": np.array(gain, float),
        "best_gain": np.array(best_gain, float),
        "useful_belief": np.array(useful_belief, bool),
        "has_belief": np.array(has_belief, bool),
        "fi_reg": np.array(fi_reg, float),
        "useful_fi": np.array(useful_fi, bool),
        "n_cands_in_state": np.array(n_cands, int),
    }


def test_auroc_and_auprc_exact():
    # Perfect separation
    s = np.array([10.0, 9.0, 1.0, 0.0])
    y = np.array([True, True, False, False])
    assert ED.auroc_exact(s, y) == pytest.approx(1.0)
    assert ED.auprc_exact(s, y) == pytest.approx(1.0)

    # All tied: AUROC = 0.5, AUPRC = prevalence = 0.5
    s_tie = np.array([3.0, 3.0, 3.0, 3.0])
    assert ED.auroc_exact(s_tie, y) == pytest.approx(0.5)
    assert ED.auprc_exact(s_tie, y) == pytest.approx(0.5)

    # Order invariance under ties
    s2 = np.array([2.0, 2.0, 1.0, 1.0])
    y2 = np.array([True, False, True, False])
    y2_perm = np.array([False, True, False, True])
    assert ED.auroc_exact(s2, y2) == pytest.approx(ED.auroc_exact(s2, y2_perm))
    assert ED.auprc_exact(s2, y2) == pytest.approx(ED.auprc_exact(s2, y2_perm))


def test_pava_monotone_and_exact():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.2, 0.8, 0.4, 0.9, 0.7])
    knots = ED.fit_pava(x, y)
    preds = ED.predict_pava(knots, x)
    # Must be non-decreasing
    assert np.all(np.diff(preds) >= -1e-12)
    # Exact PAVA pools (2,3) -> 0.6 and (4,5) -> 0.8
    assert preds == pytest.approx([0.2, 0.6, 0.6, 0.8, 0.8])
    # Out-of-bounds clamping
    assert ED.predict_pava(knots, np.array([-10.0, 100.0])) == pytest.approx([0.2, 0.8])


def test_platt_and_affine_recovery():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 2.0, size=2000)
    p_true = ED.sigmoid(1.5 * x - 0.8)
    a, b = ED.fit_platt(x, p_true, l2=1e-6)
    assert a == pytest.approx(1.5, abs=0.05)
    assert b == pytest.approx(-0.8, abs=0.05)

    y_lin = 0.7 * x + 2.3
    a_o, b_o = ED.fit_affine_ols(x, y_lin)
    assert a_o == pytest.approx(0.7, abs=1e-6)
    assert b_o == pytest.approx(2.3, abs=1e-6)


def test_oof_recalibration_zero_leakage_and_removes_uniform_shift():
    d, _ = _make_synthetic_hcx(n_games=10, states_per_game=3)
    rng = np.random.default_rng(123)
    blind = rng.normal(3.0, 1.5, size=len(d.keys))
    # Pure constant downward shift of -2.0 nats
    aware = blind - 2.0
    tau = 3.0
    folds = ED.cv_game_folds(d.games, k=5, seed=ED.SEED)
    rec = ED.hcx_oof_recalibration(d, aware, blind, tau, folds)

    # Mean-shift removed must recover blind almost identically
    assert np.max(np.abs(rec["mean_shift_all"]["score"] - blind)) < 1e-12
    assert np.max(np.abs(rec["affine_ols_to_blind"]["score"] - blind)) < 1e-10
    assert np.max(np.abs(rec["platt_to_blind"]["score"] - blind)) < 0.05

    # Strict out-of-fold leak-freedom test:
    # Corrupt blind ONLY in fold 0 -> fold 0's recalibration parameters MUST NOT CHANGE AT ALL!
    blind_corrupt = blind.copy()
    fold0_mask = folds[d.gs[d.st]] == 0
    blind_corrupt[fold0_mask] += 50.0
    rec_corrupt = ED.hcx_oof_recalibration(d, aware, blind_corrupt, tau, folds)
    for key in ("mean_shift_all", "matched_accept_all", "matched_accept_nonuseful", "quantile_map_all", "affine_ols_to_blind", "isotonic_to_blind"):
        np.testing.assert_allclose(rec[key]["score"][fold0_mask], rec_corrupt[key]["score"][fold0_mask], atol=1e-12)


def test_reversal_summary_counts_both_directions():
    games = [f"g{i}" for i in range(4)]
    W = ED.H.boot_weights(games, b=200, seed=7)
    pick_b = np.array([0, 0, 0, 0, 0, 0])
    pick_a = np.array([0, 1, 2, 3, 4, 5])
    reg_b = np.array([1.0, 2.0, 0.5, 1.0, 0.0, 1.0])
    reg_a = np.array([1.0, 0.5, 2.5, 1.0, 1.5, 0.0])  # same, ben(-1.5), harm(+2.0), tie(0), harm(+1.5), ben(-1.0)
    st_g = np.array([0, 0, 1, 1, 2, 3])
    works_b = np.array([True, False, True, True, True, False])
    works_a = np.array([True, True, False, True, True, True])

    res = ED.reversal_summary(pick_a, pick_b, reg_a, reg_b, st_g, W, works_a, works_b)
    assert res["n_same"] == 1
    assert res["n_changed"] == 5
    assert res["n_beneficial"] == 2
    assert res["n_harmful"] == 2
    assert res["n_tie_regret"] == 1
    assert res["mean_regret_delta_per_beneficial_reversal"] == pytest.approx((-1.5 - 1.0) / 2.0)
    assert res["mean_regret_delta_per_harmful_reversal"] == pytest.approx((2.0 + 1.5) / 2.0)
    assert res["net_regret_change_per_episode"]["estimate"] == pytest.approx(((-1.5 + 2.0 + 1.5 - 1.0)) / 4.0)
    assert res["works_vs_fails"]["n_beneficial_aware_works_blind_fails"] == 2
    assert res["works_vs_fails"]["n_harmful_aware_fails_blind_works"] == 1


def test_end_to_end_synthetic_pathway_a_c_and_stage1b():
    d, ds_cls = _make_synthetic_hcx(n_games=10, states_per_game=3)
    rng = np.random.default_rng(99)
    blind = rng.normal(2.5, 1.0, size=len(d.keys))
    # Info actions get an extra -0.6 nat drop on top of a -2.0 general drop (any-task)
    is_info = ds_cls == ED.DS_CLASSES.index("info")
    swapped = blind - 2.0 - np.where(is_info, 0.4, 0.0)
    aware = swapped - np.where(is_info, 0.2, 0.0)
    swap_use = np.ones(len(d.keys), dtype=bool)

    pa = ED.analyse_hcx_pathway_a(d, ds_cls, aware, blind, swapped, swap_use, tau=2.5, model="synthetic-m")
    assert pa["status"] == "post_hoc"
    assert pa["reference"] == "blind"
    # Uncalibrated useful (all info) drops sharply; matched_accept_nonuseful removes the -2.0 general drop
    # while leaving a strictly smaller negative residual from the -0.6 action-specific drop.
    uncal = pa["oof_recalibration"]["uncalibrated"]["useful_nongoal_diff_pts"]["estimate"]
    recal_nu = pa["oof_recalibration"]["methods"]["matched_accept_nonuseful"]["useful_nongoal_diff_pts"]["estimate"]
    assert uncal < -20.0
    assert recal_nu < 0.0
    assert abs(recal_nu) < abs(uncal)

    pc = ED.analyse_hcx_pathway_c(d, ds_cls, aware, blind, swapped, swap_use, model="synthetic-m")
    ic = pc["contrasts"]["info_minus_commit_all"]
    assert ic["shift_nats_aware_minus_blind_ref_blind"]["estimate"] == pytest.approx(-0.6, abs=1e-6)
    assert ic["source_split_swap_subset"]["any_task_swapped_minus_blind"]["estimate"] == pytest.approx(-0.4, abs=1e-6)
    assert ic["source_split_swap_subset"]["this_object_aware_minus_swapped"]["estimate"] == pytest.approx(-0.2, abs=1e-6)

    # Synthetic Stage 1b with both working and failing actions
    s1b = _make_synthetic_stage1b(n_games=10)
    n = len(s1b["works"])
    b_s1b = np.where(s1b["works"], 3.0, -1.0) + rng.normal(0.0, 0.5, size=n)
    # Aware shifts working down by -1.5, failing down by -1.5 (uniform shift -> matched FPR should restore TPR!)
    a_s1b = b_s1b - 1.5
    sw_s1b = np.full(n, np.nan)
    res_s1b = ED.analyse_stage1b_model(s1b, a_s1b, b_s1b, sw_s1b, model="synthetic-7m")
    assert res_s1b["status"] == "post_hoc"
    assert res_s1b["feasibility_discrimination"]["pooled_works_vs_fails"]["auroc"]["aware_minus_blind"]["estimate"] == pytest.approx(0.0, abs=1e-6)
    assert res_s1b["operating_point_rates"]["matched_fpr10"]["TPR_working_useful"]["diff_pts"]["estimate"] == pytest.approx(0.0, abs=5.0)
    assert res_s1b["decisions_and_reversals"]["argmax"]["belief_regret_2948_states"]["n_changed"] == 0


def test_generated_metrics_json_invariants():
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "notes/research/DS/ds_existing_data_metrics.json"
    if not p.exists():
        pytest.skip("ds_existing_data_metrics.json not generated yet")
    M = json.loads(p.read_text())
    assert M["meta"]["status"] == "post_hoc"
    assert M["meta"]["bootstrap_draws"] == 2000
    assert set(M["pathway_a_hcx"]) == {"llama3.1-8b", "mistral-7b-v0.3"}
    assert set(M["net_cost_stage1b_7models"]) == set(ED.NATCONS_MODELS)
    assert set(M["pathway_c_hcx"]) == {"llama3.1-8b", "mistral-7b-v0.3"}
    # Frozen HCX D2 reproduced exactly before recalibration
    assert M["pathway_a_hcx"]["mistral-7b-v0.3"]["oof_recalibration"]["uncalibrated"]["useful_nongoal_diff_pts"]["estimate"] == pytest.approx(-27.369, abs=0.05)
    assert M["pathway_a_hcx"]["llama3.1-8b"]["oof_recalibration"]["uncalibrated"]["useful_nongoal_diff_pts"]["estimate"] == pytest.approx(-2.841, abs=0.05)
    # Every model in Stage 1b is tagged post_hoc with finite feasibility AUROC
    for m in ED.NATCONS_MODELS:
        d = M["net_cost_stage1b_7models"][m]
        assert d["status"] == "post_hoc"
        auc_d = d["feasibility_discrimination"]["pooled_works_vs_fails"]["auroc"]["aware_minus_blind"]["estimate"]
        assert math.isfinite(auc_d)
    assert "pathway_b_exploratory_beliefs" in M["cannot_establish_from_archived_data"]

