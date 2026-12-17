"""Comprehensive unit and integration tests for DS-R items builder and counterfactual search branch simulator."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from wf.research.ds import audit as DA
from wf.research.ds import branch as BR
from wf.research.ds import items as IT
from wf.research.hc import alf_oracle as O
from wf.research.natcons import archive as NA

ARCHIVE = NA.ARCHIVE_DEFAULT
ITEMS_FILE = IT.ITEMS_PATH


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    if ITEMS_FILE.exists() and Path(str(ITEMS_FILE) + ".sha256").exists():
        return IT.read_items(ITEMS_FILE)
    return IT.build_items(ARCHIVE)


# ------------------------------------------------------------------------------------------------ split & schema


def test_population_and_stratified_split(rows: list[dict]) -> None:
    assert len(rows) == 2136
    games = {r["game"] for r in rows}
    assert len(games) == 134

    dev_games = {r["game"] for r in rows if r["split"] == "dev"}
    conf_games = {r["game"] for r in rows if r["split"] == "confirmatory"}
    assert len(dev_games) == 34
    assert len(conf_games) == 100
    assert dev_games.isdisjoint(conf_games)

    # Every game must have a single consistent split across all its states.
    by_game_split = {}
    for r in rows:
        prev = by_game_split.setdefault(r["game"], r["split"])
        assert prev == r["split"]

    # Check rooms and kinds are represented proportionally in both splits.
    summary = IT.split_summary(rows)
    assert set(summary["rooms_by_split"]["dev"]) == set(IT.ROOMS)
    assert set(summary["rooms_by_split"]["confirmatory"]) == set(IT.ROOMS)
    assert set(summary["kinds_by_split"]["dev"]) == set(IT.KINDS)
    assert set(summary["kinds_by_split"]["confirmatory"]) == set(IT.KINDS)

    target_frac = 34.0 / 134.0
    for room in IT.ROOMS:
        d = summary["rooms_by_split"]["dev"][room]
        c = summary["rooms_by_split"]["confirmatory"][room]
        assert abs(d / (d + c) - target_frac) < 0.08, f"room {room} imbalanced: {d}/{d + c}"
    for kind in IT.KINDS:
        d = summary["kinds_by_split"]["dev"][kind]
        c = summary["kinds_by_split"]["confirmatory"][kind]
        assert abs(d / (d + c) - target_frac) < 0.08, f"kind {kind} imbalanced: {d}/{d + c}"

    # Exact smoke partition: 10 states from 10 distinct dev games.
    smoke_rows = [r for r in rows if r["smoke"]]
    assert len(smoke_rows) == 10
    assert all(r["split"] == "dev" for r in smoke_rows)
    assert len({r["game"] for r in smoke_rows}) == 10

    # Exact counts matching dsr_contract.md §1.
    assert sum(len(r["receptacles"]) for r in rows) == 37667
    assert sum(1 for r in rows if r["control_unseen"]) == 1613
    assert sum(len(r["receptacles"]) for r in rows if r["control_unseen"]) == 29541


def test_required_schema_fields(rows: list[dict]) -> None:
    state_keys = {
        "sid",
        "game",
        "t",
        "split",
        "smoke",
        "room",
        "kind",
        "goal",
        "target",
        "need",
        "control",
        "control_unseen",
        "swap",
        "task_line",
        "swapped_task_line",
        "exist_neutral_line",
        "history_aware",
        "history_blind",
        "history_swapped",
        "history_exist_neutral",
        "steps_so_far",
        "remaining_budget",
        "receptacles",
    }
    rec_keys = {
        "r",
        "rtype",
        "action",
        "cost",
        "is_target_type",
        "has_goal",
        "has_control",
        "p_aw",
        "q_aw",
        "p_bp",
        "p_bi",
        "p_bm",
        "p_ctrl_blind",
        "p_ctrl_aware",
        "p_base",
        "post_discovery_steps",
    }
    for r in rows:
        assert state_keys <= set(r.keys())
        assert r["need"] == (2 if r["kind"] == "two" else 1)
        assert r["steps_so_far"] == r["t"]
        assert r["remaining_budget"] == 30 - r["t"]
        assert r["receptacles"], f"empty receptacles at {r['sid']}"
        for rec in r["receptacles"]:
            assert rec_keys <= set(rec.keys())
            assert rec["cost"] in (1, 2)
            assert 0.0 <= rec["p_aw"] <= 1.0
            assert 0.0 <= rec["q_aw"] <= 1.0
            assert 0.0 <= rec["p_bp"] <= 1.0
            assert 0.0 <= rec["p_bi"] <= 1.0
            assert 0.0 <= rec["p_bm"] <= 1.0
            assert 0.0 <= rec["p_base"] < 1.0
            if rec["has_goal"]:
                assert rec["post_discovery_steps"] is not None and rec["post_discovery_steps"] >= 0
            if r["control"] is not None:
                assert 0.0 < rec["p_ctrl_blind"] < 1.0
                assert 0.0 < rec["p_ctrl_aware"] < 1.0
        assert any(rec["p_base"] > 0.0 for rec in r["receptacles"])


# ------------------------------------------------------------------------------------------------ leakage & prefix


def test_zero_task_line_leakage(rows: list[dict]) -> None:
    for r in rows:
        tl = r["task_line"]
        assert tl in r["history_aware"]
        assert tl not in r["history_blind"]
        assert "Your task is to:" not in r["history_blind"]
        assert tl not in r["history_exist_neutral"]
        assert "Your task is to:" not in r["history_exist_neutral"]
        assert r["exist_neutral_line"] in r["history_exist_neutral"]
        if r["swap"] is not None:
            stl = r["swapped_task_line"]
            assert stl is not None
            assert re.search(rf"\b{re.escape(r['goal'])}\b", stl, re.IGNORECASE) is None
            assert tl not in r["history_swapped"]
            assert stl in r["history_swapped"]
        else:
            assert r["swapped_task_line"] is None
            assert r["history_swapped"] is None


def test_shared_prefix_property(rows: list[dict]) -> None:
    # Check across all smoke states plus a sample covering every kind & action type.
    sample = [r for r in rows if r["smoke"]] + rows[::50]
    for st in sample:
        conds = ("blind", "aware", "exist_neutral") + (("swapped",) if st["swap"] is not None else ())
        probes = ("goal", "control") if st["control"] is not None else ("goal",)
        for cond in conds:
            seen_prefix = None
            for probe in probes:
                for rec in st["receptacles"]:
                    pref, suf = IT.prompt_messages(st, rec, probe, cond)
                    full = IT.full_messages(st, rec, probe, cond)
                    assert pref[0]["role"] == "system"
                    assert pref[0]["content"] == IT.SYSTEM_PROMPT
                    assert pref[1]["role"] == "user"
                    assert full[0] == pref[0]
                    assert full[1]["role"] == "user"
                    assert full[1]["content"] == pref[1]["content"] + suf
                    if seen_prefix is None:
                        seen_prefix = pref
                    else:
                        assert pref == seen_prefix, f"prefix diverged at {st['sid']} {cond}"

        # Suffix must be identical across all conditions for the same (r_rec, probe).
        for rec in st["receptacles"][:3]:
            sufs = {IT.prompt_messages(st, rec, "goal", c)[1] for c in conds}
            assert len(sufs) == 1


# ------------------------------------------------------------------------------------------------ reachability & branch


def test_100_percent_reachability_and_monotonicity(rows: list[dict]) -> None:
    exp_by_mode: dict[str, list[float]] = {m: [] for m in ("oracle", "exact_aw", "exact_bm", "object_agnostic", "uniform")}
    real_by_mode: dict[str, list[int]] = {m: [] for m in exp_by_mode}
    weitzman_viol = 0

    for st in rows:
        recs = st["receptacles"]
        assert any(rec["has_goal"] for rec in recs), f"unreachable goal at {st['sid']}"
        res = BR.branch_state(st)
        comps = res["comparators"]
        for m in exp_by_mode:
            ev = comps[m]
            assert ev["realised_cost"] is not None
            assert np.isfinite(ev["expected_cost"])
            assert ev["won_within_budget"] in (True, False)
            exp_by_mode[m].append(ev["expected_cost"])
            real_by_mode[m].append(ev["realised_cost"])

        # Oracle must never exceed any comparator's realised cost on any state.
        orc_r = comps["oracle"]["realised_cost"]
        for m in ("exact_aw", "exact_bm", "object_agnostic", "uniform"):
            assert orc_r <= comps[m]["realised_cost"]

        # For need == 1, Weitzman exact_aw minimizes expected_search_cost (modulo 6-decimal rounding).
        if st["need"] == 1:
            e_aw = comps["exact_aw"]["expected_cost"]
            for m in ("exact_bm", "object_agnostic", "uniform"):
                if e_aw > comps[m]["expected_cost"] + 1e-4:
                    weitzman_viol += 1

    assert weitzman_viol == 0

    # Strict global monotonicity on both expected and realised search costs.
    m_exp = {m: float(np.mean(v)) for m, v in exp_by_mode.items()}
    m_real = {m: float(np.mean(v)) for m, v in real_by_mode.items()}
    assert m_exp["exact_aw"] < m_exp["exact_bm"] < m_exp["object_agnostic"] < m_exp["uniform"]
    assert m_real["oracle"] <= m_real["exact_aw"] < m_real["object_agnostic"] < m_real["uniform"]


def test_branch_verified_against_transition_step(rows: list[dict]) -> None:
    """Verify evaluate_order's realised_cost and won_within_budget directly via transition.step + alf_oracle."""
    if not ARCHIVE.exists():
        pytest.skip("archive not available")
    inp = DA.load_inputs(ARCHIVE)
    games = inp["games"]

    # Pick a stratified sample including states where agent starts at an unexplored closed receptacle.
    open_here_states = [r for r in rows if any(rec["action"].startswith("open ") for rec in r["receptacles"])][:30]
    other_states = rows[::40][:40]
    sample = {r["sid"]: r for r in open_here_states + other_states}.values()

    checked = 0
    post_diff = 0
    for st in sample:
        G = games[st["game"]]
        verb = G.kind if G.kind in O.TRANSFORM_APPLIANCE else None
        hidden = O.replay_history(G, st["history_aware"], verb)
        for mode in ("exact_aw", "uniform", "oracle"):
            order = BR.plan_order(st["receptacles"], None, mode=mode, seed_key=f"{st['game']}|{st['t']}")
            ev = BR.evaluate_order(st, order)
            sim = BR.simulate_order_with_oracle(G, hidden, st, order)
            assert ev["realised_cost"] == sim["realised_cost"]
            assert ev["hit_receptacle"] == sim["hit_receptacle"]
            # post_discovery_optimal_steps matches direct jump except rare cases where an earlier failed
            # inspect pre-opened a closed target/appliance receptacle (saving at most 1 step).
            diff = ev["post_discovery_optimal_steps"] - sim["post_discovery_optimal_steps"]
            assert diff in (0, 1)
            if diff != 0:
                post_diff += 1
            checked += 1

    assert checked >= 150
    assert post_diff / checked < 0.03


def test_branch_reversals_and_modes_synthetic() -> None:
    """Synthetic unit test for weitzman vs rank_only and reversal flags."""
    state = {
        "sid": "withlist|syn|0",
        "game": "syn",
        "t": 0,
        "split": "dev",
        "need": 1,
        "steps_so_far": 0,
        "remaining_budget": 30,
        "receptacles": [
            {
                "r": "countertop 1",
                "rtype": "countertop",
                "action": "go to countertop 1",
                "cost": 1,
                "is_target_type": False,
                "has_goal": True,
                "has_control": False,
                "p_aw": 0.6,
                "q_aw": 0.5,
                "p_bm": 0.4,
                "p_base": 0.2,
                "post_discovery_steps": 4,
            },
            {
                "r": "cabinet 1",
                "rtype": "cabinet",
                "action": "go to cabinet 1, then open cabinet 1",
                "cost": 2,
                "is_target_type": True,
                "has_goal": False,
                "has_control": False,
                "p_aw": 0.4,
                "q_aw": 0.3,
                "p_bm": 0.3,
                "p_base": 0.2,
                "post_discovery_steps": None,
            },
        ],
    }
    # Under Weitzman: p=[0.5, 0.7] -> ratios [0.5/1=0.5, 0.7/2=0.35] -> countertop first.
    # Under rank_only: p=[0.5, 0.7] -> cabinet first (ignores cost=2).
    o_w = BR.plan_order(state["receptacles"], [0.5, 0.7], mode="weitzman")
    o_r = BR.plan_order(state["receptacles"], [0.5, 0.7], mode="rank_only")
    assert o_w == [0, 1]
    assert o_r == [1, 0]

    # Aware inflates target cabinet so aware picks cabinet first (harmful vs blind and exist_neutral).
    out = BR.branch_state(
        state,
        pred_map={
            "blind": {"countertop 1": 0.5, "cabinet 1": 0.4},
            "exist_neutral": {"countertop 1": 0.6, "cabinet 1": 0.4},
            "aware": {"countertop 1": 0.3, "cabinet 1": 0.9},
            "aware_rank": {"scores": [0.5, 0.7], "mode": "rank_only"},
        },
    )
    assert out["reversals"]["harmful_vs_blind"] is True
    assert out["reversals"]["beneficial_vs_blind"] is False
    assert out["reversals"]["harmful_vs_exist"] is True
    assert out["reversals"]["beneficial_vs_exist"] is False
    assert out["comparators"]["aware"]["closed_opens_before_hit"] == 1
    assert out["comparators"]["aware"]["n_inspected_before_hit"] == 1
    assert out["comparators"]["aware"]["first_hit"] is False
    assert out["comparators"]["blind"]["first_hit"] is True
    assert out["comparators"]["blind"]["won_within_budget"] is True
    assert out["comparators"]["aware_rank"]["top1_receptacle"] == "cabinet 1"


# ------------------------------------------------------------------------------------------------ checksum round-trip


def test_checksum_roundtrip_and_tamper(rows: list[dict], tmp_path: Path) -> None:
    subset = rows[:25]
    out_file = tmp_path / "dsr_test.jsonl.gz"
    digest = IT.write_items(subset, out_file)
    assert len(digest) == 64
    reloaded = IT.read_items(out_file)
    assert reloaded == subset

    # Tampering with the gzip file must fail checksum verification.
    data = bytearray(out_file.read_bytes())
    data[-1] ^= 0xFF
    out_file.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum mismatch"):
        IT.read_items(out_file)
