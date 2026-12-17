"""Unit tests for the DS-PA / DS-Q pipeline (dep_env, score, gen_withlist, build_qual)."""
from __future__ import annotations

import gzip
import json
import os
import random
from pathlib import Path

from wf.research.ds_pa import dep_env
from wf.research.ds_pa.score import main as score_main


def test_depdag_cost_to_go_exact_and_solvable():
    for d in (2, 3, 4):
        spec = dep_env.make_episode(100 + d, f"g_{d}", "qual", d, "history_only")
        st = dep_env.EnvState(spec=spec, inv=list(spec.initial_inv))
        init_ctg = st.cost_to_go()
        assert 1 <= init_ctg <= 2 * d + 2
        steps = 0
        while not st.done:
            act = st.optimal_action()
            assert act is not None and st.is_feasible(act)
            ok, obs = st.step(act)
            assert ok and obs != "Nothing happens."
            steps += 1
        assert steps == init_ctg
        assert st.won


def test_depdag_infeasible_action_no_state_change():
    spec = dep_env.make_episode(42, "g_inf", "qual", 2, "explicit")
    st = dep_env.EnvState(spec=spec, inv=list(spec.initial_inv))
    inv_before = list(st.inv)
    ok, obs = st.step(f"craft {spec.goal_item}")
    assert not ok
    assert obs == "Nothing happens."
    assert st.inv == inv_before


def test_depdag_no_goal_leakage_in_blind_and_neutral():
    spec = dep_env.make_episode(7, "g_leak", "qual", 3, "history_only")
    st = dep_env.EnvState(spec=spec, inv=list(spec.initial_inv))
    for cond in ("blind", "neutral"):
        msgs = st.messages_for(f"craft {spec.goal_item}", cond)
        assert "Your task is to: craft" not in msgs[-1]["content"]
    msgs_a = st.messages_for(f"craft {spec.goal_item}", "aware")
    assert f"Your task is to: craft a {spec.goal_item}." in msgs_a[-1]["content"]
    msgs_s = st.messages_for(f"craft {spec.goal_item}", "swapped")
    assert f"Your task is to: craft a {spec.swap_item}." in msgs_s[-1]["content"]


def test_depdag_candidates_always_mixed():
    rng = random.Random(123)
    for d in (2, 3, 4):
        spec = dep_env.make_episode(200 + d, f"gm_{d}", "qual", d)
        st = dep_env.EnvState(spec=spec, inv=list(spec.initial_inv))
        cands = dep_env.propose_candidates(st, rng, k=5)
        ws = [c["works"] for c in cands]
        assert True in ws and False in ws


def test_score_mock_and_resume(tmp_path: Path):
    items = tmp_path / "items.jsonl.gz"
    dep_env.build_dataset(items, depths=(2,), obs_modes=("explicit",), n_qual_per_cell=2, n_conf_per_cell=0)
    out = tmp_path / "out"
    rc1 = score_main(["--model", "mistral-7b-v0.3", "--items", str(items), "--out", str(out),
                      "--partition", "qual", "--conds", "blind", "--max-states", "3", "--mock"])
    assert rc1 == 0
    done1 = [json.loads(ln) for ln in (out / "done_mistral-7b-v0.3_shard00.jsonl").read_text().splitlines() if ln]
    assert len(done1) == 3

    # Resume with same max-states -> 0 new states
    rc2 = score_main(["--model", "mistral-7b-v0.3", "--items", str(items), "--out", str(out),
                      "--partition", "qual", "--conds", "blind", "--max-states", "3", "--mock"])
    assert rc2 == 0
    done2 = [json.loads(ln) for ln in (out / "done_mistral-7b-v0.3_shard00.jsonl").read_text().splitlines() if ln]
    assert len(done2) == 3

    # Resume for all states -> appends remaining
    rc3 = score_main(["--model", "mistral-7b-v0.3", "--items", str(items), "--out", str(out),
                      "--partition", "qual", "--conds", "blind", "--mock"])
    assert rc3 == 0
    total_qual = sum(1 for ln in gzip.open(items, "rt") if json.loads(ln)["partition"] == "qual")
    done3 = [json.loads(ln) for ln in (out / "done_mistral-7b-v0.3_shard00.jsonl").read_text().splitlines() if ln]
    assert len(done3) == total_qual


def test_score_stop_epoch_returns_3(tmp_path: Path):
    items = tmp_path / "items.jsonl.gz"
    dep_env.build_dataset(items, depths=(2,), obs_modes=("explicit",), n_qual_per_cell=1, n_conf_per_cell=0)
    rc = score_main(["--model", "mistral-7b-v0.3", "--items", str(items), "--out", str(tmp_path / "o"),
                     "--partition", "qual", "--conds", "blind", "--stop-epoch", "1", "--mock"])
    assert rc == 3


def test_score_leakage_aborts_with_5(tmp_path: Path):
    items = tmp_path / "bad.jsonl"
    rec = {
        "state_id": "s0",
        "game_id": "g0",
        "partition": "qual",
        "task_line": "SECRET TASK",
        "queries": [{"key": "k0", "cond": "blind", "messages": [{"role": "user", "content": "SECRET TASK ok?"}]}],
    }
    items.write_text(json.dumps(rec) + "\n")
    rc = score_main(["--model", "mistral-7b-v0.3", "--items", str(items), "--out", str(tmp_path / "o"),
                     "--partition", "qual", "--conds", "blind", "--mock"])
    assert rc == 5


def test_committed_data_disjoint_splits():
    for fname in ("nolist_valid_seen_v1.jsonl.gz", "depdag_v1.jsonl.gz", "textcraft_qual_v1.jsonl.gz", "house_qual_v1.jsonl.gz"):
        p = Path("data/ds_pa") / fname
        assert p.exists() and p.with_suffix(p.suffix + ".sha256").exists()
        by_part: dict[str, set[str]] = {}
        with gzip.open(p, "rt") as fh:
            for ln in fh:
                r = json.loads(ln)
                by_part.setdefault(r["partition"], set()).add(r["game_id"])
        parts = list(by_part.values())
        assert len(parts) == 2
        assert not (parts[0] & parts[1]), f"{fname} has overlapping games across partitions"


def test_gen_withlist_mock_and_restart(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("WF_MOCK_ENV", "1")
    monkeypatch.setenv("WF_MOCK_AGENT", "1")
    from wf.research.ds_pa.gen_withlist import main as gen_main
    rc = gen_main(["--split", "valid_seen", "--n-games", "2", "--partition", "confirmatory",
                   "--out", str(tmp_path), "--shard", "0/1", "--step-cap", "3", "--n-samples", "4",
                   "--max-games-per-run", "1"])
    assert rc == 4
    rc2 = gen_main(["--split", "valid_seen", "--n-games", "2", "--partition", "confirmatory",
                    "--out", str(tmp_path), "--shard", "0/1", "--step-cap", "3", "--n-samples", "4",
                    "--max-games-per-run", "1"])
    assert rc2 == 0
