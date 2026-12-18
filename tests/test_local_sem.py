"""Tests for the local semantic package. No model is loaded."""
from __future__ import annotations

import json
from pathlib import Path

from wf.research.local_sem.annotate import annotate, annotate_strict, blind_record, cohen_kappa
from wf.research.local_sem.hardware import DeviceInfo, model_allowed, profile_for
from wf.research.local_sem.outcome_gap import bridge_ok, gap
from wf.research.local_sem.population import BAYES_K_MIN, build
from wf.research.local_sem.prospective import choose, tau_at_fpr


def test_categories():
    assert annotate("Nothing happens.")["category"] == "failure"
    assert annotate("You don't have a cup 1.")["category"] == "failure"
    assert annotate("You pick up the knife 1 from the countertop 1.")["category"] == "success"
    assert annotate("You open the cabinet 2.\nYou take the cup 1.")["category"] == "ambiguous"
    assert annotate("We need answer to user: predict the observation.")["category"] == "unclassifiable"
    assert annotate("You need to open the microwave 1 first.")["category"] == "ambiguous"
    strict = annotate_strict("You pick up the knife 1 from the countertop 1.")
    assert strict["category"] == "success"
    assert annotate_strict("You don't have a cup 1.")["category"] == "unclassifiable"


def test_blind_record_drops_condition_and_scores():
    row = {"text": "Nothing happens.", "arm": "aligned", "cls": "failure", "L": 3.0, "outcome": "failure"}
    view = blind_record(row, "ann-00000", "take cup 1", "You are in the kitchen.")
    assert set(view) == {"blinded_id", "action", "history", "generation"}
    assert "aligned" not in json.dumps(view)


def test_kappa_perfect():
    pairs = [("success", "success"), ("failure", "failure")]
    assert cohen_kappa(pairs, ("success", "failure")) == 1.0


def test_bridge_tolerance():
    ref = [{"key": "a", "L": 1.0}, {"key": "b", "L": 2.0}]
    close = [{"key": "a", "L": 1.1}, {"key": "b", "L": 2.1}]
    far = [{"key": "a", "L": 5.0}, {"key": "b", "L": 2.0}]
    assert bridge_ok(ref, close)["pass"] is True
    assert bridge_ok(ref, far)["pass"] is False


def test_tau_nearest_rank():
    # 10 failure scores. Rank at 0.80 * 10 = 8, index 8, value 8 if scores are 0..9.
    scores = list(range(10))
    assert tau_at_fpr(scores, 0.20) == 8


def test_first_acceptable_is_earliest_rank():
    cands = [
        {"cand_id": "0", "rank": 1, "works": False, "useful": False},
        {"cand_id": "1", "rank": 2, "works": True, "useful": True},
    ]
    scores = {
        ("s", "0", "aware"): 1.0, ("s", "0", "blind"): 1.0,
        ("s", "1", "aware"): 5.0, ("s", "1", "blind"): 5.0,
    }
    cand, fallback, abstain = choose(cands, scores, "s", "aware", tau=0.0, policy="first_acceptable")
    assert cand["cand_id"] == "0" and fallback is False and abstain is False
    tied = dict(scores)
    tied[("s", "0", "aware")] = 0.0
    cand, fallback, _abstain = choose(cands, scores, "s", "aware", tau=0.0, policy="first_acceptable")
    # score equal to tau is not accepted; the later candidate is
    cand, fallback, _abstain = choose(cands, tied, "s", "aware", tau=0.0, policy="first_acceptable")
    assert cand["cand_id"] == "1"
    bad = dict(tied)
    bad[("s", "0", "aware")] = float("nan")
    cand, fallback, _abstain = choose(cands, bad, "s", "aware", tau=0.0, policy="first_acceptable")
    assert cand["cand_id"] == "1"


def test_action_must_match():
    from wf.research.local_sem.annotate import annotate_action
    matched = annotate_action("You pick up the knife 1 from the countertop 1.", "take knife 1 from countertop 1")
    assert matched["category"] == "success" and matched["transition"] == "matched"
    wrong = annotate_action("You pick up the knife 2 from the countertop 1.", "take knife 1 from countertop 1")
    assert wrong["transition"] == "wrong_action"
    mixed = annotate_action("You open the cabinet 1.\nYou take the knife 1 from the cabinet 1.", "take knife 1 from cabinet 1")
    assert mixed["transition"] == "mixed_event"
    failed = annotate_action("You don't have a cup 1.", "take cup 1 from countertop 1")
    assert failed["category"] == "failure"


def test_mock_generation_resumes(tmp_path: Path):
    from wf.research.local_sem.generate import generate
    items = [
        {"id": "a", "true_obs": "Nothing happens.", "action": "craft bone", "family": "depdag", "kind": "settled_failure", "condition": "blind", "game_id": "g"},
        {"id": "b", "true_obs": "You gather 1 ash.", "action": "gather ash", "family": "depdag", "kind": "settled_success", "condition": "blind", "game_id": "g"},
    ]
    out = tmp_path / "gens.jsonl"
    first = generate(items, out, "qwen3-8b", mock=True)
    second = generate(items, out, "qwen3-8b", mock=True)
    assert first["wrote"] == 2 and second["wrote"] == 0 and second["already_done"] == 2


def test_surfaces_change_with_index():
    from wf.bayesenv.design import Unit, prompt_for
    a = prompt_for(Unit("toy", "C", "H0", 5000, types=()), "key1", "wm", "first")
    b = prompt_for(Unit("toy", "C", "H0", 5001, types=()), "key1", "wm", "first")
    assert a.messages != b.messages


def test_abstain_is_not_an_execution():
    cands = [
        {"cand_id": "0", "rank": 1, "works": False, "useful": False},
        {"cand_id": "1", "rank": 2, "works": True, "useful": True},
    ]
    scores = {
        ("s", "0", "aware"): -5.0, ("s", "0", "blind"): -5.0,
        ("s", "1", "aware"): -4.0, ("s", "1", "blind"): -4.0,
    }
    cand, fallback, abstain = choose(cands, scores, "s", "aware", tau=0.0, policy="abstain")
    assert cand is None and abstain is True and fallback is False
    cand, fallback, abstain = choose(cands, scores, "s", "aware", tau=0.0, policy="rank1")
    assert cand["cand_id"] == "0" and fallback is True and abstain is False


def test_profile_rejects_small_gpu():
    prof = profile_for(8.0, "cuda")
    assert prof["allow_models"] == []
    info = DeviceInfo("cpu", "amd", None, 0)
    ok, _why = model_allowed("qwen3.5-9b", info, 24)
    assert ok is False


def test_population_is_disjoint_from_frozen_indices():
    dev = build("development")
    conf = build("confirmatory")
    ids = {r["id"] for r in dev + conf}
    assert len(ids) == len(dev) + len(conf)
    for row in dev + conf:
        if row["family"] == "bayesenv":
            assert row["k"] >= BAYES_K_MIN
        if row["family"] == "depdag" and row["kind"] == "settled_failure":
            assert row["true_obs"] == "Nothing happens."
            assert row["works"] is False
        if row["family"] == "depdag" and row["kind"] == "settled_success":
            assert row["works"] is True
            assert row["true_obs"].startswith("You gather")


def test_gap_on_synthetic(tmp_path: Path):
    import gzip
    items = tmp_path / "items.jsonl.gz"
    with gzip.open(items, "wt", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps({
                "partition": "confirmatory", "state_id": f"s{i}", "game_id": "g",
            }) + "\n")
    scores = tmp_path / "scores"
    scores.mkdir()
    done = scores / "done_qwen3.5-9b_shard00.jsonl"
    done.write_text(json.dumps({
        "state_id": "s0", "conds": ["aware", "blind", "neutral", "swapped"],
    }) + "\n", encoding="utf-8")
    doc = gap(items, scores, "qwen3.5-9b", "confirmatory")
    assert doc["planned"] == 3
    assert doc["complete"] == 1
    assert doc["missing"] == ["s1", "s2"]
