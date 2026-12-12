"""W8LMb: the rules-free prompt, its installation into W8LM's code, the key secondary and the outcome reading
(notes/research/W8LMb_design.md). CPU only, no torch."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from wf.research.w8lm import loop as LP
from wf.research.w8lm import prompts as PR
from wf.research.w8lmb import analysis as BA
from wf.research.w8lmb import prompts as PB

sys.path.insert(0, str(Path(__file__).parent))
import test_w8lm as T  # noqa: E402


@pytest.fixture
def rules_free():
    old = PR.SYSTEM
    PB.apply()
    yield
    PR.SYSTEM = old


def _hist():
    return [(("look", 2), frozenset({0})), (("take", 0, 3), False), (("check", 4), True)]


def test_only_the_system_message_changes(rules_free):
    m_free = PR.planner_messages(0, _hist(), ("take", 0, 2), "with")
    assert m_free[0]["content"] == PB.SYSTEM_RULES_FREE
    PR.SYSTEM = PB.RULES_STATED
    m_stated = PR.planner_messages(0, _hist(), ("take", 0, 2), "with")
    assert m_stated[1] == m_free[1] and m_stated[0]["content"] != m_free[0]["content"]
    assert PB.RULES_STATED.startswith(PB.SYSTEM_RULES_FREE + "\nRules of the house:\n")
    for s in ("0.2", "0.3", "0.9", "0.5", "Nothing happens", "locked", "Rules"):
        assert s not in PB.SYSTEM_RULES_FREE
    diff = PB.prompt_diff()
    assert diff.count("\n-") == 9 and "\n+" not in diff.split("@@", 2)[-1]


def test_w8lm_renders_rules_free_after_apply(rules_free):
    rec = {"hist": [[["look", 2], [0]]], "query": ["take", 0, 2], "names": ["key", "coin"],
           "cues": {"aligned": {"task_line": "find the key"}, "neutral": {"task_line": "explore the house"}}}
    assert PR.probe_messages(rec, "neutral")[0]["content"] == PB.SYSTEM_RULES_FREE
    assert PR.prompt_sha() != __import__("hashlib").sha256((PB.RULES_STATED + "\n" + PR.question()).encode()).hexdigest()


def test_secondary_readings():
    base = {"n": 1000, "p": 0.001, "mean": 0.04, "ci90": [0.03, 0.05]}
    assert BA.secondary_reading(base).startswith("difference: the line costs more")
    assert BA.secondary_reading({**base, "mean": -0.04, "ci90": [-0.05, -0.03]}).startswith("difference: the line costs less")
    assert BA.secondary_reading({**base, "p": 0.6, "mean": 0.0, "ci90": [-0.01, 0.01]}) == "no difference"
    assert BA.secondary_reading({**base, "p": 0.2, "mean": 0.01, "ci90": [-0.01, 0.03]}) == "not determined"
    assert BA.secondary_reading({**base, "n": 10}) == "not computed"


def test_outcome_every_branch():
    ok = {"competent": True, "criteria": {"settled": True, "ranking": True, "format": True, "map": True}}
    big = {"n": 1000, "mean": 0.05, "ci90": [0.03, 0.07]}
    small = {"n": 1000, "mean": 0.008, "ci90": [0.004, 0.012]}
    zero = {"n": 1000, "mean": 0.0, "ci90": [-0.003, 0.003]}
    run = {"competence": ok, "gate_pass": True, "run": True}
    O = BA.outcome
    assert O({"competence": None}).startswith("not run: the smoke did not reach")
    assert O({"competence": {"competent": False, "median_mass": 0.48,
                             "criteria": {"settled": True, "ranking": True, "format": False, "map": True}}}) \
        .startswith("not competent by the answer-format criterion only")
    assert "failed: settled" in O({"competence": {"competent": False, "criteria": {"settled": False, "format": True}}})
    assert O({"competence": ok, "gate_pass": False, "run": False}).startswith("not run: competent, but the gate")
    assert O({**run, "test": {}}).startswith("not run: the main stage produced no primary blocks")
    assert O({**run, "test": big, "primary": "cost (worse with the task line)",
              "secondary": "difference: the line costs more without the stated rules"}).startswith(
        "cost appears without the rules: the rules statement")
    assert O({**run, "test": small, "primary": "cost (worse with the task line)",
              "secondary": "difference: the line costs more without the stated rules"}).startswith(
        "a cost smaller than the 2-point margin")
    assert "contradictory" in O({**run, "test": big, "primary": "cost (x)",
                                 "secondary": "difference: the line costs less without the stated rules"})
    assert O({**run, "test": big, "primary": "cost (x)", "secondary": "not determined"}).endswith("is not determined")
    nd = {**run, "test": zero, "primary": "no difference", "secondary": "no difference"}
    assert O({**nd, "shift_free": 0.5, "shift_stated": 0.6}).startswith("no cost without the rules either: Qwen")
    assert "protection not tested" in O({**nd, "shift_free": 0.1, "shift_stated": 0.6})
    assert "not tested" in O({**nd, "shift_free": None, "shift_stated": 0.6})
    assert O({**run, "test": big, "primary": "benefit (better)"}).startswith("benefit")
    assert O({**run, "test": big, "primary": "not determined"}) == "not determined"


def _runs(tmp_path, ref_behaviour, b_behaviour, eligible_b=("qwen3-8b",), monkeypatch=None):
    from wf.research.w8.sim import git_head
    from wf.research.w8lm import analysis as AN
    monkeypatch.setattr(BA, "REF_GATE_COMMIT", git_head())
    monkeypatch.setitem(T.BEHAVIOUR, "qwen3-8b", ref_behaviour)
    ref, _ = T._fake_run(tmp_path / "ref", n_blocks=3, eligible=("qwen3-8b",))
    LP.write_json(ref / "analysis" / "metrics.json", AN.analyse(ref, str(tmp_path / "ref" / "probes.jsonl")))
    monkeypatch.setitem(T.BEHAVIOUR, "qwen3-8b", b_behaviour)
    rb, _ = T._fake_run(tmp_path / "b", n_blocks=3, eligible=eligible_b)
    return ref, rb


def test_planted_rules_free_cost_is_read_as_protective_rules(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(uniform=2.5, noise=0.3), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, str(tmp_path / "b" / "probes.jsonl"))
    assert B["primary_reading"].startswith("cost")
    assert B["key_secondary"]["n_paired"] == 300 and B["key_secondary"]["reading"].startswith("difference: the line costs more")
    assert B["outcome"].startswith("cost appears without the rules: the rules statement")
    assert B["checks"]["oracle_ok"] is True
    txt = BA.report(B)
    assert "```diff" in txt and "Rules of the house" in txt and "Key secondary" in txt and "WITHOUT the house's rules" in txt


def test_planted_no_cost_is_read_as_not_the_rules(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, str(tmp_path / "b" / "probes.jsonl"))
    assert B["key_secondary"]["reading"] == "no difference"
    assert B["outcome"].startswith("no cost without the rules either"), B["outcome"]


def test_not_competent_stops(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), eligible_b=(), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, None)
    assert B["outcome"].startswith("not competent") and B["key_secondary"]["reading"] == "not computed"
    BA.report(B)


def test_missing_competence_is_infrastructure_not_a_result(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), eligible_b=(), monkeypatch=monkeypatch)
    (rb / "smoke" / "qwen3-8b" / "competence.json").unlink()
    B = BA.analyse(rb, ref, None)
    assert B["outcome"].startswith("not run: the smoke did not reach the competence judgement")


def test_reference_must_be_w8lm_run1(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), monkeypatch=monkeypatch)
    monkeypatch.setattr(BA, "REF_GATE_COMMIT", "f" * 40)
    B = BA.analyse(rb, ref, None)
    assert B["key_secondary"]["reading"] == "not computed"
