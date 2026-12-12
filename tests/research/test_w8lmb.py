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


def test_secondary_and_outcome_readings():
    base = {"n": 1000, "p": 0.001, "mean": 0.04, "ci90": [0.03, 0.05]}
    assert BA.secondary_reading(base).startswith("difference: the line costs more")
    assert BA.secondary_reading({**base, "mean": -0.04, "ci90": [-0.05, -0.03]}).startswith("difference: the line costs less")
    assert BA.secondary_reading({**base, "p": 0.6, "mean": 0.0, "ci90": [-0.01, 0.01]}) == "no difference"
    assert BA.secondary_reading({**base, "p": 0.2, "mean": 0.01, "ci90": [-0.01, 0.03]}) == "not determined"
    assert BA.secondary_reading({**base, "n": 10}) == "not computed"
    assert BA.outcome(False, "cost", "x").startswith("not competent")
    assert BA.outcome(True, "cost (worse with the task line)", "difference: the line costs more without the stated rules") \
        == "cost appears without the rules: the stated rules were protective"
    assert BA.outcome(True, "cost (worse with the task line)", "not determined").startswith("cost appears")
    assert BA.outcome(True, "no difference", "no difference").startswith("no cost")
    assert BA.outcome(True, "benefit (better with the task line)", "x").startswith("benefit")
    assert BA.outcome(True, "not determined", "x") == "not determined"


def _runs(tmp_path, ref_behaviour, b_behaviour, eligible_b=("qwen3-8b",), monkeypatch=None):
    monkeypatch.setitem(T.BEHAVIOUR, "qwen3-8b", ref_behaviour)
    ref, _ = T._fake_run(tmp_path / "ref", n_blocks=3, eligible=("qwen3-8b",))
    monkeypatch.setitem(T.BEHAVIOUR, "qwen3-8b", b_behaviour)
    rb, _ = T._fake_run(tmp_path / "b", n_blocks=3, eligible=eligible_b)
    return ref, rb


def test_planted_rules_free_cost_is_read_as_protective_rules(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(uniform=2.5, noise=0.3), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, str(tmp_path / "b" / "probes.jsonl"))
    assert B["primary_reading"].startswith("cost")
    assert B["key_secondary"]["n_paired"] == 300 and B["key_secondary"]["reading"].startswith("difference: the line costs more")
    assert B["outcome"] == "cost appears without the rules: the stated rules were protective"
    txt = BA.report(B)
    assert "```diff" in txt and "Rules of the house" in txt and "Key secondary" in txt


def test_planted_no_cost_is_read_as_not_the_rules(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, None)
    assert B["outcome"].startswith("no cost") and B["key_secondary"]["reading"] == "no difference"


def test_not_competent_stops(tmp_path, monkeypatch, rules_free):
    ref, rb = _runs(tmp_path, T.Planted(), T.Planted(), eligible_b=(), monkeypatch=monkeypatch)
    B = BA.analyse(rb, ref, None)
    assert B["outcome"].startswith("not competent") and B["key_secondary"]["reading"] == "not computed"
    BA.report(B)
