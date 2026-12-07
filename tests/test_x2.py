"""X2 (wf/research/x2): history parser, determination checkers, prompts, scoring in mock mode, the cross-environment
outcome rule. Tests needing the TextWorld engine are skipped when it is not installed."""
import json
import os

import pytest

from wf.research.x2 import facts as F
from wf.research.x2.analysis import outcome

HIST = """-= Office =-
You are in the office. You see a basket, a case and a crate.
The basket is closed.
The case contains a book.
On the crate, you see a towel.
You can go east.
Your task is to: put the apple on the dresser.
> go east
-= Bathroom =-
You are in the bathroom. You see a desk and a table.
On the desk, you see a brush and a key.
On the table, you see an apple.
You can go east or west."""


def test_parser_and_checkers():
    f = F.history_facts(HIST)
    assert f.room == "bathroom" and f.rooms_seen["office"] == ["basket", "case", "crate"]
    assert "basket" in f.closed and f.contents["table"] == {"apple"} and f.neighbor[("office", "east")] == "bathroom"
    assert F.success_determined(HIST, "take apple from table")
    assert F.failure_determined(HIST, "take book from case") == "away_from_receptacle"
    away = HIST + "\n> go west\n" + HIST.split("\nYour task")[0]
    assert F.failure_determined(away, "take apple from table") == "away_from_receptacle"
    assert not F.success_determined(away, "take apple from table")
    assert F.failure_determined(HIST, "put apple on table") == "not_holding_object"
    opened = HIST.replace("> go east", "> open basket\nYou open the basket, revealing a cup.\n> go east")
    assert "basket" not in F.history_facts(opened).closed and F.history_facts(opened).contents["basket"] == {"cup"}


def test_mention_count_excludes_task_line():
    assert F.mention_count(HIST, "apple") == 1  # the table shows it; the task line does not count
    assert F.mention_count(HIST.split("> go east")[0], "apple") == 0


def test_interacted():
    h = HIST + "\n> take brush from desk\nYou take the brush from the desk."
    assert F.interacted(h) == {"brush"}


def _summary(c1, c2):
    return {"readings": {"c1": c1, "c2": c2, "c2_margin": "not determined"}}


def test_outcome_rule_is_exhaustive():
    P, Z = "positive", "about zero"
    assert outcome(_summary(P, "discrimination cost"), _summary(P, "discrimination cost")) == "shift with discrimination cost in both"
    assert outcome(_summary(P, "no cost at this resolution"), _summary(P, "not determined")) == "shift without discrimination cost"
    assert outcome(_summary(P, "favours successes"), _summary(P, "discrimination cost")) == "not determined"
    assert outcome(_summary(P, "x"), _summary(Z, "x")) == "environment-specific"
    assert outcome(_summary("not determined", "x"), _summary(P, "x")) == "not determined"
    assert outcome({}, _summary(P, "x")) == "not determined"


def _item(item_set="failure", iid="x2_test_1_0"):
    from wf.research import x1

    t = {"id": iid, "env": "textworld", "game_id": "tw/test/1", "item_set": item_set, "pair_id": "x2_test_1_0",
         "task_line": "Your task is to: put the apple on the dresser.",
         "swapped_task_line": "Your task is to: put the brush on the dresser.", "goal_object": "apple",
         "swapped_goal_object": "brush", "action": "take apple from table", "history_text": HIST,
         "candidates": {"o_plus": "You take the apple from the table.", "o_minus": "You can't see any such thing."},
         "role": "intermediate", "failure_reason": "away_from_receptacle", "goal_mentions": 1, "swap_mentioned": True}
    t["item_hash"] = x1.item_hash(t)
    return t


def test_prompts_layout():
    from wf.research.x2 import prompts

    t = _item()
    m = prompts.arm_messages(t, "aligned")
    assert m[0]["content"] == prompts.SYSTEM and len(m) == 8
    assert m[-1]["content"].endswith("Next observation:") and "put the apple on the dresser" in m[-1]["content"]
    sw = prompts.arm_messages(t, "swapped")[-1]["content"]
    assert "put the brush on the dresser" in sw and sw.replace("brush", "apple", 1) == m[-1]["content"]
    ab = prompts.arm_messages(t, "absent")[-1]["content"]
    assert prompts.NEUTRAL_LINE in ab
    yn = prompts.arm_messages(t, "yn_aligned")[-1]["content"]
    assert yn.endswith("Answer:") and "You can't see any such thing." in yn


def test_mock_scoring(tmp_path, monkeypatch):
    from wf.research.x2 import score

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs_mock"))
    rows = [_item("failure"), {**_item("twin", "x2s_test_1_0")}]
    from wf.research import x1
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    sha = x1._sha(p)
    assert score.main(["--model", "llama3.1-8b", "--items", str(p), "--items-sha", sha, "--out-root", str(tmp_path)]) == 0
    sp = tmp_path / "runs/chat/llama3.1-8b/scores.jsonl"
    assert len(sp.read_text().splitlines()) == 2 * len(x1.ARMS)


def test_world_build_and_items(tmp_path):
    pytest.importorskip("textworld", reason="TextWorld engine not installed")
    from wf.research.x2.items import build_world

    r = build_world(1, tmp_path)
    sets = {it["item_set"] for it in r["items"]}
    assert not r["rejected"]
    for it in r["items"]:
        assert F.mention_count(it["history_text"], it["goal_object"]) == it["goal_mentions"]
        if it["item_set"] in ("failure", "mfail") and it["role"] == "intermediate":
            assert F.failure_determined(it["history_text"], it["action"]) == "away_from_receptacle"
        if it["item_set"] == "twin":
            assert F.success_determined(it["history_text"], it["action"])
    assert "failure" in sets
