"""W2s unit tests (ICE, train environment; no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from wf.research.w2s import modify as M  # noqa: E402


def test_list_roundtrip():
    for o in ("You arrive at shelf 1. On the shelf 1, you see nothing.",
              "You open the drawer 1. The drawer 1 is open. In it, you see a watch 1.",
              "You arrive at toilet 1. On the toilet 1, you see a spraybottle 3, and a toiletpaper 3.",
              "You arrive at desk 1. On the desk 1, you see a box 1, a creditcard 3, and a newspaper 2."):
        h, items, _ = M.split_list(o)
        assert M.render_list(h, items) == o
    assert M.split_list("You pick up the mug 1 from the desk 1.") is None


def _traj():
    first = "You are in the middle of a room. Looking quickly around you, you see a desk 1, a shelf 1.\nYour task is to: put a mug in shelf."
    steps = [
        {"action": "go to desk 1", "obs": "You arrive at desk 1. On the desk 1, you see a book 2, a mug 1, a pen 3, and a vase 1.", "fail": False},
        {"action": "take mug 1 from desk 1", "obs": "You pick up the mug 1 from the desk 1.", "fail": False},
        {"action": "go to shelf 1", "obs": "You arrive at shelf 1. On the shelf 1, you see a cd 1.", "fail": False},
        {"action": "move mug 1 to shelf 1", "obs": "You move the mug 1 to the shelf 1.", "fail": False},
    ]
    return {"id": "t0", "first_obs": first, "task_line": first.split("\n")[1], "goal_object": "mug", "steps": steps}


def test_broken_and_sham_differ_only_as_designed():
    e = _traj()
    el = M.eligible(e)
    assert [x["step"] for x in el] == [1] and el[0]["edits"] == [(0, 1)]
    b = M.apply(e, el, "broken", 7)
    s = M.apply(e, el, "sham", 7)
    assert b["steps"][0]["obs"] == "You arrive at desk 1. On the desk 1, you see a book 2, a pen 3, and a vase 1."
    hs, items_s, _ = M.split_list(s["steps"][0]["obs"])
    assert len(items_s) == 3 and "a mug 1" in items_s  # one never-acted item removed, the taken type kept
    for x in (b, s):
        assert [y["action"] for y in x["steps"]] == [y["action"] for y in e["steps"]]
        assert [y["fail"] for y in x["steps"]] == [y["fail"] for y in e["steps"]]
        assert x["steps"][1:] == e["steps"][1:] and x["first_obs"] == e["first_obs"]
    assert e["steps"][0]["obs"].endswith("vase 1.")  # the input is not modified in place
    assert M.cue_table([b])["not_listed_before"] == {"n": 1, "success": 1.0}
    assert M.cue_table([s])["listed_before"] == {"n": 1, "success": 1.0}


def test_ineligible_when_mentioned_outside_a_list_or_in_an_action():
    e = _traj()
    e["steps"].insert(0, {"action": "examine mug 1", "obs": "This is a mug 1.", "fail": False})
    assert M.eligible(e) == []


def test_readings_and_planted():
    import W2s_analysis as Z

    for lo, hi, want in ((-0.1, 0.3, "removed: mostly the shortcut"), (0.7, 1.2, "kept: not the shortcut (at most a third removed)"),
                         (0.4, 0.6, "partly the shortcut"), (1.4, 2.0, "increased"), (0.1, 0.6, "reduced by at least a third, size not determined"),
                         (0.4, 1.1, "less than two thirds removed, size not determined"), (0.1, 0.9, "not determined")):
        assert Z.reading({"bounded": True, "lo": lo, "hi": hi}) == want
    assert Z.planted() == 0
