"""Unit and regression tests for wf.research.ds.audit (score-free exposure audit)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from wf.research.ds import audit as A
from wf.research.hc import alf_oracle as O
from wf.research.hcx import belief as B


def _toy_game(kind: str = "simple") -> O.Game:
    return O.Game(
        key="toy_0",
        kind=kind,
        goal="mug",
        target="coffeemachine",
        rtype={"cabinet 1": "cabinet", "cabinet 2": "cabinet", "countertop 1": "countertop",
               "coffeemachine 1": "coffeemachine", "desk 1": "desk"},
        openable={"cabinet 1": True, "cabinet 2": True, "countertop 1": False,
                  "coffeemachine 1": False, "desk 1": False},
        objs=(("mug", ("cabinet 1",)), ("plate", ("countertop 1",)), ("desklamp", ("desk 1",))),
        lamp_at=frozenset({"desk 1"}),
        coloc={},
    )


def test_classify_precedence_and_info_vs_commit():
    G = _toy_game()
    st = O.HiddenState(
        loc="countertop 1",
        opened=set(),
        held=None,
        held_name=None,
        objs=[O.Obj("mug", frozenset({"cabinet 1"})), O.Obj("plate", frozenset({"countertop 1"})),
              O.Obj("desklamp", frozenset({"desk 1"}))],
        observed={("countertop 1", "countertop", ("plate 1",))},
        lamp_on=False,
    )
    acts = ["go to cabinet 1", "go to countertop 1", "open cabinet 1", "look", "take plate 1 from countertop 1"]
    k = B.know_of(G, st, acts)

    cls_go_unexp, _, exp_go_unexp = A.classify(G, k, "go to cabinet 1")
    assert cls_go_unexp == "info" and exp_go_unexp is True

    cls_revisit, _, exp_rev = A.classify(G, k, "go to countertop 1")
    assert cls_revisit == "revisit" and exp_rev is False

    cls_look, _, exp_look = A.classify(G, k, "look")
    assert cls_look == "irrelevant" and exp_look is False


def test_reply_shows_and_hidden_reveal():
    assert A.reply_shows("You open the cabinet 1. The cabinet 1 is open. In it, you see a mug 1.", "mug") is True
    assert A.reply_shows("You open the cabinet 2. The cabinet 2 is open. In it, you see nothing.", "mug") is False
    assert A.reply_shows("You arrive at cabinet 1. The cabinet 1 is closed.", "mug") is None

    G = _toy_game()
    st = O.HiddenState(
        loc="cabinet 1",
        opened=set(),
        held=None,
        held_name=None,
        objs=[O.Obj("mug", frozenset({"cabinet 1"})), O.Obj("plate", frozenset({"countertop 1"})),
              O.Obj("desklamp", frozenset({"desk 1"}))],
        observed=set(),
        lamp_on=False,
    )
    k = B.know_of(G, st, ["open cabinet 1", "go to cabinet 2"])
    assert A.reveal_receptacle(G, st, "open cabinet 1") == "cabinet 1"
    assert A.reveal_receptacle(G, st, "go to cabinet 2") is None  # closed -> go to doesn't reveal contents
    assert A.hidden_reveal(G, st, k, "cabinet 1", 1, 0) == (True, None)
    assert A.hidden_reveal(G, st, k, "cabinet 2", 1, 0) == (False, None)


def test_priors_legit_ordering_and_existence_guarantee():
    train = [
        {"object_target": "mug", "toggle_target": "", "task_type": "pick_and_place_simple",
         "objects": [{"type": "mug", "in": ["cabinet 1"]}, {"type": "plate", "in": ["countertop 1"]}],
         "receptacles": {"cabinet 1": {"type": "cabinet"}, "cabinet 2": {"type": "cabinet"},
                         "countertop 1": {"type": "countertop"}}},
        {"object_target": "apple", "toggle_target": "", "task_type": "pick_and_place_simple",
         "objects": [{"type": "apple", "in": ["countertop 1"]}],
         "receptacles": {"cabinet 1": {"type": "cabinet"}, "countertop 1": {"type": "countertop"},
                         "fridge 1": {"type": "fridge"}}},
    ]
    P = A.Priors(train)
    assert P.q_task("mug", "cabinet") >= P.all.q("mug", "cabinet")
    _, pi = P.pres("mug")
    assert abs(pi - 0.5) < 1e-9


def test_metrics_and_table_if_built():
    mpath = Path("notes/research/DS/ds_exposure_metrics.json")
    if not mpath.exists():
        pytest.skip("ds_exposure_metrics.json not yet built")
    m = json.loads(mpath.read_text())
    assert m["score_free"] is True
    assert m["exposure"]["n_states"] == 2973
    assert m["exposure"]["n_games"] == 134
    val = m["validation"]
    assert val["action_order_ok"] == 2973
    assert val["outcome_agree"] == val["outcome_checked"] == 134
    assert val["cand_state_equal"] == val["cand_working"]
    assert val["reveal_goal_agree"] == val["reveal_goal_checked"]
    assert val["reveal_new_goal_agree"] == val["reveal_new_goal_checked"]
    rows = A.read_table(Path(m["table_path"]))
    assert len(rows) == 2973
