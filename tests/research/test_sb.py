"""PA-SB (Paper A state and belief): prompts, units, statements, the practice gate and planted-effect tests of the
analysis. CPU only, no TextWorld, no model."""
from __future__ import annotations

import numpy as np
import pytest

from wf.research.sb import analysis as A
from wf.research.sb import gate as G
from wf.research.sb import prompts as P
from wf.research.sb import simulate as S
from wf.research.sb.items import statement


def _item(cond="k2", member="failure", w=0):
    return {"id": f"w{w}_{cond}_{member[0]}", "condition": cond, "item_set": member, "world_seed": w,
            "pair_id": f"w{w}_{cond}", "game_id": f"g{w}", "receptacles": {"H": "box", "K": "bin", "M": "crate", "L": "desk"},
            "history_text": "-= Study =-\nYou are in the study.\nYour task is to: put the pen in the box.\n> open box\n"
                            "You open the box.", "statement": statement(cond, member, {"H": "box", "K": "bin"}, "H_first"),
            "action": "insert pen into box", "task_line": "Your task is to: put the pen in the box.",
            "swapped_task_line": "Your task is to: put the cup in the box."}


def test_statements_same_characters_within_pair():
    ro = {"H": "box", "K": "bin"}
    for cond in ("stated", "inference"):
        for order in ("H_first", "K_first"):
            s, f = statement(cond, "success", ro, order), statement(cond, "failure", ro, order)
            assert s != f and sorted(s) == sorted(f)
    assert statement("k4", "success", ro, "H_first") == ""
    assert "The box is open" in statement("stated", "success", ro, "H_first")
    assert "The bin is closed, not open" in statement("inference", "success", ro, "H_first")


def test_units_practice_neutral_only_and_counts():
    for cond in ("stated", "inference", "k1", "k8"):
        t = _item(cond)
        assert all(u[1] == "neutral" for u in P.units(t, "practice"))
    k = _item("k4")
    assert len(P.units(k, "practice")) == 1 + 8
    assert len(P.units(k, "eval", "minimal")) == 3 + 8 + 4
    assert len(P.units(k, "eval", "preferred")) == 3 + 8 + 8
    assert len(P.units(_item("stated"), "eval")) == 3 + 2
    assert len(P.units(_item("inference"), "eval")) == 3
    assert P.units(k, "eval", studies=("s1",)) == [("O", ln, None) for ln in P.LINES]


def test_messages_replace_task_line_and_place_statement():
    t = _item("stated", "success")
    m = P.messages(t, "neutral", "O")
    last = m[-1]["content"]
    assert P.NEUTRAL_LINE in last and "put the pen" not in last
    assert last.index("Known state:") < last.index("Action: insert pen into box")
    fc = P.messages(_item("k1"), "aligned", "FC", "closed_first")[-1]["content"]
    assert "Action:" not in fc and "A. closed\nB. open" in fc
    assert "Action: insert" in P.messages(_item("k1"), "swapped", "FCA", "open_first")[-1]["content"]
    assert P.answers("FC") == ("A", "B") and P.answers("O") == ("Yes", "No")
    assert len(P.fewshot()) == 3


def test_readouts_orient_forced_choice_orders():
    rows = [{"id": "i", "query": "FC", "line": "neutral", "order": "open_first", "L": 2.0},
            {"id": "i", "query": "FC", "line": "neutral", "order": "closed_first", "L": -4.0},
            {"id": "i", "query": "YNO", "line": "neutral", "order": None, "L": 1.0},
            {"id": "i", "query": "YNC", "line": "neutral", "order": None, "L": 3.0}]
    r = A.readouts(rows)["i"]
    assert r["FC|neutral"] == pytest.approx(3.0) and r["FC1|neutral"] == 2.0 and r["FC2|neutral"] == 4.0
    assert r["YN"] == pytest.approx(-1.0) and r["YN_yesbias"] == pytest.approx(2.0)


def test_practice_gate_releases_on_competent_and_refuses_degenerate():
    its = S.items(48)
    good = S.rows(its, S.SCENARIOS["strong ladder"], 0.0, 1.0, seed=0)
    prac = [r for r in good if r["line"] == "neutral" and r["query"] in ("O", "FC", "FCA", "YNO", "YNC", "INFP", "INFN")]
    prac = [r for r in prac if r["query"] != "FCA" or r["condition"].startswith("k")]
    prac = [r for r in prac if r["condition"] in ("k1", "k2", "k4", "k8") or r["query"] in ("O", "FC")]
    prac = [r for r in prac if r["condition"] != "inference" or r["query"] == "O"]
    for r in prac:
        r["unit"] = P.unit_key((r["query"], r["line"], r["order"]))
    g = G.practice_gate(its, prac)
    assert g["complete"] and g["pass_s1"] and g["pass_s2"]
    yes = [{**r, "L": abs(r["L"]) + 1} for r in prac]  # "Yes"/"A" to everything
    g2 = G.practice_gate(its, yes)
    assert not g2["pass_s1"] and not g2["pass_s2"]


@pytest.mark.parametrize("effect,want_fail,want_d", [
    ("hint (vanishes)", "vanishes on registered items", "smaller on registered failures"),
    ("override (persists)", "persists on registered failures", None),
])
def test_planted_effects_recovered(effect, want_fail, want_d):
    its = S.items(120)
    gr, gu = S.EFFECTS[effect]
    r = A.analyse_model(its, S.rows(its, S.SCENARIOS["moderate ladder"], gr, gu, g_sd=1.5, seed=1), ("s1", "s2"), 200)
    rd = r["readings"]
    assert rd["T1"]["label"] == "registration declines with distance"
    assert rd["R_fail"]["label"] == want_fail
    if want_d:
        assert rd["D_fail"]["label"] == want_d
    else:
        assert rd["D_fail"]["label"] != "smaller on registered failures"


def test_low_competence_is_not_assessable_and_flat():
    its = S.items(120)
    r = A.analyse_model(its, S.rows(its, S.SCENARIOS["W3_like (2% from history)"], 2.0, 2.0, seed=2), ("s1", "s2"), 100)
    rd = r["readings"]
    assert rd["R_fail"]["label"].startswith("not assessable")
    assert rd["T1"]["label"] in ("flat", "not determined")


def test_study_not_released_blocks_registration_tests():
    its = S.items(40)
    r = A.analyse_model(its, S.rows(its, S.SCENARIOS["strong ladder"], 0, 1, seed=3), ("s1",), 20)
    assert all(v["label"].startswith("not assessable") for v in r["readings"].values())


def test_holm_and_auc():
    assert A.auc([2, 3], [0, 1]) == 1.0 and A.auc([1], [1]) == 0.5
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert np.isnan(A.p_one_sided(np.array([np.nan]), "pos"))
