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
    assert len(P.units(k, "eval", "core")) == 3 + 8 + 4
    assert len(P.units(k, "eval", "full")) == 3 + 8 + 8
    assert len(P.units(_item("stated"), "eval")) == 3 + 4
    assert len(P.units(_item("inference"), "eval")) == 3 + 4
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


def _practice_rows(its, rows):
    want = {(t["id"], P.unit_key(u)) for t in its for u in P.units(t, "practice")}
    return [r for r in rows if (r["id"], r["unit"]) in want]


def test_practice_gate_releases_on_competent_and_refuses_degenerate():
    its = S.items(48)
    prac = _practice_rows(its, S.rows(its, S.SCENARIOS["strong ladder"], 0.0, 1.0, seed=0))
    g = G.practice_gate(its, prac)
    assert g["complete"] and g["pass_s1"] and g["pass_s2"]
    yes = [{**r, "L": abs(r["L"]) + 1} for r in prac]  # "Yes"/"A" to everything
    g2 = G.practice_gate(its, yes)
    assert not g2["pass_s1"] and not g2["pass_s2"]
    leak = prac + [{**prac[0], "line": "aligned", "unit": "O|aligned|-"}]
    assert not G.practice_gate(its, leak)["pass"]


def _labels(rho, **kw):
    its = S.items(160)
    r = A.analyse_model(its, S.rows(its, rho, seed=kw.pop("seed", 1), g_sd=1.5, **kw), ("s1", "s2"), 120)
    return {k: v["label"] for k, v in r["readings"].items()}, r


@pytest.mark.parametrize("effect,want_fail,want_d", [
    ("hint (vanishes)", "vanishes on registered items", "smaller on registered failures"),
    ("override (persists)", "persists on registered failures", None),
])
def test_planted_effects_recovered(effect, want_fail, want_d):
    gr, gu = S.EFFECTS[effect]
    lab, _ = _labels(S.SCENARIOS["moderate ladder"], g_reg=gr, g_unreg=gu)
    assert lab["T1"] == "registration declines with distance"
    assert lab["R_fail"] == want_fail
    assert (lab["D_fail"] == want_d) if want_d else lab["D_fail"] != "smaller on registered failures"


def test_content_prior_does_not_create_registration():
    """Review item 1: a confident 'closed' prior on untracked items, no tracking at k4 and k8."""
    rho = {"stated": 0.9, "inference": 0.5, "k1": 0.8, "k2": 0.6, "k4": 0.0, "k8": 0.0}
    lab, r = _labels(rho, g_reg=0.0, g_unreg=2.0, prior=0.5)
    assert r["estimates"]["registered_share|k8"]["est"] == 0.0
    assert lab["R_fail"] == "vanishes on registered items"


def test_distance_only_effect_is_not_a_registration_effect():
    """Review item 2: the goal effect depends on distance only."""
    lab, _ = _labels(S.SCENARIOS["moderate ladder"], g_reg=0.0, g_unreg=0.0, g_by_cond=S.DISTANCE_ONLY)
    assert lab["D_fail"] != "smaller on registered failures"
    assert lab["R_fail"] != "vanishes on registered items"


def test_floor_and_ceiling_are_not_flat():
    for v in (0.0, 0.99):
        lab, _ = _labels({c: v for c in S.CONDS}, g_reg=0.0, g_unreg=2.0)
        assert lab["T1"].startswith("not assessable")


def test_low_competence_is_not_assessable():
    lab, _ = _labels(S.SCENARIOS["W3_like (2% from history)"], g_reg=2.0, g_unreg=2.0, seed=2)
    assert lab["R_fail"].startswith("not assessable") and lab["R_succ"].startswith("not assessable")


def test_study_not_released_blocks_registration_tests():
    its = S.items(40)
    r = A.analyse_model(its, S.rows(its, S.SCENARIOS["strong ladder"], 0, 1, seed=3), ("s1",), 20)
    assert all(v["label"].startswith("not assessable") for v in r["readings"].values())


def test_holm_and_auc():
    assert A.auc([2, 3], [0, 1]) == 1.0 and A.auc([1], [1]) == 0.5
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert np.isnan(A.p_one_sided(np.array([np.nan]), "pos"))
