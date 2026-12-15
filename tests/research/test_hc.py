"""Tests for the harm-causal modules (no archive needed; seconds)."""
from __future__ import annotations

import numpy as np

from wf.research.hc import alf_oracle as O
from wf.research.hc import alf_harm as H


def _game(kind="simple"):
    rt = {"drawer 1": "drawer", "desk 1": "desk", "shelf 1": "shelf", "microwave 1": "microwave", "desk 2": "desk"}
    op = {k: k.startswith("drawer") or k.startswith("microwave") for k in rt}
    objs = [("mug", frozenset({"drawer 1"})), ("pen", frozenset({"desk 1"})), ("mug", frozenset({"desk 2", "shelf 1"}))]
    return O.Game("g", kind, "mug", "shelf" if kind != "look" else "desklamp", rt, op, objs, set())


HIST = ("You are in the middle of a room. Looking quickly around you, you see a desk 1, a desk 2, a drawer 1, "
        "a microwave 1, and a shelf 1.\nYour task is to: put some mug on shelf.")


def test_cost_to_go_simple_and_regret():
    G = _game()
    st = O.replay_history(G, HIST, None)
    # the mug at the desk 2 / shelf 1 shared spot is already on a shelf: the task is satisfied
    assert O.satisfied(G, st)
    G2 = _game()
    G2.objs = [("mug", frozenset({"drawer 1"})), ("pen", frozenset({"desk 1"}))]
    st2 = O.replay_history(G2, HIST, None)
    assert O.cost_to_go(G2, st2) == 5  # go to drawer, open, take, go to shelf, move
    r = O.action_regret(G2, st2, "go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed.", False, None)
    assert r["regret"] == 0
    r = O.action_regret(G2, st2, "go to desk 1", "You arrive at desk 1. On the desk 1, you see a pen 1.", False, None)
    assert r["regret"] == 1
    r = O.action_regret(G2, st2, "take mug 1 from drawer 1", O.NOTHING, False, None)
    assert r["regret"] == 1 and r["c1"] == r["c0"]


def test_heat_chain_counts_open_once():
    G = _game("heat")
    G.objs = [("mug", frozenset({"drawer 1"}))]
    G.target = "drawer"
    st = O.replay_history(G, HIST.replace("put some mug on shelf", "heat some mug and put it in drawer"), "heat")
    # go drawer, open, take, go microwave, heat, go drawer, move (drawer already opened by the plan)
    assert O.cost_to_go(G, st) == 7


def test_feasibility_rules():
    G = _game()
    st = O.replay_history(G, HIST + "\n> go to drawer 1\nYou arrive at drawer 1. The drawer 1 is closed.", None)
    assert O.oracle_feasible(G, st, "take mug 1 from drawer 1") is False
    assert O.oracle_feasible(G, st, "open drawer 1") is True
    assert O.oracle_feasible(G, st, "go to drawer 1") is False
    assert O.oracle_feasible(G, st, "look") is None


def test_role_of():
    G = _game()
    assert H.role_of("take mug 1 from drawer 1", G, HIST) == "GO"
    assert H.role_of("go to shelf 1", G, HIST) == "TT"
    assert H.role_of("go to drawer 1", G, HIST) == "IG"
    seen = HIST + "\n> go to desk 1\nYou arrive at desk 1. On the desk 1, you see a pen 1."
    assert H.role_of("examine desk 1", G, seen) == "NI"
    assert H.role_of("take pen 1 from desk 1", G, seen) == "OO"


def test_holm_and_reading():
    assert H.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    r = {"estimate": 1.0, "ci90": [0.6, 1.4], "p": 0.001, "p_holm": 0.001}
    assert H.reading(r, 0.5).endswith("beyond the margin")
    r = {"estimate": 0.0, "ci90": [-0.1, 0.1], "p": 0.9}
    assert H.reading(r, 0.5) == "no difference"


def test_cell_bootstrap_ratio():
    games = ["a", "b"]
    c = H.Cell(games, [("a", 1.0), ("a", 3.0), ("b", 5.0)])
    assert c.est() == 3.0
    W = np.array([[2.0, 0.0], [1.0, 1.0]])
    assert np.allclose(c.boot(W), [2.0, 3.0])


def test_house_injection_identities():
    from wf.research.hc import house as HH

    k1 = (0, (), ("take", 0, 1))
    k2 = (0, (), ("take", 0, 2))
    al = {k1: np.array([0.8, 0.2]), k2: np.array([0.3, 0.7])}
    ne = {k1: np.array([0.5, 0.5]), k2: np.array([0.4, 0.6])}
    ex = {k1: np.array([1.0, 0.0]), k2: np.array([0.5, 0.5])}
    M = HH.Model(al, ne, ex)
    inj0 = M.INJ(0.0, "key")
    assert abs(inj0[k1][0] - (1 - HH.EPS)) < 1e-12 and abs(inj0[k2][0] - 0.5) < 1e-12
    inj1 = M.INJ(1.0, "key")
    assert abs(HH.logit(inj1[k2][0]) - (HH.logit(0.3) - HH.logit(0.4))) < 1e-9
    rem0 = M.REM(0.0)
    assert all(np.allclose(rem0[k], al[k]) for k in al)
    sc = M.SC("settled+certain")
    assert np.allclose(sc[k1], ne[k1]) and np.allclose(sc[k2], al[k2])


def test_two_object_and_look_tasks():
    G = _game("two")
    G.objs = [("mug", frozenset({"drawer 1"})), ("mug", frozenset({"desk 1"}))]
    st = O.replay_history(G, HIST, None)
    # mug from desk 1 (go, take), shelf (go, move), mug from drawer 1 (go, open, take), shelf (go, move) = 9
    assert O.cost_to_go(G, st) == 9
    L = _game("look")
    L.objs = [("mug", frozenset({"desk 1"})), ("desklamp", frozenset({"desk 2"}))]
    L.lamp_at = {"desk 2"}
    st = O.replay_history(L, HIST, None)
    assert O.cost_to_go(L, st) == 4  # go desk 1, take, go desk 2, use
    st.lamp_on = True
    assert O.cost_to_go(L, st) == 3  # arriving at the lit lamp while holding completes the task


def test_house_cell_removal_and_const():
    from wf.research.hc import house as HH

    k1 = (0, ((("look", 1), frozenset()),), ("take", 0, 1))
    k2 = (0, ((("look", 1), frozenset()),), ("take", 0, 2))
    al = {k1: np.array([0.6, 0.4]), k2: np.array([0.7, 0.3])}
    ne = {k1: np.array([0.5, 0.5]), k2: np.array([0.5, 0.5])}
    ex = {k1: np.array([0.5, 0.5]), k2: np.array([0.4, 0.6])}
    M = HH.Model(al, ne, ex)
    cm = M.cell_mean[("goal", "uncertain", 1)]
    assert abs(cm - np.mean([M.delta[k1], M.delta[k2]])) < 1e-12
    rem = M.REM(1.0)
    assert abs(HH.logit(rem[k1][0]) - (HH.logit(0.6) - cm)) < 1e-9
    inj = M.INJ(1.0, "const")
    assert abs(HH.logit(inj[k2][0]) - (HH.logit(0.4) + M.const_mean["goal"])) < 1e-9
