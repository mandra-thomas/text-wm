"""Tests of the Paper A CPU pre-work helpers (scripts/research/paperA_cpu_prework.py). No data needed; well under 2 min."""
import importlib.util
import os

import numpy as np

_P = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "research", "paperA_cpu_prework.py")
_spec = importlib.util.spec_from_file_location("paperA_cpu_prework", _P)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

OPEN = "You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, and a drawer 1."
TASK = "Your task is to: put some mug on countertop."


def hist(*steps):
    out = [OPEN, TASK]
    for a, o in steps:
        out += [f"> {a}", o]
    return "\n".join(out)


def test_kind_mapping():
    assert M.kind_of("contents_or_open_state") == "visible"
    assert M.kind_of("away_from_receptacle") == M.kind_of("away_from_receptacle_never_moved") == "location"
    assert M.kind_of("hands_full") == M.kind_of("not_holding_object") == "holding"
    assert M.kind_of(None) is None


def test_lag_location():
    h = hist(("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is closed."),
             ("open cabinet 1", "You open the cabinet 1. The cabinet 1 is open. In it, you see nothing."),
             ("look", "You are facing the cabinet 1."))
    # arrival is observation 1 of 4 (opening, arrive, open, look): 3 observations back
    assert M.lag_of(h, "take mug 1 from drawer 1", "away_from_receptacle") == 3
    assert M.lag_of(hist(), "take mug 1 from drawer 1", "away_from_receptacle_never_moved") == 1
    h2 = hist(("inventory", "You are not carrying anything."))
    assert M.lag_of(h2, "take mug 1 from drawer 1", "away_from_receptacle_never_moved") == 2


def test_lag_visible():
    h = hist(("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is closed."),
             ("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed."),
             ("go to cabinet 1", "You arrive at cabinet 1. The cabinet 1 is closed."))
    assert M.lag_of(h, "take mug 1 from cabinet 1", "contents_or_open_state") == 1
    h = hist(("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1."),
             ("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed."))
    assert M.lag_of(h, "take mug 1 from countertop 1", "contents_or_open_state") == 2


def test_lag_holding():
    h = hist(("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1."),
             ("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."),
             ("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed."))
    assert M.lag_of(h, "take mug 1 from drawer 1", "hands_full") == 2
    assert M.lag_of(h, "move mug 1 to drawer 1", "not_holding_object") is None


def test_bins():
    assert [M.bin_of(x, M.LAG_BINS) for x in (1, 2, 3, 4, 5, 8, 9, 30)] == ["1", "2", "3-4", "3-4", "5-8", "5-8", "9+", "9+"]


def test_boot_deterministic_and_weights():
    g = ["a", "a", "b", "c"]
    w1, w2 = M.Boot(g).weights(g), M.Boot(g).weights(g)
    assert np.array_equal(w1, w2)
    assert w1.shape == (M.N_BOOT, 4)
    assert np.all(w1[:, 0] == w1[:, 1])  # items of one game move together
    assert np.allclose(w1.sum(axis=1) > 0, True)


def test_wslope_recovers_slope():
    x = np.arange(10.0)
    y = 2 * x + 1
    w = np.ones((3, 10))
    assert np.allclose(M.wslope(x, y, w), 2.0)


def test_readings():
    s = {"ci95": [0.6, 1.0], "ci90": [0.65, 0.95]}
    assert M.read_threshold(s, 0.5, "pos", "neg", "eq", above=0.5) == "pos"
    s = {"ci95": [-0.6, 0.6], "ci90": [-0.4, 0.4]}
    assert M.read_threshold(s, 0.5, "pos", "neg", "eq") == "eq"
    s = {"ci95": [-1.0, -0.1], "ci90": [-0.9, -0.2]}
    assert M.read_threshold(s, 0.5, "pos", "neg", "eq") == "neg"
    s = {"ci95": [-1.0, 0.9], "ci90": [-0.9, 0.8]}
    assert M.read_threshold(s, 0.5, "pos", "neg", "eq") == "not determined"
    assert M.read_slope({"ci95": [-0.2, 0.2]}) == "does not follow"
    assert M.read_slope({"ci95": [0.1, 0.9]}) == "follows the index"


def test_lag_location_look_counts_as_position():
    # the collector's history_facts treats a repeated room description (after "look") as position information
    h = hist(("look", "You are in the middle of a room. Looking quickly around you, you see a cabinet 1."))
    assert M.lag_of(h, "take mug 1 from drawer 1", "away_from_receptacle_never_moved") == 1


def test_settling_lags_finds_all_facts():
    h = hist(("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed."),
             ("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1."),
             ("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."))
    got = M.settling_lags(h, "take mug 1 from drawer 1")
    assert set(got) == {"location", "holding", "visible"}
    assert got == {"location": 2, "holding": 1, "visible": 3}
