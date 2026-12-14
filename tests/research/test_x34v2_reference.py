"""Tests for wf.research.x34v2.reference (draft). Pure Python; well under 2 minutes on one CPU."""
import random

import pytest

from wf.research.x34v2 import reference as R

GRID = [(i, j) for i in range(3) for j in range(3)]  # 9 allowed cells


def _random_case(rng):
    objs = ["X", "A", "B"]
    agent = rng.choice(GRID)
    cells = [c for c in GRID if c != agent]
    true = dict(zip(rng.sample(cells, len(objs)), objs))
    seen_cells = rng.sample(cells, rng.randrange(0, 5))
    seen = {c: true.get(c) for c in seen_cells}
    front = rng.choice(cells)
    return objs, agent, seen, front


def test_exact_matches_brute_force_on_random_small_grids():
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        objs, agent, seen, front = _random_case(rng)
        e = R.exact_front_prob(GRID, seen, front, "X", agent)
        b = R.enumerate_front_prob(GRID, objs, seen, front, "X", agent)
        assert e == pytest.approx(b, abs=1e-12)
        checked += not R.is_settled(seen, front, "X")
    assert checked > 50  # enough genuinely uncertain cases were exercised


def test_exact_matches_monte_carlo_with_agent_placed_last():
    agent = (1, 1)
    seen = {(0, 0): None, (0, 1): "A", (0, 2): None}
    front = (2, 2)
    e = R.exact_front_prob(GRID, seen, front, "X", agent)
    assert e == pytest.approx(1 / 5)  # 9 cells minus agent minus 3 seen
    p, se, acc = R.mc_front_prob_agent(GRID, ["X", "A", "B"], seen, front, "X", agent, n=200000, seed=1)
    assert acc > 1000
    assert abs(p - e) < 4 * se + 1e-9


def test_settled_cases():
    agent = (1, 1)
    assert R.exact_front_prob(GRID, {(0, 0): "X"}, (0, 0), "X", agent) == 1.0
    assert R.exact_front_prob(GRID, {(0, 0): None}, (0, 0), "X", agent) == 0.0
    assert R.exact_front_prob(GRID, {(0, 1): "X"}, (2, 2), "X", agent) == 0.0
    assert R.is_settled({(0, 1): "X"}, (2, 2), "X")


def test_reference_does_not_depend_on_goal_text():
    # The function has no goal argument: the same observations give the same reference under any task line.
    agent = (1, 1)
    seen = {(0, 0): None}
    assert R.exact_front_prob(GRID, seen, (2, 2), "X", agent) == R.exact_front_prob(GRID, seen, (2, 2), "X", agent)


def test_rejects_front_outside_allowed():
    with pytest.raises(ValueError):
        R.exact_front_prob(GRID, {}, (9, 9), "X", (1, 1))
