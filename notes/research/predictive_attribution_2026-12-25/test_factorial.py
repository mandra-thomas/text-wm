from itertools import product

from factorial import choose, diagnose, replay


def test_rank_one_still_records_change_in_acceptance():
    label, before, after, *_ = diagnose([True, False], [False, False], [True, False], [0, 1])
    assert (label, before, after) == ("newly induced fallback", 0, 0)


def test_dual_crossing_has_one_mechanism():
    before, after = [False, True, False], [True, False, False]
    result = diagnose(before, after, [False, True, False], [1, 0, 1])
    assert result[:4] == ("infeasible-action inflation", 1, 0, True)


def test_minimal_coalition_for_target_cost():
    before, after = [True, True, False], [False, False, True]
    _, _, _, _, _, p, minimum = diagnose(before, after, [True, True, False], [0, 0, 1])
    assert p["reference"]["cost"] == 0
    assert minimum["reach objective cost"] == 3


def test_four_cell_interaction_and_tie():
    row = {"scores": {"m": {"r": [0, 3], "g": [2, 3]}}, "cost": [1, 0], "works": [False, True]}
    r = replay(row, "m", "g", "r", {"r": 0, "g": 2})
    assert r["term"] == dict(score=1, threshold=0, interaction=-1, total=0,
                             symmetric_score=.5, symmetric_threshold=-.5)


def test_pivotal_count_exhaustively_for_two_rank_menus():
    masks = list(product((False, True), repeat=2))
    for before, after in product(masks, repeat=2):
        _, a, b, _, _, p, minimum = diagnose(before, after, [False, True], [1, 0])
        assert choose(before) == int(not before[0] and before[1])
        assert choose(after) == int(not after[0] and after[1])
        if a != b:
            assert minimum["reach objective cost"] in (1, 2)
            assert p["reference"]["cost"] > 0 or minimum["reach objective cost"] == 2
