"""Planted tests. These use no archived score records."""
import gzip
import json

import numpy as np
import pytest

import ranking as r
import ranking_loader as loader


def toy(ref, new, labels=(True, False, False, False, False), costs=(0, 1, 1, 1, 1), tau=0):
    data = r.anonymous(np.array([labels], bool), np.array([costs]), np.array([ref], float),
                       np.array([new], float), tau)
    return data, r.summarize(data, np.array([0]), np.ones((10, 1)))


def test_compensation_and_stable_choice():
    d, m = toy([3, 2, 4, 1, 0], [3, 4, 2, 1, 0])
    p, s = m["primary"], m["supporting"]
    assert p["turnover"]["value"] == .5 and s["discrimination_change"]["value"] == 0
    assert s["corruption"]["value"] == s["correction"]["value"] == .25
    assert d["changed"] == [False] and d["shift"] == ["changed_order"]
    for pop in ("unchanged", "unchanged_neutral_success"):
        v = m["mixed"][pop]
        assert v["unchanged_strict_with_turnover"]["total"]["menus"] == 1
        for key in ("strict_reversal", "both", "turnover", "any_mixed_sign_change"):
            assert v["within_unchanged_half"][key]["total"]["menus"] == 1


def test_ties_and_grid():
    _, m = toy([2, 2, 1, 3, 0], [2, 1, 2, 3, 0])
    assert m["pair_tables"]["mixed"] == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]
    assert m["primary"]["turnover"]["numerator"] == 2
    assert m["grid"]["turnover"]["numerator"] == 0
    _, m = toy([1, 2, 3, 4, 5], [1, 1, 3, 4, 5])
    assert m["primary"]["turnover"]["value"] == 0
    assert m["order"]["tie_transition"]["numerator"] == 1
    d, m = toy([1, 1+r.GRID, 3, 4, 5], [1, 0, 3, 4, 5])
    assert m["grid"]["mixed_coverage"]["numerator"] == 3
    assert m["grid"]["menus"]["unresolved"]["total"]["menus"] == 1


def test_common_shift_harm_cutoff_and_fallback():
    d, m = toy([1, 3, -2, -3, -4], [0, 2, -3, -4, -5])
    assert d["shift"] == ["common_nonzero"] and d["cutoff_tie"] == [True]
    assert m["primary"]["harm_preserved"]["value"] == 1
    assert m["supporting"]["regret_preserved"]["value"] == 1
    assert m["supporting"]["regret_changed_order"]["value"] == 0
    assert m["grid"]["harms_prefix_tie"]["menus"] == 1
    d, _ = toy([-1, 0, -2, -3, -4], [-2, 1, -3, -4, -5])
    assert d["fallback"] == [True] and d["ok"] == [True] and d["fallback_new"] == [False]
    assert d["shift"] == ["unequal_preserved"]


def test_feasible_maxima_and_distractor():
    d, m = toy([1, 1, 2, 3, 4], [0, 2, 3, 4, 5], (1, 1, 0, 0, 0))
    assert d["top"] == ["overlap_unequal"] and d["tied0"] == [True]
    assert m["supporting"]["regret_change"]["value"] == 1
    assert m["decisions"]["total"]["harm"]["menus"] == 0
    d, m = toy([2, 1, 2, 3, 4], [1, 2, 2, 3, 4], (1, 1, 0, 0, 0))
    assert d["top"] == ["disjoint"] and m["supporting"]["changed_unique_top"]["value"] == 1


@pytest.mark.parametrize("label", [0, 1])
def test_single_label_and_all_tied(label):
    d, m = toy([1]*5, [1]*5, [label]*5)
    assert d["top"] == ["equal" if label else "undefined"]
    assert m["primary"]["turnover"]["value"] is None
    assert m["order"]["reversal_given_strict"]["value"] is None
    assert m["order"]["all_tied_neutral"]["menus"] == 1
    assert d["shift"] == ["identical"]


def test_game_weights_and_suppression():
    num, den = np.array([4, 0, 1]), np.array([4, 6, 4])
    games = np.array([0, 1, 1])
    weights = np.array([[2, 1], [0, 3], [1, 2]])
    expected = []
    for row in weights:
        repeated = np.repeat(np.arange(len(games)), row[games])
        expected.append(num[repeated].sum() / den[repeated].sum())
    np.testing.assert_array_equal(r.sample_ratios(num, den, games, weights), expected)
    assert r.estimate(num, den, games, weights)["value"] == 5/14
    assert r.estimate(num, den, games, weights)["ci"] is None
    z = r.estimate(np.zeros(6, int), np.ones(6, int), np.arange(6), r.draw_counts(6, 10))
    assert "zero spread" in z["suppressed"] and z["ci"] is None
    z = r.estimate(np.array([1, 0]), np.array([1, 0]), np.arange(2), weights)
    assert z["valid_draws"] == 2 and "insufficient valid draws" in z["suppressed"]


def test_excluded_and_omitted_payloads_never_decoded():
    pack = gzip.compress(b'{"state_id": "s", "game_id": "b", "partition": "confirmatory", INVALID\n')
    assert loader.allowed_menus(pack, {"a"}).works.size == 0
    parts = {"a": "confirmatory", "b": "confirmatory", "c": "qual"}
    keys = {c: ("a", "s", "0", c, 0, 0) for c in loader.CONDS}
    menus = loader.Menus(np.array([0]), np.ones((1, 1), bool), keys, dict.fromkeys(keys, "p"), None)
    rows = [b'{"game_id": "b", "partition": "confirmatory", INVALID',
            b'{"game_id": "c", "partition": "qual", INVALID']
    for c in keys:
        payload = json.dumps(dict(game_id="a", partition="confirmatory", model="m", key=c,
                                  cond=c, prompt_sha="p", state_id="s", cand_id="0", L=1)).encode()
        rows.append(payload.replace(b'"L": 1', b'INVALID') if c == "blind" else payload)
    shard = b"\n".join(rows)
    allowed = loader.authorized_rows([shard], "m", {"a"}, parts, menus)
    assert len(loader.read_scores(allowed, (1, 1))) == 3
    for bad in (shard.replace(b'"p"', b'"x"'), shard + b"\n" + rows[-1]):
        with pytest.raises(ValueError):
            loader.authorized_rows([bad], "m", {"a"}, parts, menus)


def test_regret_checks():
    good = dict(ctg=2, cands=[dict(works=True, ctg_before=2, ctg_after=1, regret=0),
                               dict(works=False, ctg_before=2, ctg_after=2, regret=1)])
    assert loader.valid_regrets(good) == [0, 1]
    for change in (dict(ctg_after=2, regret=1), dict(ctg_before=3), dict(regret=False),
                   dict(ctg_after=0), dict(works=False), dict(regret=-1)):
        with pytest.raises(ValueError):
            loader.valid_regrets(dict(ctg=2, cands=[good["cands"][0] | change, good["cands"][1]]))
