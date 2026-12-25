import copy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from wf.conditional_forecast import encode
from wf.research.ced_craft.common import Data, MODELS, sha, threshold, validate_row
from wf.research.ced_craft.forecast import donors, geometry
from wf.research.ced_craft.planted import fixture
from forecast import (GAUSS, Pair, cell_means, empirical_independent, features, folds, history_groups,
                      independent_rank, moments, pair_variance, square_root, swap_covariance,
                      two_action_probability, uniforms)


def mass(n):
    return np.ones(n)/n


def test_strict_tie_fallback_and_parent_scalar_replay():
    ref = np.array([[0., -1., 1., -1., -1.]])
    draw = np.array([[0., 0., 0., 0., 0.], [0., -1., -1., 0., 0.], [0., 2., 0., 0., 0.]])
    f = features(ref, ref, draw, mass(3), 0, 0)
    assert_allclose(f[0, :9], geometry(ref[0], 0, 0, draw, mass(3)))
    assert_allclose(f[0, :6], [1/3, 1/3, 1/3, 0, 0, 2/3])
    assert_allclose(f[0, 9], 1/3)


def test_independence_against_all_analytic_ranks():
    from scipy.special import ndtri
    center = np.array([[0., -1., .8, -.2, .3], [-.9, -.1, -.3, -.4, 0.]])
    sd = np.array([0., 1., 0.5, 2., 0.])
    u = uniforms(12)
    g = features(center, center, ndtri(u)*sd, mass(len(u)), 0, 0)
    assert_allclose(g[:, :5], independent_rank(center, sd), atol=.012)


@pytest.mark.parametrize("s", [1, -1])
def test_common_and_anticorrelation(s):
    direction = np.array([1, s, 0, 0, 0])
    r = np.outer([-1., 1.], direction)
    b, c, matrices = moments(r, mass(2))
    assert_allclose(b, 0)
    assert_allclose(c, r)
    assert_allclose(np.diag(matrices[0]), np.diag(matrices[1]))
    assert pair_variance(matrices[1])[0] == pytest.approx(2-1.8*s)
    assert_allclose(square_root(r.T @ r/2) @ square_root(r.T @ r/2), r.T @ r/2, atol=1e-10)
    if s == 1:
        ref = np.array([[-.5, .5, -9., -10., -11.]])
        common = np.repeat([[-1.], [1.]], 5, axis=1)
        assert_array_equal((ref+common).argmax(1), [1, 1])
        g = features(ref, ref, common, mass(2), 0, 0)
        assert_allclose(g[0, [0, 5, 9]], [1., 1., .5])


def test_degenerate_and_pure_mean_shift():
    r = np.tile([1.2, -3.5, 0., 5., .2], (10, 1))
    b, residual, cov = moments(r, mass(len(r)))
    assert_array_equal(b, r[0])
    assert_array_equal(residual, 0.)
    for m in cov:
        assert_array_equal(square_root(m), 0.)
    ref = np.zeros((1, 5))
    g = features(ref, ref+b, residual, mass(len(r)), 0, 0)
    assert_array_equal(g[0, :5], [1., 0., 0., 0., 0.])
    assert g[0, 9] == 0.


def test_pair_sign_and_shared_tie_coin():
    for margin in (.4, -.4):
        independent = two_action_probability(margin, 2, 0)
        positive = two_action_probability(margin, .5, 0)
        assert (independent > positive) == (margin > 0)
    assert [two_action_probability(0, 0, coin) for coin in (0, 1)] == [0., 1.]


def test_equal_covariance_can_have_different_tail():
    x = np.array([-1., -1., 1., 1.])
    y = np.array([-2**.5, 0, 0, 2**.5])
    a, b = (np.repeat(v[:, None], 5, axis=1) for v in (x, y))
    assert_allclose(moments(a, mass(4))[2], moments(b, mass(4))[2])
    ref = np.array([[-1.1, -1.15, -1.2, -1.25, -1.3]])
    assert features(ref, ref, a, mass(4), 0, 0)[0, 9] == 1
    assert features(ref, ref, b, mass(4), 0, 0)[0, 9] == .75


def test_empirical_sampling_rank_marginals():
    a = np.arange(30).reshape(6, 5)
    w = np.array([1, 1, 2, 2, 4, 6])/16
    sampled = empirical_independent(a, w, uniforms(9))
    for j in range(5):
        assert_allclose([(sampled[:, j] == v).mean() for v in a[:, j]], w)


def test_correlation_swap_preserves_scales_and_psd():
    a = np.diag([1., 2, 0, 4, 5])
    b = np.ones((5, 5))*0.3 + np.eye(5)*.7
    b[1, :] = b[:, 1] = 0
    z = swap_covariance(a, b)
    assert_allclose(z.diagonal(), a.diagonal())
    assert np.linalg.eigvalsh(z).min() >= -1e-12
    assert z[1, 0] == 0.


def test_transitive_duplicate_groups():
    rows = [{"game": g, "history_sha": h} for g, h in
            (("a", "x"), ("b", "y"), ("c", "x"), ("c", "y"), ("d", "z"),
             ("e", "p"), ("f", "r"), ("f", "s"))]
    group = history_groups(rows)
    assert len(set(group[:4])) == 1
    assert len(set(folds(group))) == 4


@pytest.fixture(scope="module")
def planted():
    all_rows, outcomes, train_games, _ = fixture()
    m = next(iter(MODELS))
    base = [r for r in all_rows if r["game"] in train_games]
    for row in base:
        row["outcome"] = outcomes[row["id"]]
    target = [r for r in all_rows if r["game"] not in train_games]
    fit = Data(base, m, True)
    tau = {a: threshold(s, fit.y) for a, s in fit.s.items()}
    return base, target, outcomes, m, fit, tau


def view(rows):
    return [{**r, "scores": {m: {"blind": s["blind"]} for m, s in r["scores"].items()}} for r in rows]


def test_mean_uses_parent_backoff(planted):
    lear, rows, _, m, fit, tau = planted
    fut = Data(view(rows), m)
    expected, _, _ = donors(fit, fut, "aware", "blind", tau)
    values = fit.s["aware"]-fit.s["blind"]
    est = cell_means(values, fit.games, fit.verb, fit.mention["aware"], fut.verb, fut.mention["aware"])
    assert_allclose(est, expected, atol=1e-13)


def test_prediction_isolated_from_mutated_targets_and_costs(planted):
    lear, rows, costs, m, fit, tau = planted
    mutant = copy.deepcopy(rows)
    hidden = copy.deepcopy(costs)
    for r in mutant:
        hidden[r["id"]]["regret"] = [900]*5
        for model in MODELS:
            r["scores"][model]["aware"] = [900.]*5
    one, two = view(rows), view(mutant)
    assert encode(one) == encode(two)
    with pytest.raises(ValueError):
        validate_row(mutant[0], "blind")
    results = []
    for p in (one, two):
        pair = Pair(fit, Data(p, m), history_groups(lear), "aware", "blind", tau)
        got = pair.forecast(np.arange(pair.n), pair.future, 8, GAUSS[:2])
        results.append(sha([got[0].tolist(), {a:v.tolist() for a,v in got[1].items()}]))
    assert results[0] == results[1]


def test_nested_exclusion(planted):
    lear, rows, _, m, fit, tau = planted
    pair = Pair(fit, Data(view(rows), m), history_groups(lear), "aware", "blind", tau)
    ii = np.arange(pair.n)
    f = folds(pair.groups)
    a, g = pair.learner_features(ii, GAUSS[:2])
    pair.shift[f == 0, :] += 1000.
    pair.cache.clear()
    aa, gg = pair.learner_features(ii, GAUSS[:2])
    assert_array_equal(a[f == 0], aa[f == 0])
    assert_array_equal(g["covariance"][f == 0], gg["covariance"][f == 0])
    assert not np.array_equal(a[f != 0], aa[f != 0])
