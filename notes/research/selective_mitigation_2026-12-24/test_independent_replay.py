"""Checks of the independent replay. No exploratory implementation required."""
import json
import math
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit

import independent_replay as r


def test_counted_posteriors():
    assert r.enumerate_truth("Hn", 2, 1) == 108 / 148
    assert r.enumerate_truth("Hn", -1, 1) == 30 / 330
    for q in r.QS:
        assert r.enumerate_truth("Hs", q, -1) == 1
        assert r.enumerate_truth("Hf", q, 1) == 0
        for h in r.HIST:
            assert r.enumerate_truth(h, q, 1) == r.enumerate_truth(h, -q, -1)


def test_projection_orientation_and_contamination():
    rng = np.random.default_rng(2312)
    e = np.outer(np.array(r.QS)*math.log(3.), [1.,-1.])
    naming = np.outer([3.,7.,1.,7.,3.], [1.,-1.])
    common = rng.standard_normal((96, 4, 5, 1))
    np.testing.assert_allclose(r.project(common + naming), 0, atol=1e-14)
    np.testing.assert_allclose(r.project(common + naming + e), np.broadcast_to(e,(96,4,5,2)), atol=1e-14)
    planted = r.project(common + naming - e)
    np.testing.assert_allclose(planted, np.broadcast_to(-e,planted.shape), atol=1e-14)
    assert not planted[..., 2, :].any()


def test_bce_bounds_and_flat():
    x = np.ones(8)
    assert r.fit(x,np.zeros(8)) == 0
    assert r.fit(x,x) == 100
    assert r.fit(0*x,x) == 0
    assert r.fit(x,expit(2*x),offset=1.) == pytest.approx(1.)
    with pytest.raises(ValueError):
        r.fit(x,x,weights=-x)


def test_independent_optimizer():
    rng = np.random.default_rng(29)
    x = rng.standard_normal(110)
    offset = rng.normal(size=110)
    weights = rng.uniform(size=110)
    truth = expit(2*x + .1*offset)
    def loss(a):
        z = offset+a*x
        return weights @ (np.logaddexp(0, z)-z*truth)
    alt = minimize_scalar(loss, bounds=(0,100), method="bounded", options={"xatol":1e-11})
    assert alt.success and r.fit(x,truth,offset,weights=weights) == pytest.approx(alt.x, abs=2e-7)


def test_no_crossfold_leakage():
    d = r.load_model(r.SOURCE / "evaluation" / r.MODELS[0] / "scores.jsonl")
    hold = d["fold"] == 0
    original = r.crossfit(d,"projected","all")
    altered = dict(d, p0=np.where(hold, 0., d["p0"]), truth=np.where(hold, 0., d["truth"]))
    rerun = r.crossfit(altered,"projected","all")
    np.testing.assert_array_equal(original[0][hold],rerun[0][hold])
    assert original[2][0] == rerun[2][0] and original[2][1] != rerun[2][1]


def test_strict_decision_and_corrupt_input():
    np.testing.assert_allclose(r.regret(np.array([.65,.66]), np.array([.9,.2])), [.25,.45])
    with pytest.raises(ValueError,match="duplicate"):
        json.loads('{"x":{"k":1,"k":2}}', object_pairs_hook=r.unique)

