"""Planted-effect tests for wf.research.x34v2.power (standardized scale). A few seconds."""
import numpy as np

from wf.research.x34v2 import power as P


def test_holm_matches_definition():
    assert P.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert P.holm([0.5, 0.001]) == [0.5, 0.002]


def test_large_planted_effects_read_positive():
    r = P.simulate(300, (0.5, 1.0, 0.3), reps=200, seed=1)
    for t in ("T1", "T2", "T3"):
        assert r[t].get("positive", 0) > 0.95


def test_null_rarely_positive():
    r = P.simulate(300, (0.0, 0.0, 0.0), reps=400, seed=2)
    for t in ("T1", "T2", "T3"):
        assert r[t].get("positive", 0) < 0.03


def test_planted_reversal_reads_negative():
    rng = np.random.default_rng(3)
    out = P.readings(rng.normal(0.5, 1, 600), rng.normal(-0.5, 1, 600), rng.normal(0.3, 1, 600))
    assert out["T1"]["label"] == "positive"
    assert out["T2"]["label"] == "negative"
    assert out["T3"]["label"] == "negative"


def test_scale_free():
    rng = np.random.default_rng(4)
    s, u, n0 = rng.normal(0.3, 1, 300), rng.normal(0.6, 1, 300), rng.normal(0.2, 1, 300)
    a, b = P.readings(s, u, n0), P.readings(5 * s, 5 * u, 5 * n0)
    for t in a:
        assert abs(a[t]["estimate"] - b[t]["estimate"]) < 1e-9


def test_fast_labels_agree_with_bootstrap_analysis():
    agree = P.bootstrap_check(300, (0.3, 0.6, 0.2), reps=6, b=200, seed=5)
    assert set(agree) == {"T2", "T3"} and min(agree.values()) >= 4 / 6
