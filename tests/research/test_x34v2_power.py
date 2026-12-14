"""Planted-effect tests for wf.research.x34v2.power (draft). Runs in a few seconds."""
import numpy as np

from wf.research.x34v2 import power as P


def test_holm_matches_definition():
    assert P.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert P.holm([0.5, 0.001]) == [0.5, 0.002]


def test_large_planted_effects_read_positive():
    r = P.simulate(300, 300, 1.0, 1.0, eff_s=0.5, eff_u=1.0, reps=200, seed=1)
    assert r["T1"].get("positive", 0) > 0.95
    assert r["T2"].get("positive", 0) > 0.95
    assert r["T3"].get("positive", 0) > 0.95


def test_null_rarely_positive():
    r = P.simulate(300, 300, 1.0, 1.0, eff_s=0.0, eff_u=0.0, reps=300, seed=2)
    for t in ("T1", "T2", "T3"):
        assert r[t].get("positive", 0) < 0.03


def test_planted_reversal_reads_negative():
    rng = np.random.default_rng(3)
    s = rng.normal(0.5, 0.5, 600)
    u = rng.normal(-0.5, 0.5, 600)
    out = P.readings(s, u)
    assert out["T2"]["label"] == "negative"
    assert out["T3"]["label"] == "negative"
    assert out["T1"]["label"] == "positive"


def test_tight_null_reads_about_zero():
    rng = np.random.default_rng(4)
    s = rng.normal(0.0, 0.2, 600)
    u = rng.normal(0.0, 0.2, 600)
    out = P.readings(s, u)
    assert out["T2"]["label"] == "about zero"
    assert out["T3"]["label"] == "about zero"
