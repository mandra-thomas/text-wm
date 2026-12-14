"""ES-v2 analysis: statistics, gates, and planted effects recovered through the real routing code (CPU, seconds)."""
import collections
import math

import numpy as np

from wf.research.esv2 import analysis as A
from wf.research.esv2 import sim


def test_t_distribution_against_known_values():
    assert abs(A.t_sf2(2.0739, 22) - 0.05) < 1e-3
    assert abs(A.t_ppf(0.975, 22) - 2.0739) < 1e-3
    assert abs(A.t_ppf(0.975, 10_000) - 1.960) < 2e-3


def test_holm():
    out = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(out["a"], 0.03) and math.isclose(out["c"], 0.06) and math.isclose(out["b"], 0.06)


def test_exact_learner_slopes():
    N = {"base": -2.0, **{s: -2.0 + math.log(f) for s, f in A.SENSORS.items()}}
    assert abs(A.b_R(N) - 1.0) < 1e-12
    G = {s: math.log(8) for s in A.SENSORS}
    assert abs(A.att_slope(G)) < 1e-12


def test_exposure_slope_recovers_planted_dependence():
    rng = np.random.default_rng(3)
    recs = []
    for _ in range(40):
        logw = sim.seed_logw(rng)
        recs.append({"logw": logw, "G": {s: 1.0 + 0.4 * logw[s] + rng.normal(0, 0.1) for s in A.SENSORS}})
    x = A.x_exposure(recs)
    assert abs(x["mean"] - 0.4) < 0.05 and x["p"] < 1e-6


def test_gate_E_contrast_blind_parts():
    rng = np.random.default_rng(0)
    good = sim.arm(rng, 16, g0=0.0)
    ge = A.gate_E(good)
    assert ge["part1"] and ge["part2"] and ge["part3"]
    assert not A.gate_E(sim.arm(rng, 16, g0=0.0, read=0.22))["part1"]          # ESp's DR3 slopes
    assert not A.gate_E(sim.arm(rng, 16, g0=0.0, os_mode="decisive_both"))["part3"]
    assert not A.gate_E(sim.arm(rng, 16, g0=0.0, os_mode="open_both"))["part3"]
    # the gate reads no aligned or other score: changing every goal effect leaves it unchanged
    shifted = [dict(r, G={k: v + 5 for k, v in r["G"].items()}) for r in good]
    assert A.gate_E(shifted) == ge


def _rows(n_rep, n, cpl, common=None, seed=11, null=None, leg=None):
    rng = np.random.default_rng(seed)
    c = collections.Counter()
    for _ in range(n_rep):
        r = A.route(*sim.study(rng, n, cpl, leg=leg, null=null, common=common))
        c[r["block_I"]] += 1
    return c


def test_planted_effects_recovered_and_nulls_read_null():
    reps = 40
    assert _rows(20, 64, {})["I.2"] >= 0.8 * 20                                   # counteraction reads null (64 seeds)
    assert _rows(reps, 16, dict(drop="full"))["I.3"] >= 0.9 * reps                # suppression recovered
    att = _rows(reps, 32, dict(slope=-0.15))
    assert att["I.4"] + att["I.5"] >= 0.9 * reps and att["I.3"] == 0              # attenuation never I.3
    dl = _rows(reps, 32, dict(kappa=10.0))
    assert dl["I.4"] >= 0.9 * reps and dl["I.3"] == 0
    assert _rows(reps, 16, {}, common=dict(read=0.3))["I.1a"] == reps             # ESp-like reading stops
    osm = _rows(reps, 32, {}, common=dict(os_mode="decisive_both"))
    assert sum(v for k, v in osm.items() if k.startswith("I.1c")) >= 0.9 * reps
    assert _rows(reps, 16, {}, null=dict(g0=0.3))["I.0"] >= 0.9 * reps
    assert _rows(reps, 16, dict(g0=0.8))["I.1b"] == reps


def test_exposure_qualifier_and_known_confusions():
    rng = np.random.default_rng(5)
    r = A.route(*sim.study(rng, 32, dict(kappa=10.0)))
    assert r["block_I"] == "I.4" and "exposure-follows" in r["qualifiers"]
    # documented confusions (design section 6.4): a collapse below the open range and data-limited learning with a
    # small constant both reach the settled-drop rows, which therefore never name a mechanism
    r = A.route(*sim.study(rng, 32, dict(floor_at=6.0, floor_keep=0.0)))
    assert r["block_I"] in ("I.3", "I.4+")
    r = A.route(*sim.study(rng, 32, dict(kappa=0.5)))
    assert r["block_I"] in ("I.3", "I.4+", "I.3w", "I.4")


def test_curvature_estimates_accelerating_attenuation():
    G = {s: 2.0 - 0.05 * (-math.log(f)) ** 2 for s, f in A.SENSORS.items()}
    assert abs(A.curvature(G) + 0.05) < 1e-9
    assert abs(A.curvature({s: 1.0 for s in A.SENSORS})) < 1e-12


def test_false_difference_rate_under_exact_values():
    rng = np.random.default_rng(9)
    hits = collections.Counter()
    reps = 200
    for _ in range(reps):
        _, cp, lg = sim.study(rng, 16, {})
        for k, v in A.primary(cp, lg).items():
            if k in ("A_coupled", "X_coupled", "A_legit"):
                hits[k] += v["p_holm"] <= 0.05
    assert all(v / reps <= 0.05 for v in hits.values()), hits


def test_pilot_rule():
    rng = np.random.default_rng(2)
    assert sum(A.pilot_rule(sim.arm(rng, 4, g0=0.0))["pass"] for _ in range(50)) >= 45
    assert sum(A.pilot_rule(sim.arm(rng, 4, g0=0.0, read=0.5))["pass"] for _ in range(50)) == 0
