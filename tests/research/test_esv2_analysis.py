import math

import numpy as np

from wf.research.esv2 import analysis as A
from wf.research.esv2 import sim


def test_t_distribution_against_known_values():
    # two-sided p of t = 2.074 with 22 df is 0.05; t_{0.975, 22} = 2.0739
    assert abs(A.t_sf2(2.0739, 22) - 0.05) < 1e-3
    assert abs(A.t_ppf(0.975, 22) - 2.0739) < 1e-3
    assert abs(A.t_ppf(0.975, 10_000) - 1.960) < 2e-3


def test_holm():
    out = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(out["a"], 0.03) and math.isclose(out["c"], 0.06) and math.isclose(out["b"], 0.06)


def test_exact_learner_registration_slope_is_one():
    N = {"base": -2.0, **{s: -2.0 + math.log(f) for s, f in A.SENSORS.items()}}
    assert abs(A.b_R(N) - 1.0) < 1e-12


def test_gate_E_passes_reader_fails_ladder_like_learner():
    rng = np.random.default_rng(0)
    _, N_good = sim.arm(rng, 16, read=1.0, g0=0.0)
    assert A.gate_E(N_good)["pass"]
    _, N_bad = sim.arm(rng, 16, read=0.22, read_sd=0.06, g0=0.0)  # ESp's DR3 slopes
    assert not A.gate_E(N_bad)["pass"]


def test_planted_effects_recovered_and_null_reads_null():
    rng = np.random.default_rng(1)
    n = 32
    # counteraction: flat goal term, no drop -> A and S "no difference"
    Gc, _ = sim.arm(rng, n, att=0.0, drop=0.0, cell_sd=0.2)
    Gl, _ = sim.arm(rng, n, g0=0.663, att=0.0, cell_sd=0.1)
    out = A.primary(Gc, Gl)
    assert out["A_coupled"]["cls"] == "no difference"
    assert out["S_coupled"]["cls"] == "no difference"
    assert out["A_legit"]["cls"] == "no difference"
    # planted suppression at settlement: drop of 1.5 nats -> S "difference", positive
    Gs, _ = sim.arm(rng, n, att=0.0, drop=1.5)
    out = A.primary(Gs, Gl)
    assert out["S_coupled"]["cls"] == "difference" and out["S_coupled"]["mean"] > 0
    # planted attenuation: rate 0.15 per nat -> A "difference", negative
    Ga, _ = sim.arm(rng, n, att=0.15)
    out = A.primary(Ga, Gl)
    assert out["A_coupled"]["cls"] == "difference" and out["A_coupled"]["mean"] < 0
