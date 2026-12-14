"""Tests for the 2026-12-14b additions to the agent-experience theory: the exact mixture identification (Proposition D),
the exposure-weighted leak (Proposition F), and the executable tests' statistics and launchers (CPU, about a second)."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

from wf.research.theory_ae import leak as LK
from wf.research.theory_ae import mixture as MX

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_one_mixture_identifies_the_whole_curve():
    # Proposition D: the source ratio from the 50% mixture reproduces the house module's exact mixture at every share
    from wf.research.house import world as W
    hist = [(("look", 2), frozenset({0})), (("check", 3), False), (("look", 5), frozenset())]
    for gen in ("LR1", "LR9"):
        for task, q in ((0, ("take", 0, 2)), (0, ("take", 0, 4)), (1, ("take", 1, 6))):
            pP = W.take_success_prob_mix(gen, task, hist, q, 1.0)
            pS = W.take_success_prob_mix(gen, task, hist, q, 0.0)
            p50 = W.take_success_prob_mix(gen, task, hist, q, 0.5)
            r = MX.source_ratio(pP, pS, p50, 0.5)
            for eta in (0.05, 0.1, 0.25, 0.75):
                assert abs(MX.p_mix(pP, pS, r, eta) - W.take_success_prob_mix(gen, task, hist, q, eta)) < 1e-9


def test_mixture_endpoints_and_monotone_weight():
    assert MX.p_mix(0.9, 0.2, 3.0, 0.0) == 0.2 and MX.p_mix(0.9, 0.2, 3.0, 1.0) == 0.9
    ps = [MX.p_mix(0.9, 0.2, 3.0, e) for e in np.linspace(0, 1, 11)]
    assert all(b >= a for a, b in zip(ps, ps[1:]))
    assert MX.source_ratio(0.5, 0.5, 0.5, 0.5) is None


def test_exposure_leak_is_the_small_pooling_limit():
    c = {"take|aligned": 9000, "take|other": 4000, "take_success|aligned": 5000, "take_success|other": 260,
         "retry|aligned": 55, "retry|other": 75}
    lim = LK.exposure_leak(c)
    assert abs(lim - (math.log(5000 / 260) - math.log(55 / 75))) < 1e-12
    assert abs(LK.exposure_leak_exact_small_c(c, 1e-7) - lim) < 1e-4
    # with equal counts under both lines the prediction is 0 (no free parameter can make it otherwise)
    sym = {k.replace("aligned", "other"): v for k, v in c.items() if "aligned" in k}
    sym.update({k.replace("other", "aligned"): v for k, v in sym.items()})
    assert abs(LK.exposure_leak(sym)) < 1e-12


def test_lowdose_launcher_adds_arms_without_changing_existing_ones():
    run = _load("theory_lowdose_run")
    from wf.research.house import data as D
    before = dict(D.ARMS), dict(D.MIX_LAMBDA)
    R = types.SimpleNamespace(ARMS=("P", "PR", "S", "Q", "PRm"))
    try:
        run.register(D, R)
        assert D.ARMS["M05"] == ("mix", 0.2, "mix05") and D.MIX_LAMBDA["mix05"] == 0.05
        assert D.ARMS["M10"] == ("mix", 0.2, "mix10") and D.MIX_LAMBDA["mix10"] == 0.10
        assert all(D.ARMS[k] == v for k, v in before[0].items())
        assert all(D.MIX_LAMBDA[k] == v for k, v in before[1].items())
        assert R.ARMS[:5] == ("P", "PR", "S", "Q", "PRm") and set(R.ARMS[5:]) == {"M05", "M10"}
        # a low-dose arm mixes the seed's own S and P episodes, and the picks are nested in B's M25 picks
        n, seed = 400, 3
        s_eps = D.episodes_for_seed("LR1", "S", n, seed)
        m05 = D.episodes_for_seed("LR1", "M05", n, seed)
        m25 = D.episodes_for_seed("LR1", "M25", n, seed)
        key = lambda ep: (ep.task, tuple((st.action, st.obs) for st in ep.steps))      # noqa: E731
        from_p05 = [key(a) != key(b) for a, b in zip(m05, s_eps)]
        from_p25 = [key(a) != key(b) for a, b in zip(m25, s_eps)]
        assert 0 < sum(from_p05) < sum(from_p25) and all(b for a, b in zip(from_p05, from_p25) if a)
    finally:
        for k in ("M05", "M10"):
            D.ARMS.pop(k, None)
        for k in ("mix05", "mix10"):
            D.MIX_LAMBDA.pop(k, None)


def test_lowdose_relative_excess_and_reading():
    an = _load("theory_lowdose_analysis")
    assert abs(an.relative(0.6, 0.1, 1.6) - 1 / 3) < 1e-12
    ci = {"lo": 0.25, "hi": 0.45}
    assert an.reading(ci, 0.35, 0.10).startswith("source-posterior")
    assert an.reading({"lo": 0.05, "hi": 0.2}, 0.35, 0.10) == "linear dilution supported"
    assert an.reading({"lo": 0.05, "hi": 0.5}, 0.35, 0.10) == "not determined"
    assert an.reading({"lo": 0.6, "hi": 0.8}, 0.35, 0.10) == "neither prediction"


def test_second_channel_fit_recovers_parameters_and_reading():
    sc = _load("theory_second_channel")
    rng = np.random.default_rng(0)
    beta = math.log(8)
    c = rng.uniform(-0.2, 0.8, 300)
    for alpha, b in ((1.0, 2.3), (0.8, 0.8)):
        e = alpha * beta - b * c + rng.normal(0, 0.01, c.size)
        a_hat, b_hat = sc.fit(c, e, beta)
        assert abs(a_hat - alpha) < 0.01 and abs(b_hat - b) < 0.02
    assert sc.reading({"lo": 1.5, "hi": 2.5}, {"lo": 0.95, "hi": 1.05}).startswith("H-2ch")
    assert sc.reading({"lo": 0.6, "hi": 0.9}, {"lo": 0.75, "hi": 0.85}).startswith("H-gen")
    assert sc.reading({"lo": 0.6, "hi": 1.4}, {"lo": 0.75, "hi": 0.85}).startswith("not determined")
