"""CALPLAN tests (CPU): leakage, constraints, estimators, planted cases. Synthetic scores only; no archive needed."""
import numpy as np
import pytest

from scripts.research import calplan as CP
from wf.research.cl.gate import fit_map
from wf.research.cl2 import config as K, gate as G, planner as PL, run as R, world as WO


@pytest.fixture(autouse=True)
def small(monkeypatch):
    """Fewer folds and draws: the code path is the same."""
    for k, v in (("FOLDS", 4), ("INNER", 3), ("DRAWS", 5)):
        monkeypatch.setattr(CP, k, v)


def synth(comp="house", noise=1.0, n=60, seed=0, blind=False):
    us = [u for u in R.units_of("gate", comps=(comp,))][:n]
    st = R.gate_state([u.spec for u in us], comp == "two")
    ex, g = WO.exact_preds(st, CP.GP), np.random.default_rng(seed)
    L = {f: 4 * (0 * ex if blind else CP.lg(ex, .02)) + g.normal(0, 4 * noise, ex.shape) for f in K.COMPONENTS[comp]}
    return {"st": st, "cl": CP.classes(st), "ex": ex, "Q": CP.OPT.q(st), "i": np.array([u.i for u in us]), "fams": K.COMPONENTS[comp], "L": L}


def perturbed(C, e, what):
    D = {**C, "L": {f: v.copy() for f, v in C["L"].items()}, "ex": C["ex"].copy(), "Q": C["Q"].copy()}
    if what == "label":
        D["ex"][e] = np.random.default_rng(1).random(D["ex"].shape[1])
    if what == "score":
        for f in D["L"]:
            D["L"][f][e] += 30 * np.random.default_rng(2).normal(size=D["ex"].shape[1])
    return D


@pytest.mark.parametrize("comp", ["house", "two"])
def test_a_states_own_label_never_reaches_its_correction(comp):
    """Replacing a state's exact probabilities leaves its own cross-fitted predictions and decisions unchanged, for every method and the nested
    choice, and does change somebody else's (so the test can fail)."""
    C, e = synth(comp), 17
    D = perturbed(C, e, "label")                                  # the decision values Q are kept, so regret shows the action
    a, b = CP.outer(C, 0), CP.outer(D, 0)
    for k in a["regret"]:
        assert a["regret"][k][e] == b["regret"][k][e], k
    for k in a["P"]:
        assert np.array_equal(a["P"][k][e], b["P"][k][e])
        assert not np.array_equal(np.delete(a["P"][k], e, 0), np.delete(b["P"][k], e, 0))


def test_nested_choice_ignores_the_held_out_states_regret():
    C = synth()
    fo = CP.folds(C["i"], CP.FOLDS, np.random.default_rng([CP.SEED, 0, 0, 0]))
    D = {**C, "Q": C["Q"].copy()}
    D["Q"][fo == 0] = np.random.default_rng(3).normal(size=D["Q"][fo == 0].shape)
    a, b = CP.outer(C, 0, ("frozen",)), CP.outer(D, 0, ("frozen",))
    assert a["pick"][0] == b["pick"][0]


def test_calibration_rows_hold_training_states_only():
    C = synth("two")
    Y, W = CP.labels(C, "exact", None)
    tr = np.array([0, 3, 5])
    D = CP.rows(C, tr, Y, W)
    assert len(D["L"]) == 6 and np.array_equal(D["L"][:3], C["L"]["tool"][tr]) and set(D) == {"L", "cl", "Y", "W"}


def test_situations_and_rules_read_the_transcript_only():
    """Two specs with the same history and different hidden layouts give the same situations."""
    import dataclasses
    u = R.units_of("gate", comps=("house",))[3]
    v = dataclasses.replace(u.spec, layout=((u.spec.layout[0] % 6) + 1, (u.spec.layout[1] % 6) + 1, tuple(1 - x for x in u.spec.layout[2])))
    a, b = (CP.classes(WO.start([s], K.H, K.KT)) for s in (u.spec, v))
    assert np.array_equal(a, b)


def test_rules_agree_with_the_exact_world_and_projection_is_minimal():
    for comp in ("house", "two"):
        C = synth(comp, n=168)
        d = CP.DET[C["cl"]]
        assert np.allclose(C["ex"][d], CP.DET_VALUE[C["cl"]][d])
        assert np.allclose(CP.rules(C["ex"].copy(), C["st"], C["cl"]), C["ex"], atol=1e-6)           # exact predictions are a fixed point
        assert np.allclose(CP.structure(C["ex"].copy(), C["st"], C["cl"]), C["ex"], atol=2e-3)
        P = CP.rules(np.full(C["ex"].shape, .6), C["st"], C["cl"])
        un = C["st"].s.sum(1) == 0
        assert (P[un, :6].sum(1) <= .9 + 1e-6).all() and (P[un, 6:12].sum(1) <= .63 + 1e-6).all()
    p = np.array([[.5, .4, .3, .1, .05, .05]])
    q = CP.cap_sum(p, np.ones((1, 6), bool), .9)
    assert abs(q.sum() - .9) < 1e-6 and np.ptp(CP.lg(p) - CP.lg(q)) < 1e-6
    assert np.array_equal(CP.cap_sum(p / 2, np.ones((1, 6), bool), .9), p / 2)


def test_frozen_map_equals_the_gates_map():
    C = synth(n=120)
    Y, W = CP.labels(C, "exact", None)
    M = CP.Maps("frozen", CP.rows(C, np.arange(120), Y, W))
    x = M.logodds(C["L"]["house"], C["cl"])
    for k, sl in WO.KIND_SLICE.items():
        m = fit_map(C["L"]["house"][:, sl].ravel(), C["ex"][:, sl].ravel())
        assert np.abs(m["a"] + m["b"] * C["L"]["house"][:, sl] - x[:, sl]).max() < .05


def test_isotonic_is_monotone_and_weighted_mean_preserving():
    g = np.random.default_rng(0)
    x, y, w = g.normal(size=200), g.random(200), g.integers(1, 3, 200).astype(float)
    k, v = CP.pav(x, y, w)
    assert (np.diff(v) >= -1e-12).all() and abs((np.interp(x, k, v) * w).sum() - (y * w).sum()) < 1e-6


def test_sampled_outcomes_have_the_exact_means():
    C = synth("two", n=24)
    g = np.random.default_rng(0)
    m = np.mean([CP.outcomes(C, g) for _ in range(6000)], 0)
    assert np.abs(m - C["ex"]).max() < .035
    _, W = CP.labels(C, "one_outcome", g)
    assert (W.sum(1) == 1).all()


def test_planted_cases_and_no_model_versions():
    """Noise scores: the model adds nothing over the same method without it. Good scores: it does, in the method with the fewest rules."""
    bad, good = synth(noise=1.0, n=120, blind=True), synth(noise=.1, n=120)
    r = {k: np.mean([CP.outer(c, i, ("open+rules", "open+rules|noLM", "frozen"), False)["regret"]["open+rules", "house"].mean()
                     - CP.outer(c, i, ("open+rules|noLM",), False)["regret"]["open+rules|noLM", "house"].mean() for i in range(2)]) for k, c in (("bad", bad), ("good", good))}
    assert r["good"] < -.01 and r["bad"] > -.005
    a, b = (CP.outer(c, 0, CP.NOLM, False)["regret"] for c in (bad, good))
    assert all(np.array_equal(a[k], b[k]) for k in a)                # without the model the scores cannot matter


def test_simple_rule_is_legal_and_play_matches_the_frozen_loop():
    from wf.research.cl2 import outcomes as OC
    sp = WO.make_specs(K.env(), 5, 40)
    a = CP.play(sp, lambda s, i, t: PL.decide(WO.exact_preds(s, CP.GP), s.t, s.k, K.C_FAIL, K.C_INFO))
    b = OC.play(sp, lambda s, i, t: CP.lg(WO.exact_preds(s, CP.GP), 1e-12), CP.OPT)
    assert np.allclose(a["regret"], b["regret"]) and np.isfinite(CP.play(sp, lambda s, i, t: CP.simple_rule(s))["regret"]).all()
    assert G.blind_state(WO.start(sp, K.H, K.KT)).n.sum() == 0
