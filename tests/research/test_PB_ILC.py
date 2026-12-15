import numpy as np
import pytest

from wf.research.ilc import basins as BA
from wf.research.ilc import closed_form as CF
from wf.research.ilc import contrasts as C
from wf.research.ilc import cycles as CY
from wf.research.ilc import growth as G
from wf.research.ilc import planted as P
from wf.research.ilc import popkey as PK
from wf.research.ilc import slope as SL
from wf.research.iterated import exact as X
from wf.research.iterated import learners as LR
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor

H1 = ((("look", 2), frozenset()), (("look", 1), frozenset({0})))


def test_population_counts_match_direct_enumeration():
    """One summary, all its orders and repeats up to length 3, against exact.joint_weights on full histories."""
    import itertools
    lat = PK.Lattice("LR1", [(0, H1)])
    rows = lat.rows(lat.shifted(0.0), "soft", 0.2)
    pol = PlannerPolicy(PlantedPredictor("LR1", 0.0), "soft", 0.2)
    i, k = lat.locate(0, H1)
    g = lat.reach(rows)
    els = [(("look", 2), frozenset()), (("look", 1), frozenset({0})), (("look", 1), frozenset())]
    want = got = 0.0
    for n in (2, 3):
        for h in itertools.product(els, repeat=n):
            if PK.know_key(h) == PK.know_key(H1):
                want += X.joint_weights("LR1", 0, list(h), None, pol).sum()
    got = sum(g[j] for j in range(len(lat.M)) if lat.kap[j] == k and lat.size[j] <= 3)
    assert got == pytest.approx(want, rel=1e-9)


def test_recode_is_identity_when_probabilities_agree_and_has_the_right_mean():
    rng = np.random.default_rng(0)
    assert G.recode(0.8, 0.8, 10, 7, rng) == 7
    for pf, pt in ((0.2, 0.7), (0.7, 0.2)):
        v = [G.recode(pf, pt, 50, int(rng.binomial(50, pf)), rng) for _ in range(4000)]
        assert np.mean(v) / 50 == pytest.approx(pt, abs=0.01)
        assert np.var(v) == pytest.approx(50 * pt * (1 - pt), rel=0.12)


def test_loop_arm_equals_the_frozen_house_loop():
    from wf.research.iterated import house_dynamics as H
    cells = [{"task": 0, "hist": (), "query": ("take", 0, 1), "exact": 1 / 15}]
    ro = {k: cells for k in ("panel", "path_seen", "path_unseen")}
    r = G.run("loop", 0.2, 1.0, 300, 3, 5, ro)
    pol = PlannerPolicy(PlantedPredictor("LR1", 0.0), "soft", 0.2)
    cnt, prev = [], PlantedPredictor("LR1", 0.0)
    for k in range(3):
        pol = H.PlannerPolicy(prev, "soft", 0.2)
        cnt.append(LR.count_round(RealCollector("LR1", 300).collect(pol, np.random.default_rng([5, k, 1, 9])), "summary"))
        prev = LR.SampleLearner(cnt, k, "summary", 1.0, 0.0, PlantedPredictor("LR1", 0.0), prev)
        prev.start = PlantedPredictor("LR1", 0.0)
        assert r["x"][k, 0] == pytest.approx(H._logit(prev.p_success(0, (), ("take", 0, 1))) - H._logit(1 / 15), abs=1e-5)
    assert r["shadow"].shape == r["x"].shape and not np.allclose(r["shadow"], r["x"])


def test_closed_form_matches_simulation():
    rng = np.random.default_rng(1)
    lam, n = 0.6, 20000
    c = CF.frozen_curve([lam], 0.8, 5, True)["mean"]
    tot = rng.poisson(lam, (n, 5)).cumsum(1)
    s = rng.binomial(tot[:, 4], 0.8)
    e = np.where(tot[:, 4] > 0, G.lo(s / np.maximum(tot[:, 4], 1)) - G.lo(0.8), 0)
    assert e.mean() == pytest.approx(c[4], abs=4 * e.std() / np.sqrt(n))


def test_slope_block_matches_finite_differences_of_the_house_map():
    L = SL.HouseMap("LR1", .2, .5, .05).local(0, ())
    q = np.array([.3, .25, .31, .28, .33, .3])

    class Q:
        def __init__(self, v): self.v = v
        def p_success(self, t, h, a): return self.v[a[2] - 1]

    def F(v):
        pol = PlannerPolicy(Q(v), "soft", .2, .5, "informed")
        return np.array([X.observational("LR1", 0, [], ("take", 0, b), pol) for b in range(1, 7)])
    assert np.allclose(F(q), L.F(q), atol=1e-12)
    J = np.array([(F(q + 1e-5 * e) - F(q - 1e-5 * e)) / 2e-5 for e in np.eye(6)]).T
    assert np.allclose(J, L.block(q), atol=1e-6)


def test_exact_loop_one_step_equals_the_repository_exact_learner():
    pts = {(0, ()), (0, H1[:1]), (0, H1)}
    E = CY.ExactLoop(pts)
    E.step()
    pol = PlannerPolicy(PlantedPredictor("LR1", 0.0), "soft", .2, .5, "informed")
    for t, h in pts:
        for b in (1, 2, 3):
            w = X.observational("LR1", t, list(h), ("take", t, b), pol)
            assert E.q[(t, h)][b - 1] == pytest.approx(w, abs=1e-10)


def test_basin_condition_agrees_with_the_population_map():
    cells, lat = BA.path_readout()
    for r, want in ((25, "only_low"), (2000, "two_state_cells"), (1e6, "only_high")):
        o = BA.predict(lat, cells, r)
        assert o[want] == len(cells)
    assert BA.predict(lat, cells, 2000)["above"] == {-3.0: 0, -1.5: 0, 0.0: 12, 1.5: 12}


def test_planted_pooling_is_flagged_only_by_the_pooling_control():
    case = P.CASES["pooling"]
    L = np.array([P.simulate(case, "loop", s) for s in range(20)])
    fr, rc = (np.array([P.simulate(case, a, s) for s in range(20)]) for a in ("frozen", "recode"))
    r = C.separate(L[:, 0], L[:, 1], fr, rc, P.simulate(case, "population", 0), .9875)
    assert r["pooling"]["reading"] == "negative" and r["selection"]["reading"] == "negligible" and r["noise"]["reading"] == "negligible"
