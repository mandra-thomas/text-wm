import numpy as np

from order_engine import (
    METRICS, NATIVE, ORDERS, choices, lookup, payoffs, state_codes, visible_order,
)
from run_order import extract, pairs_from_cost


def test_cutoff_and_all_pass():
    s = np.array([[0, -.2, -.1, 0., -1], [.5, .6, 1., 3., .1], [0., 0, 2, 0, 1]])
    assert state_codes(s, 0.).tolist() == [41, 31, 20]
    a1, a3 = choices(41, NATIVE)
    assert a1[0] == a3[0] == 0
    a1, a3 = choices(41, np.array([[3, 1, 0, 2, 4]]))
    assert a1[0] == a3[0] == 3


def test_uniform_ties_no_pass_and_coupon_identity():
    cost = np.array([0., 1., 1., 0., 0.])
    harm = pairs_from_cost(cost[None])[0]
    t = lookup(34, ORDERS, cost, harm, True)
    assert len(ORDERS) == 120
    assert abs(t[35, METRICS.index("a3_target")] - .5) < 1e-12
    assert abs(t[35, METRICS.index("a1_target")] - .4) < 1e-12
    p = payoffs(34, NATIVE, cost, harm, True)
    assert np.all(p[:, 35, 7] == 1)
    assert np.all(p[:, 12, 7] == 0)
    assert np.allclose(extract(p[None], np.array([35]))[0], p[:, 35, :])


def test_smaller_objective_gap_by_worsening_reference():
    c = np.array([0., 1., 1., 1., 1.])
    p = payoffs(34, NATIVE, c, pairs_from_cost(c[None])[0], True)
    native = p[0, 1]
    assert native[METRICS.index("gamma")] == 1
    assert native[METRICS.index("a1_target")] == native[METRICS.index("a3_target")] == 0
    assert native[METRICS.index("a3_ref")] == 1


def test_visible_prerequisite_rule_stable():
    r = {"tasks": {"aware": "Your task is to: craft a boat."},
         "history": "- craft boat: requires 1 board and 1 nail\n- craft board: requires 1 oak and 1 oak",
         "actions": ["craft boat", "gather ore", "gather nail", "gather oak", "craft board"]}
    assert visible_order(r, "aware").tolist() == [[3, 2, 4, 0, 1]]


def test_distribution_recovers_previous_fallback_without_target_inputs():
    import forecast as parent
    from order_engine import FALLS, distributions

    rng = np.random.default_rng(234)
    g = np.repeat([f"g{j}" for j in range(24)], 2)
    x = rng.normal(size=(len(g), 2))
    shift = rng.normal(size=(len(g), 5)) + rng.normal(size=(len(g), 1))
    r = rng.normal(-.3, 1, size=(3, 5))
    inp = x[:3].copy()
    dst, _, independent = distributions(x, g, shift, inp, r, 0.)
    from_parent, _ = parent.sim_geometry(x, g, shift, inp, r, 0., (r > 0).argmax(1))
    for method, v in dst.items():
        assert np.allclose(v[:, FALLS].sum(1), from_parent[method][:, 0], atol=1e-12, rtol=0)
    assert np.max(abs(dst["independent"][:, FALLS].sum(1)-independent)) < .003


def test_withheld_scores_and_costs_do_not_reach_reference_distribution():
    import copy
    import forecast as parent
    from order_engine import distributions, features
    from wf.conditional_forecast import encode
    from wf.research.ced_craft.common import Data, MODELS

    rng = np.random.default_rng(13)
    r = {"game": "trial", "tasks": {"aware": "Your task is to: craft a boat.", "blind": "",
                                     "swapped": "Your task is to: craft a nail.", "neutral": "Explore."},
         "history": "- craft boat: requires 1 oak and 1 oak\nStarting inventory: empty.",
         "actions": ["craft boat", "gather ore", "gather nail", "gather oak", "craft board"]}
    model = next(iter(MODELS))
    r.update(scores={model: {"blind": [.6, -.2, -1, -2, -3], "aware": [1]*5}},
             outcome={"regret": [1, 1, 1, 0, 1]})
    mutation = copy.deepcopy(r)
    mutation["scores"][model]["aware"][0] = -200
    mutation["outcome"]["regret"][0] = 0
    tx = rng.normal(size=(48, 40))
    g = np.repeat([f"fit{j}" for j in range(24)], 2)
    shift = rng.normal(size=(48, 5))
    cut = {"aware": 0., "blind": 0.}

    def run(row):
        projected = {k: v for k, v in row.items() if k != "outcome"}
        projected["scores"] = {model: {"blind": row["scores"][model]["blind"]}}
        d = Data([projected], model)
        x = features(d, "aware", "blind", cut)
        prob, _, _ = distributions(tx[:, :x.shape[1]], g, shift, x, d.s["blind"], 0.)
        return encode({k: v.tolist() for k, v in prob.items()})

    assert run(r) == run(mutation)
    mutation["scores"][model]["blind"][0] = -200
    assert run(r) != run(mutation)
