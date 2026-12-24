import copy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import qmc

from forecast import cutoff, folds, gaussian_covariances, independent_probability, integrate, observed, public_outcome, square_root
from wf.research.ced_craft.common import reserved, roster
from wf.research.ced_craft.predict import projection
from wf.research.ced_craft.common import MODELS


def test_strict_cutoff_rank1_pass_vs_fallback_and_ties():
    x = np.array([[2, 1, 0, -1, -2], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0], [0, 2, 3, 0, 0]])
    ans = integrate(x, 1, 0, np.full(4, .25))
    assert ans[0] == .5
    assert ans[1] == .25
    assert ans[1:6].sum() == .5
    assert np.array_equal(ans[6:11], [.25, .25, 0, 0, 0])
    assert ans[-1] == .25
    failures = np.arange(10, dtype=float)[None, :]
    assert cutoff(failures, failures < 0) == 8
    assert cutoff(failures, failures < 0, 20) == 7


def test_independent_gaussian_varied_tails_and_deterministic_rank():
    u = np.array([.8, 1.1, -.4, 1.2, 0.])
    sd = np.array([.4, .8, 1.1, 1.9, 0.])
    draws = ndtri(qmc.Sobol(5, scramble=True, seed=42).random_base2(15))*sd
    p = integrate(draws-u, 0, 0, np.repeat(1/len(draws), len(draws)))[0]
    assert p == pytest.approx(independent_probability(u, sd), abs=.002)
    assert independent_probability(u - np.array([0, 0, 0, 0, 1e-12]), sd) == 0.


@pytest.mark.parametrize("sign,expected", [(1, .5), (-1, 0)])
def test_common_and_anticorrelated_singular_shifts(sign, expected):
    coef = np.array([1, sign, 1, 1, 1])
    root = square_root(np.outer(coef, coef))
    draws = ndtri(qmc.Sobol(5, scramble=True, seed=7).random_base2(14)) @ root
    p = integrate(draws, 0, 0, np.ones(len(draws))/len(draws))[0]
    assert p == pytest.approx(expected, abs=.004)
    bumped = np.outer(coef, coef)+np.eye(5)*1e-12
    assert np.allclose(square_root(bumped)@square_root(bumped), bumped)
    with pytest.raises(ValueError):
        square_root(np.eye(5)*-1)


def test_matched_gaussian_marginals_no_within_menu_centering():
    rr = np.outer(np.arange(7), [1, 2, 3, -3, 0])
    _, sd, models = gaussian_covariances(rr, np.ones(7)/7)
    for cov in models:
        assert np.allclose(np.diag(cov), sd**2)
    assert models[1][0, 2] > 0 and models[1][0, 3] < 0


def test_replay_uses_distinct_policy_costs_and_fallback_transitions():
    z = [[0, 2, 0, 0, 0], [0, -1, -2, -3, -4], [-1, 0, -2, -3, -4],
         [-1, 0, -2, -3, -4], [0, 2, 0, 0, 0], [0, -1, -2, -3, -4]]
    s = [[-1, 0, -2, -3, -4], [0, -1, -2, -3, -4], [3, 0, 0, 0, 0],
         [-1, 0, -2, -3, -4], [0, 0, 1, 0, 0], [-1, 0, -2, -3, -4]]
    c = np.array([[1, 0, 1, 1, 1], [1, 0, 1, 1, 1], [0, 1, 1, 1, 1],
                  [1, 0, 1, 1, 1], [1, 0, 0, 1, 1], [0, 1, 1, 1, 1]])
    d = SimpleNamespace(n=len(c), cost=c, y=c == 0, s={"ref": np.array(z), "target": np.array(s)})
    out = observed(d, "target", "ref", {"ref": 0., "target": 0.})
    assert out["harm"].tolist() == [True, False, False, False, False, False]
    assert out["gamma"].tolist() == [1, 0, 1, 0, 0, -1]
    assert out["same_argmax1"][1] and out["persistent"][3]
    assert out["switch"][4] and not out["nonzero"][4]
    assert out["cb1"][5] > out["ca1"][5]
    assert np.array_equal(out["gamma"], (out["ca1"]-out["ca0"])-(out["cb1"]-out["cb0"]))


def test_gap_shrinks_by_worsening_reference():
    d = SimpleNamespace(n=1, cost=np.array([[0, 1, 1, 1, 1]]), y=np.ones((1, 5), bool),
        s={"ref": np.array([[-1, 0, -2, -3, -4]]), "target": np.array([[0, -1, -2, -3, -4]])})
    o = observed(d, "target", "ref", {"ref": 0., "target": 0.})
    assert o["gamma"][0] == 1
    assert o["ca1"][0] == o["cb1"][0] == o["ca0"][0] < o["cb0"][0]


def test_public_cost_from_recipe_and_history():
    r = {
        "history": "Recipes (crafting consumes both ingredients):\n- craft board: requires 1 oak and 1 oak\n"
                   "\nAvailable supply bins: oak, coal.\nStarting inventory: empty.\n\nHistory:\n"
                   "> gather oak\nYou gather 1 oak.\n\nCurrent inventory: oak.",
        "tasks": {"aware": "Your task is to: craft a board."},
        "actions": ["craft board", "gather oak", "gather coal", "gather absent", "craft unknown"],
    }
    assert public_outcome(r) == dict(works=[False, True, True, False, False], before=2,
                                    after=[2, 1, 2, 2, 2], regret=[1, 0, 1, 1, 1])
    damaged = {**r, "history": r["history"].replace("You gather 1 oak.", "Nothing happens.")}
    with pytest.raises(ValueError, match="history replay"):
        public_outcome(damaged)


def test_hidden_mutations_leave_reference_projection_unchanged():
    row = {"scores": {m: {"blind": [0]*5, "neutral": [1]*5, "aware": [2]*5, "swapped": [3]*5}
                      for m in MODELS}}
    panel = {"role": "current", "rows": [row]}
    mutated = copy.deepcopy(panel)
    for scores in mutated["rows"][0]["scores"].values():
        scores["aware"][1] = 9900.
        scores["swapped"][1] = -9990.
    for role in ("blind", "neutral"):
        assert projection(panel, role) == projection(mutated, role)
    mutated["rows"][0]["scores"][next(iter(MODELS))]["blind"][1] = 1
    assert projection(panel, "blind") != projection(mutated, "blind")


def test_games_never_split_and_reserved_rejected():
    names = [f"depdag_hist_d2_conf_{i:03}" for i in range(100)]
    declared = [n for n in names if not reserved(n)][:6]
    assert len(roster(declared, False, True)["evaluation"]) == 6
    with pytest.raises(ValueError, match="reserved"):
        roster(declared+[next(n for n in names if reserved(n))], False, True)
    g = np.repeat(declared, 3)
    labels = folds(g)
    assert len(set(labels)) == 4
    for name in declared:
        assert len(set(labels[g == name])) == 1


def test_predictor_isolated_from_realized_future_scores_and_costs():
    from forecast import train_pair
    from wf.research.ced_craft.common import Data

    rng = np.random.default_rng(12)
    m = next(iter(MODELS))
    games = [f"g{i}" for i in range(24)]
    rows = []
    for i, game in enumerate(games):
        for _ in range(2):
            ref = rng.normal(-0.6, 1, 5)
            shift = rng.normal(0, .7) + rng.normal(.1, .4, 5)
            r = {
                "game": game, "actions": ["craft board", "gather oak", "gather coal",
                                          "gather pine", "craft hinge"],
                "history": "Starting inventory: oak.",
                "tasks": {"aware": "Your task is to: craft a board.", "blind": "",
                          "swapped": "Your task is to: craft a hinge.", "neutral": "explore"},
                "scores": {m: {"blind": ref.tolist(), "aware": (ref+shift).tolist()}},
                "outcome": {"works": [True]*5, "regret": [1, 0, i % 2, 1, 0]},
            }
            rows.append(r)
    train = Data(rows, m, True)
    current = copy.deepcopy(rows[:3])
    for i, r in enumerate(current):
        r["game"] = f"new{i}"
    withheld = copy.deepcopy(current)
    for row in withheld:
        row["scores"][m]["aware"] = [1e9, -1e9, 1e9, -1e9, 1e9]
        row["outcome"]["regret"] = [0, 1, 1, 0, 1]
    inputs = []
    for source in (current, withheld):
        inputs.append([{**{k: v for k, v in row.items() if k != "outcome"},
                        "scores": {m: {"blind": row["scores"][m]["blind"]}}} for row in source])
    oracle_train = np.array([r["outcome"]["regret"] for r in rows])
    oracle_future = np.tile([1, 0, 1, 1, 0], (len(current), 1))
    args = (train, "aware", "blind", {"blind": 0., "aware": 0.}, oracle_train, oracle_future)
    from wf.conditional_forecast import encode
    outputs = [encode(train_pair(args[0], Data(ref, m), *args[1:])) for ref in inputs]
    assert outputs[0] == outputs[1]


def test_holm_keeps_full_frozen_family_with_missing_arm():
    from evaluate import holm
    tests = [{"p_one_sided": .015}, {"p_one_sided": .03}, {"p_one_sided": .9}]
    holm(tests)
    assert tests[0]["p_holm"] == .06
