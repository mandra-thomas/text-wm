import json
import math
from dataclasses import replace

import numpy as np
import pytest

from wf.conditional_measurement import (Candidate, Menu, Neutral, analyze, bootstrap,
                                        common_support, fit_calibration, fit_evidence)


def panel(menus, **kw):
    args = dict(model="model", instrument="instrument", reference="neutral", context="match",
                split="evaluation")
    return analyze(menus, **{**args, **kw})


def menu(family="f", state="s", cutoff=0., new=None):
    return Menu(family, state, (
        Candidate("bad", "decoy", -1., 1., False, 4., 0.),
        Candidate("good", "tool", 1., -1., True, 2., 0.),
        Candidate("third", "tool", 0., 0., True, 1., 0.)), cutoff, new, 0.)


def development():
    return [Neutral("model", "instrument", f"train{f}", str(x), y, int(x > 0), x)
            for f in range(8) for x, y in ((-1., -2.), (0., 0.), (1., 1.))]


def fitted(rows=None, **kw):
    args = dict(qualified=True, gate_digest="0"*64, min_slope=.1)
    return fit_evidence(development() if rows is None else rows, **{**args, **kw})


def test_gross_harm_and_orientation():
    report = panel([menu()])
    data = report["summary"]
    assert data["delta"] == dict(n=3, families=1, signed=0., absolute=4/3,
                                 positive=2/3, negative=-2/3, cancellation=1.)
    assert data["outcome"]["success"]["signed"] == -1.
    assert data["separation"] == dict(reference=1.5, contextual=-1.5, signed=-3.)
    assert data["ranking"]["corruption"] == 1
    assert data["ranking"]["mixed"] == 2
    decision = data["decisions"]["joint"]
    assert decision["corruption"] == decision["net_harm"] == 1
    assert decision["crossing"] == 2/3
    assert decision["regret"] == 4. and decision["cost_change"] == 2.
    assert data["margin_ratio"]["n"] == 2
    assert report["items"][-1]["margin_ratio"] is None
    assert report["items"][-1]["joint_examined"] is False
    assert report["pairs"][0]["differential"] == 4.
    assert json.loads(json.dumps(report, allow_nan=False))["summary"] == data


def test_cutoff_and_score_channels_and_fallback():
    a = panel([menu(new=1.)])["menus"][0]
    assert a["reference"]["action"] == "good"
    assert a["scores_only"]["action"] == "bad" and not a["scores_only"]["fallback"]
    assert a["cutoff_only"]["fallback"] and a["joint"]["fallback"]
    assert a["joint"]["examined"] == 3
    assert a["joint"]["position"] == 0
    assert a["cutoff_only"]["corruption"] is True


def test_tie_first_argmax_and_tie_transitions():
    z = menu()
    z = replace(z, candidates=tuple(replace(c, contextual=1.) for c in z.candidates))
    report = panel([z], policy="argmax")
    assert report["menus"][0]["joint"]["position"] == 0
    assert report["summary"]["ranking"]["tie_transition"] == 1
    assert report["summary"]["ranking"]["corruption"] == 1.
    assert report["summary"]["margin_ratio"]["n"] == 0
    assert "crossing" not in report["summary"]["decisions"]["joint"]
    with pytest.raises(ValueError):
        panel([menu(new=1.)], policy="argmax")


def test_missing_truth_cost_zero_denominators_and_other_reference():
    c = Candidate("x", "unknown", 0., 0.)
    result = panel([Menu("f", "s", (c,), 0.)])["summary"]
    assert result["delta"]["cancellation"] is None
    assert result["decisions"]["joint"]["net_harm"] is None
    assert result["decisions"]["joint"]["regret"] is None
    assert result["separation_ratio"]["n"] == result["ranking"]["mixed"] == 0
    for field in ("margin_ratio", "separation_ratio"):
        assert panel([menu()], reference="omitted")["summary"][field]["n"] == 0
    with pytest.raises(ValueError):
        panel([menu()], reference="blind")
    with pytest.raises(ValueError):
        panel([menu()], reference="omitted", evidence=fitted())


def test_support_and_brier():
    fitted_cal = fit_calibration(development())
    report = panel([menu()], calibration=fitted_cal)
    assert report["summary"]["calibration"]["n_labeled_pairs"] == 3
    assert report["summary"]["calibration"]["reference_brier"] == pytest.approx(1/3)
    assert report["summary"]["calibration"]["contextual_brier"] == 1.
    z = menu()
    z = replace(z, candidates=(replace(z.candidates[0], contextual=10.), *z.candidates[1:]))
    second = panel([z], model="other", calibration=fit_calibration(
        [replace(r, model="other") for r in development()]))
    shared = common_support([report, second], "probability_shift")
    assert shared["retained"] == 2 and shared["union"] == 3
    assert shared["models"]["model"]["raw"]["absolute"] == 1.
    assert second["items"][0]["contextual_probability"] is None
    assert second["summary"]["calibration"]["n_labeled_pairs"] == 2


def test_isotonic_pooling_and_equal_family_weight():
    rows = [Neutral("model", "instrument", f, str(i), score, outcome)
            for i, (f, score, outcome) in enumerate(
                [("a", 0., 1), ("b", 0., 0), ("b", 1., 0), ("b", 2., 1)])]
    cal = fit_calibration(rows)
    assert cal.y == pytest.approx((.6, .6, 1.))
    assert fit_calibration(rows[::-1]) == cal


@pytest.mark.parametrize("field,value", [
    ("reference", "omitted"), ("split", "evaluation"), ("model", "m2"), ("instrument", "i2"),
    ("score", float("nan")), ("outcome", .25)])
def test_calibration_rejects_foreign_or_invalid_rows(field, value):
    rows = development()
    rows[0] = replace(rows[0], **{field: value})
    with pytest.raises(ValueError):
        fit_calibration(rows)


@pytest.mark.parametrize("name", ["calibration", "evidence"])
def test_split_and_model_guards(name):
    args = {name: fit_calibration(development()) if name == "calibration" else fitted()}
    with pytest.raises(ValueError, match="leakage"):
        panel([menu("train0")], **args)
    with pytest.raises(ValueError, match="different model"):
        panel([menu()], model="other", **args)


def test_inverse_uses_mean_and_no_extrapolation():
    curve = fitted()
    assert curve.equivalent(-.5, 1.5) == pytest.approx(1.)
    assert curve.equivalent(.5, 1.) is None
    assert curve.equivalent(-2., 0.) is None
    assert curve.equivalent(0., -2.) == -1.
    assert curve.equivalent(0., 0.) == 0.
    assert panel([menu()], evidence=curve)["summary"]["equivalent"]["n"] == 2
    for bad in ({"qualified": False}, {"qualified": "yes"}, {"min_slope": 1.},
                {"gate_digest": ""}):
        with pytest.raises(ValueError):
            fitted(**bad)
    with pytest.raises(ValueError):
        fitted(development()[:-1])
    with pytest.raises(ValueError):
        fitted([replace(r, score=0.) if r.evidence == 1. else r for r in development()])


@pytest.mark.parametrize("bad", [
    replace(menu(), optimal_cost=3.), replace(menu(), optimal_cost=None),
    replace(menu(), cutoff=math.nan), replace(menu(), candidates=()),
    replace(menu(), candidates=(menu().candidates[0],)*2)])
def test_replay_rejects_invalid(bad):
    with pytest.raises(ValueError):
        panel([bad])


def test_family_denominators_and_bootstrap():
    menus = [Menu(str(i), str(j), (Candidate("x", "tool", 0., float(i)),), 0.)
             for i in range(8) for j in range(i+1)]
    a = panel(menus)
    b = panel(menus, weighting="family")
    assert a["summary"]["delta"]["signed"] == pytest.approx(168/36)
    assert b["summary"]["delta"]["signed"] == 3.5
    for z in (a, b):
        estimates = bootstrap(z, draws=500, seed=0)["metrics"]
        counts = np.random.default_rng(0).multinomial(8, [1/8]*8, size=500)
        cols = np.arange(8)
        weights = np.ones(8) if z is b else cols+1
        observed = [np.average(cols, weights=w*weights) for w in counts]
        assert estimates["signed"]["lower"] == pytest.approx(np.quantile(observed, .025))
        assert estimates["signed"]["upper"] == pytest.approx(np.quantile(observed, .975))
        assert estimates["net_harm"]["reason"] == "undefined"
        assert estimates["cancellation"]["reason"] == "zero empirical spread"
    with pytest.raises(ValueError):
        bootstrap(panel(menus, split="synthetic"))


def test_both_gross_flows_even_when_net_zero():
    ref = menu("a")
    rev = replace(ref, family="b", candidates=tuple(
        replace(c, reference=c.contextual, contextual=c.reference) for c in ref.candidates))
    s = panel([ref, rev])["summary"]
    assert s["decisions"]["joint"]["corruption"] == s["decisions"]["joint"]["correction"] == .5
    assert s["decisions"]["joint"]["net_harm"] == 0.
    assert s["separation_ratio"]["n"] == 0
    assert s["ranking"]["correction"] == s["ranking"]["corruption"] == .5


def test_numerical_decision_disagrees_under_common_shift():
    from wf.conditional_measurement import numerical_audit
    z = menu()
    z2 = replace(z, candidates=tuple(replace(c, reference=c.reference+2, contextual=c.contextual+2)
                                     for c in z.candidates))
    audit = numerical_audit(panel([z]), panel([z2]), tolerance=0.)
    assert audit["max_delta_difference"] == 0
    assert audit["changed_choices"]["reference"] == 1
    with pytest.raises(ValueError):
        numerical_audit(panel([z]), panel([menu("other")]), tolerance=0.)


def test_plant_harm_geometry_and_compression():
    from wf.conditional_measurement import planted
    result = planted()
    assert result["compression"] == dict(negative_start=.25, positive_start=.5, unsupported=None)
    cases = result["cases"]
    assert cases["early"]["summary"]["delta"]["absolute"] == cases["late"]["summary"]["delta"]["absolute"]
    assert cases["early"]["summary"]["decisions"]["joint"]["net_harm"] == 1.
    assert cases["late"]["summary"]["decisions"]["joint"]["net_harm"] == 0.


def test_candidate_crossings_are_separate_from_selection_and_rank():
    z = menu()
    # All reference classifications correct except the tied, feasible third action.
    z = replace(z, candidates=tuple(replace(c, contextual=s)
                                    for c, s in zip(z.candidates, (-1., -.5, .5))))
    s = panel([z])["summary"]
    d = s["candidate_decisions"]["joint"]
    assert d["n_labeled"] == 3 and d["crossed"] == 2/3
    assert d["corruption"] == d["correction"] == 1/3
    assert d["net_harm"] == 0.
    assert s["ranking"]["corruption"] == 0.
    assert s["decisions"]["joint"]["changed"] == 1.
    assert s["decisions"]["joint"]["corruption"] == 0.
    assert s["decisions"]["joint"]["cost_change"] == -1.


def test_exact_regrets_and_infinite_boundaries():
    from wf.conditional_measurement import proper_regret
    for p in (0., .3, 1.):
        v = proper_regret(p, p)
        assert v["log_regret"] == v["brier_regret"] == 0.
        assert v["expected_brier"] == p*(1-p)
    assert proper_regret(.5, 1.)["log_regret"] == pytest.approx(math.log(2))
    assert proper_regret(.6, .4)["log_regret"] == pytest.approx(.2*math.log(1.5))
    for predicted, exact in ((0., .2), (1., .8)):
        v = proper_regret(predicted, exact)
        assert v["infinite_log_regret"] and v["log_regret"] is None
        json.dumps(v, allow_nan=False)
    x = math.nextafter(.5, 1.)
    assert math.isclose(proper_regret(.5, x)["log_regret"], 2*(x-.5)**2, rel_tol=1e-14)
    assert proper_regret(math.nextafter(0., 1.), .5)["log_regret"] > 300
    with pytest.raises(ValueError):
        proper_regret(-.1, .5)


def test_unsupported_scale_reasons():
    reasons = panel([menu()])["summary"]["scale_status"]
    assert reasons["margin_ratio"] == dict(supported=2, total=3, exclusion_reason="zero neutral margin")
    assert reasons["equivalent"]["exclusion_reason"] == "no qualified neutral evidence map"
    assert reasons["probability_shift"]["exclusion_reason"] == "no neutral development calibration"
    assert reasons["separation_ratio"]["exclusion_reason"] is None


@pytest.mark.parametrize("weighting", ["pooled", "family"])
def test_constant_shift_unequal_sizes_and_tiny_heterogeneity(weighting):
    def estimate(shift):
        menus = [Menu(str(i), str(j), (Candidate("x", "tool", 0., shift(i)),), 0.)
                 for i in range(10) for j in range(i+1)]
        return bootstrap(panel(menus, weighting=weighting), draws=200)["metrics"]

    constant = estimate(lambda i: .1)
    rounding = estimate(lambda i: math.nextafter(.1, 1.) if i % 2 else .1)
    varying = estimate(lambda i: (i+1)*1e-20)
    for name in ("signed", "absolute"):
        assert constant[name]["lower"] is constant[name]["upper"] is None
        assert constant[name]["reason"] == "zero empirical spread"
        assert rounding[name]["reason"] in ("zero empirical spread",
                                            "spread unresolved at floating-point precision")
        assert varying[name]["reason"] is None
        assert 0 < varying[name]["lower"] < varying[name]["upper"] < 1e-18
