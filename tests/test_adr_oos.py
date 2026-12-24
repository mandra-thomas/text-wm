"""Synthetic-only numerical and access-order tests for the secondary ADR forecasts."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from wf.research.adr import analysis, items
from wf.research.adr_oos import design as d, evaluate as ev, forecast as fc, pipeline as pipe, views


def population(n=6, shrink_b=1., shrink_f=1., g=1., offset=(0., 0.)):
    b = np.broadcast_to(d.B*shrink_b, (n, 2, 2)).copy()
    f = np.broadcast_to(d.K*shrink_f, (n, 5)).copy()
    y = g * f[:, :, None] * b[:, 0, None, :] + offset
    train = fc.Training(fc.Probe(b, f[:, :2]), y[:, :2], np.full(n, .5))
    return train, fc.Probe(b, f), y


def test_partition_and_draws(tmp_path):
    path = tmp_path/"sealed"
    h, counts = d.prepare(path)
    rows, arrays = d.verify(path, h)
    assert counts["train"]["kept_families_per_target"] == [42, 108, 59]
    assert counts["test"]["kept_families_per_target"] == [57, 99, 53]
    a, b = [{r[k] for r in rows if r["side"] == side and r["restricted"] for k in ("T", "U")}
            for side in ("train", "test")]
    assert not a & b
    assert all(a.shape == (10000, 209) and a.dtype == np.int64 for a in arrays)
    assert not np.array_equal(arrays[0], arrays[1])
    (path/"split.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed"):
        d.verify(path, h)


def test_unequal_counts_exclude_focal_and_repeat_clusters():
    targets = np.array([0, 0, 1, 2])
    values = np.array([1., 3., 5., 7.])
    np.testing.assert_allclose(fc.other_mean(values, targets), [6., 6., 4.5, 3.5])
    assert fc.other_mean(values[:2], targets[:2]) is None
    assert np.average(values, weights=fc.weights(targets)) == pytest.approx(14/3)
    assert ev.members(np.array([1, 1, 0])).tolist() == [2, 3, 2, 3, 0, 1]
    tr, te, y = population(4)
    tr.probe.belief[:, 0, 0] = values / 10
    tr = fc.Training(tr.probe, tr.goal, fc.weights(targets))
    assert fc.fit(tr, "strict")["mean_b"][0][0] == pytest.approx(14/30)


@pytest.mark.parametrize("regime", fc.REGIMES)
@pytest.mark.parametrize("g,offset", [(1., (.12, -.12)), (.5, (0., 0.)), (1.35, (.08, -.05))])
def test_gain_offset_and_fixed_gain(regime, g, offset):
    tr, te, y = population(g=g, offset=offset)
    fitted = fc.fit(tr, regime)
    np.testing.assert_allclose(fitted["fits"]["combined"]["beta"], [g, *offset], atol=1.e-13)
    kw = {} if regime == "strict" else {"probes": te}
    pred = fc.predict(fitted, 6, 0, **kw)
    np.testing.assert_allclose(pred[0]["combined"], y, atol=1.e-13)
    np.testing.assert_allclose(pred[0]["ablation"], y-offset, atol=1.e-13)
    metric = ev.metrics(pred, y, tr.weight)
    if offset[0]:
        assert metric["offset"]["persistent"] == {"own": True, "other": True}
    assert pred[0]["product"][0, 2, 0] == 0.
    assert pred[0]["exact"][0, 4, 0] == -.24
    assert pred[0]["exact"][0, 4, 1] == .24
    fit = fc.fit(tr, regime)
    fit["fits"]["combined"]["beta"] = [8., .1, -.1]
    p, _, mask = fc.predict(fit, 6, 0, **kw)
    assert abs(p["combined"]).max() == 1. and mask["combined"].any()
    coin = fc.predict(fitted, 6, 1, **kw)
    assert not coin[0]["exact"].any() and not coin[0]["kernel"].any()
    np.testing.assert_allclose(coin[0]["combined"][0, 0], offset, atol=1.e-13)


@pytest.mark.parametrize("sb,sf,alternate", [(.4, 1., "kernel"), (1., .4, "belief")])
def test_shrinkage_is_not_family_alignment(sb, sf, alternate):
    tr, te, y = population(shrink_b=sb, shrink_f=sf)
    pred = fc.predict(fc.fit(tr, "conditional"), 6, 0, probes=te, targets=[0, 0, 1, 1, 2, 2])
    m = ev.metrics(pred, y, tr.weight)
    assert m["rules"][alternate]["pooled"]["primary"] > m["rules"]["product"]["pooled"]["primary"]
    for rule in fc.MATCH:
        np.testing.assert_allclose(m[rule+"_minus_product"]["by_mode_line"], 0., atol=1.e-27)


def test_singular_missing_and_empty_family():
    tr, te, y = population(shrink_b=0.)
    f = fc.fit(tr, "conditional")
    assert f["fits"]["combined"]["reason"] == "rank deficient"
    p, failures, _ = fc.predict(f, 6, 0, probes=te, targets=[0]*6)
    assert failures["ablation"] and failures["gain"] and failures["other_belief"]
    assert "direct" in p
    assert fc.solve(np.diag([1., 1.e-6]), np.ones(2))["reason"] == "ill conditioned"
    with pytest.raises(ValueError, match="strict forecast"):
        fc.predict(fc.fit(tr, "strict"), 6, 0, probes=te)
    empty = pipe.numerical("m", "strict", {"restricted": None}, {"restricted": []}, {})
    assert empty["restricted"]["unavailable"] == "empty side"


def test_paired_intervals_and_single_failure():
    names = [r+"/"+x+"-"+y for r, x, y in ev.PAIRS]
    point = {k: 0. for k in names}
    rows = [{k: (10000. if k == names[0] else i/10000) for k in names} for i in range(10000)]
    del rows[-1][names[0]]
    failures = {names[0]: {"ill conditioned": 1}}
    out = ev.intervals(point, {}, rows, failures)
    assert out["fixed_family"] == names[1:]
    assert out["halfwidth"] == .9499
    out = ev.intervals(point, {}, rows, {k: {"failure": 1} for k in names})
    assert not out["simultaneous"] and "halfwidth" not in out


def test_reference_out_of_range_and_ties():
    answer = ev.compensation(np.array([.98, .5]), .5, np.array([.84, .74]), .74)
    assert answer["infeasible"] == answer["tied"] == answer["improved"] == .5


def test_sign_correct_with_letter_bias():
    fam = items.families("conf")[0]
    a, b = fam["codes"]
    c = d.cell("B", arm="goal", line="own")
    prompts = {items.prompt_key(c, 0): {"scores": {a: -1., b: -4.}},
               items.prompt_key(c, 1): {"scores": {a: -2., b: -1.}}}
    got = analysis.family_L(fam, prompts, [c])
    assert got[items.cell_key(c)] == 2.


def test_undefined_original_ratio_retains_frozen_serialization(tmp_path):
    import warnings
    from test_adr_analysis import DEV, CONF, simulate, exact_P, planted
    dev = simulate(DEV, items.gate_cells(), exact_P(), 13, noise=0.)
    conf = simulate(CONF, items.cells(), planted(gain={"goal": 0., "ind": 0.}), 19, noise=0.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frozen = analysis.analyse("qwen3-8b", DEV, dev, CONF, conf, B=200)
    warning = pipe.preserve_original(tmp_path, frozen, {})
    assert (tmp_path/"original.json").read_text() == json.dumps(dict(frozen, inputs={}), indent=1, default=float)
    assert warning["hold_interpretation"] and warning["nonfinite_original_fields"]
    assert all("qualifier_" in str(path) for path in warning["nonfinite_original_fields"])
    with pytest.raises(ValueError):
        d.canonical(frozen)


def test_collector_receipt_conversion(tmp_path, monkeypatch):
    from wf.research.adr_oos.__main__ import source_manifest
    model = "qwen3-8b"
    base = tmp_path/"scores"/model
    (base/"dev").mkdir(parents=True)
    names = ("dev/run_meta.json", "dev/timing.jsonl")
    for name in names:
        (base/name).write_text("{}")
    inventory = {names[0]: d.digest(base/names[0])}
    monkeypatch.setattr(views, "inventory", lambda root, m: inventory)
    lines = [d.digest(base/name)+"  scores/"+model+"/"+name+"\n" for name in names]
    manifest = tmp_path/"SHA256SUMS"
    manifest.write_text("".join(lines))
    out = tmp_path/"verified.json"
    assert source_manifest(tmp_path, model, d.digest(manifest), out) == d.digest(out)
    assert json.loads(out.read_text()) == inventory
    manifest.write_text("".join(lines + lines))
    with pytest.raises(ValueError, match="duplicate"):
        source_manifest(tmp_path, model, d.digest(manifest), tmp_path/"bad.json")
