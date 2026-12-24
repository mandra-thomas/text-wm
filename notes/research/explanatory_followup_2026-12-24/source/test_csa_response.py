"""Synthetic checks and agreement with the published archival summary."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('csa_response', HERE/'csa_response.py')
csa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(csa)


def planted(g, n):
    x = np.array([-.5, .5])
    return (np.asarray(g)[:, None, None, None]*x[None, None, :, None]+
            np.asarray(n)[None, :, None, None]*x[None, None, None, :])


def test_normative():
    d = np.array([-csa.Z, 0, csa.Z])
    a = planted(d, d)
    np.testing.assert_allclose(csa.response(a), [d, d])
    assert csa.contrasts(a)['objective/secant'] == pytest.approx(1)
    for key, v in csa.conflict_fit(a).items():
        np.testing.assert_allclose(v, 0, atol=1e-13, err_msg=key)


def test_nonlinear_and_naming():
    a = planted([3, 5, 17], [-4, 6, 24])
    r = csa.contrasts(a)
    assert r['objective/midpoint_error'] == 5
    assert r['notice/midpoint_error'] == 4
    assert r['gap/anti_minus_random'] == 8
    np.testing.assert_allclose(csa.conflict(a), [7, 27, 13, -7])
    p = csa.conflict_fit(a)
    for key in ['separate', 'specific_names']:
        np.testing.assert_allclose(p[key], csa.conflict(a))
    np.testing.assert_allclose(p['naming'], [-1, 11, 11, -1])
    np.testing.assert_allclose(p['shared_quadratic'], [-1, 20, 20, -1])
    np.testing.assert_allclose(csa.anti_fit(csa.response(a)[:, 1:])['role_linear'], [-7, -12])


def test_neutral_decomposition_and_pairing():
    rng = np.random.default_rng(128)
    a = csa.pairs(rng.normal(size=(20, 2, 3, 3, 2, 2)))
    neutral = csa.pairs(rng.normal(size=(20, 2, 3, 2)))
    r = csa.contrasts(a, neutral)
    for q, name in zip([1, 5, 9], ['anti', 'random', 'reliable']):
        np.testing.assert_allclose(r[f'neutral/r{q}/target']-r[f'neutral/r{q}/other'],
                                   r['objective/'+name])
    for key in ['11', '19', '91', '99']:
        prefix = 'conflict_neutral/'+key+'/'
        np.testing.assert_allclose(r[prefix+'target']-r[prefix+'other']+r[prefix+'reference_difference'],
                                   r['conflict/'+key])
    assert csa.pairs(np.array([1., 5., 3., 9.])).tolist() == [3., 6.]


def test_no_fit_leakage(monkeypatch):
    monkeypatch.setattr(csa, 'REPS', 30)
    rng = np.random.default_rng(2026)
    a = rng.normal(size=(16, 3, 3, 2, 2))
    before = csa.forecasts(a)
    a[8:] += rng.normal(size=a[8:].shape)*100
    a[:8, 0, 1] *= 100
    a[:8, 1, 0] *= 100
    changes = csa.forecasts(a)
    for k, val in changes['anti'].items():
        for role in ('objective', 'notice'):
            assert val['cells'][role]['predicted'] == before['anti'][k]['cells'][role]['predicted']
    for i, j in csa.K:
        a[:8, i, j] += rng.normal(size=a[:8, i, j].shape)
    assert csa.forecasts(a) == changes


def test_pair_loss_and_refit(monkeypatch):
    monkeypatch.setattr(csa, 'REPS', 80)
    a = np.stack([planted([3, 5, 7], [5, 6, 7])]*8)
    a[0, 2, 1, 1, :] += 4
    a[4:, 0, 1, 1, :] += [1, 1]
    result = csa.forecasts(a)
    role = result['anti']['role_linear']
    assert role['cells']['objective']['predicted'] == 2
    assert role['cells']['objective']['observed'] == 4
    assert role['mae'][0] == pytest.approx(1)
    assert role['mae'][2] > role['mae'][1]
    assert result['posthoc_gap']['role_linear']['signed_gap_error'][0] == pytest.approx(-2)


def test_archive_and_gate_preservation():
    data = json.loads((HERE/'metrics.json').read_text())['models']
    assert len(data) == 3
    for model, d in data.items():
        assert d['checks'] == 78 and d['max_abs_discrepancy'] < 1e-9
        if model.startswith('qwen'):
            assert 'codes' not in d and 'continuations' not in d
            assert not d['gates']['G2']
    d = data['gemma4-31b-it']
    assert d['continuations']['pairs'] == d['codes_matched']['pairs'] == 16
    for order, expected in [('objective_first', [8.47, -.14, 2.98]), ('notice_first', [2.88, 1.80, 1.27])]:
        e = d['continuations']['estimates'][order]
        actual = [e[k][0] for k in ('objective/anti', 'notice/anti', 'gap/anti_minus_random')]
        np.testing.assert_allclose(actual, expected, atol=.005)
