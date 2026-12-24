import numpy as np
import pytest
import placebo as p


def fixture():
    i, h, q, s = np.meshgrid(np.arange(96), p.core.HIST, p.core.QS, [1,-1], indexing='ij')
    idx = {k:v.ravel() for k,v in dict(item=i, h=h, q=q, s=s, fold=i//48).items()}
    base = np.select([h=='H0', h=='Hn', h=='Hf'], [.5, 3/13, 0], default=1)
    e = s * q * np.log(3)
    target = base*np.exp(e)/(1-base+base*np.exp(e))
    score = (s*4 + e).ravel()
    idx.update(Bs=np.zeros(i.size), Bf=np.zeros(i.size), Ls=score, Lf=score,
               p0=base.ravel(), e=e.ravel(), truth=target.ravel(), rule=e.ravel(),
               blind=np.zeros(i.size))
    return p.replace(idx, idx['Bs'][::10], score)


def test_verbal_placebo_detects_odd_wording_bias():
    d = fixture()
    fits = [dict(a=1., b=1.)]*2
    v = d['L'][d['q']==0]
    reports, raw = p.fair_coin(d, v, fits, fits)
    assert reports['projected_placebo']['open']['movement'] == 0
    reports, raw = p.fair_coin(d, v + 2*d['s'][d['q']==0], fits, fits)
    np.testing.assert_allclose(raw['amplitude'],raw['s'])
    assert reports['projected_placebo']['open']['movement'] > .2
    assert reports['projected_placebo']['open']['A_minus_neutral'] > 0
    assert reports['projected_placebo']['open']['B_minus_neutral'] < 0


def test_jitter_preserves_prompt_reuse_and_analytic_bound():
    d = fixture()
    x = p.perturb(d, rng=np.random.default_rng(99))
    assert np.max(abs(x['projected']-d['projected'])) < 1.00001e-6
    assert np.max(abs(x['B']-d['B'])) < 1.00001e-6
    assert not np.any(np.ptp(x['B'].reshape(-1,10), axis=1))
    assert np.all(x['projected'][x['q']==0]==0)


def test_plants_discriminate_direction_and_naming():
    result = p.planted(fixture())['responders']
    assert result['bayesian']['raw_mse'] < 1e-25
    assert result['pure_naming']['mean_abs_raw_update'] == 0
    assert all(f['b']==0 for f in result['wrong_direction']['fits'])
    assert result['wrong_direction']['raw_mse'] > result['sign_only']['raw_mse'] > 0


def test_transition_endpoints_and_no_impact():
    np.testing.assert_allclose(p.signed_transition([0, .5, 1], .8), [.1, .5, .9])
    np.testing.assert_allclose(p.signed_transition([0, .5, 1], -.8), [.9, .5, .1])
    np.testing.assert_allclose(p.signed_transition([0, .2, 1], 0), .5)
    with pytest.raises(ValueError):
        p.signed_transition(-.1, .8)
    with pytest.raises(ValueError):
        p.signed_transition(.5, 2)


def test_verb_holdout_cannot_change_own_fit():
    d = fixture()
    verbs = ['v1']*48 + ['v2']*48
    old = p.verb_split(d, verbs)[0]['projected']['fit'][0]
    d['projected'][d['item']<48] = 100
    new = p.verb_split(d, verbs)[0]['projected']['fit'][0]
    assert old['a'] == new['a'] and old['b'] == new['b']
    assert old['open_mse'] != new['open_mse']
