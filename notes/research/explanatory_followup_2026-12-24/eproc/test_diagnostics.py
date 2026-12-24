"""CPU-only frozen-generator and programmed-response checks."""
import gzip
import json
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import pytest

import diagnostics as d
from controls import plant
from wf.evidence_processing import report
from wf.evidence_processing.stimuli import prompts


def test_reciprocal_matching():
    for split, count, want in (('dev', 48, 3), ('confirm', 120, 18), ('confirm', 240, 48)):
        fs = d.families(split, count)
        pairs = d.matching(fs)
        assert len(pairs) == want and len(set(sum(pairs, ()))) == 2*want
        for i, j in pairs:
            a, b = fs[i], fs[j]
            assert a['target'] == b['other'] and a['other'] == b['target']
            assert a['wording'] == b['wording']


def test_equivalent():
    assert len(d.PATHS) == 30
    assert ((50, 1), (75, 0)) in d.PATHS and ((75, 0), (90, -1)) in d.PATHS
    fs = d.families('dev')
    for kind in ('bias', 'common', 'misencoded'):
        panel = plant(fs, kind)
        eq = d.equivalent(panel, 2)
        assert len(eq) == 60
        assert all(z['order_reversal']['mean'] == 0 for z in eq.values())
        value = np.mean([z['absolute']['mean'] for z in eq.values()])
        assert value == pytest.approx(.9625 if kind == 'misencoded' else 0)
        assert d.possible(panel[50][0, 0, :, 1:, 2])


def test_certificates_and_failed_solver(monkeypatch):
    assert d.possible(np.zeros((3, 5)))
    bad = np.zeros((3, 5))
    bad[0, 1] = .1
    bad[1, 1] = -.1
    assert not d.possible(bad)
    assert d.possible(bad, d.MARGIN)
    # The two task orders swap across reports even with all updates positive.
    assert not d.possible(np.array([[1, 3, 5, 7, 9], [0, 4, 6, 8, 10], [-1, 2, 3, 4, 5]]))
    d._possible.cache_clear()
    monkeypatch.setattr(d, 'linprog', lambda *a, **k: SimpleNamespace(status=4, message='failed'))
    with pytest.raises(RuntimeError, match='uncertified'):
        d.possible(bad)


def test_individual_reversals():
    fs = d.families('dev')
    z = d.constraints(plant(fs, 'mixed'))['0.0']
    v = z['AB/1']['combined']
    assert v['mean_first']['mean'] > 0 > v['mean_second']['mean']
    assert v['opposite']['mean'] == z['combined']['infeasible']['mean'] == 0
    y = d.constraints(plant(fs, 'response'))[str(d.MARGIN)]
    assert y['combined']['infeasible']['mean'] == 1
    assert y['AB/1']['same_direction_all_maps_both_questions']['mean'] == 1


def test_tie_and_disjointness():
    assert d.regret(np.array([0, 1, -1]), .75, .25).tolist() == [.25, 0, .5]
    fs = d.families('dev')
    panel = plant(fs, 'bias')
    ranking = d.ranking(panel, fs, 2)
    assert ranking['overall']['switch']['mean'] == pytest.approx(.28)
    assert ranking['overall']['regret_change']['mean'] == pytest.approx(.084)
    assert ranking['cells']['0/0/left']['switch']['mean'] == 0
    assert ranking['cells']['0/0/left']['named_margin']['mean'] > 0
    assert ranking['cells']['0/0/right']['named_margin']['mean'] < 0
    with pytest.raises(ValueError, match='overlapping'):
        d.analyze(panel, fs, panel, fs)


def test_support_and_loss():
    fs = d.families('dev')
    train = plant(fs, 'bent')
    fit = d.Forecast(train, 2)
    for size in (120, 240):
        test_fs = d.families('confirm', size)
        test = plant(test_fs, 'bent')
        rank = d.ranking(test, test_fs, 2, fit, train)
        loss = rank['full_forecast']
        assert loss['response']['switch_error']['mean'] == 0
        assert loss['confidence']['switch_error']['mean'] == pytest.approx(.16)
        assert loss['bias']['switch_error']['mean'] == pytest.approx(.28)
        assert ('nonlinear' in loss) == (size == 240)
        if size == 240:
            assert loss['nonlinear']['switch_error']['mean'] == pytest.approx(.28)
        assert (rank['cells']['1/0/left']['forecast']['matched'] is None) == (size == 120)
        assert all(z['forecast']['full']['response']['mae']['mean'] < 1e-12
                   for z in d.equivalent(test, 2, fit, train).values())
    assert np.isnan(fit.predict(np.array([1e6]), 0, (50, 0))['nonlinear'][0])
    assert d.summarize(np.zeros((4, 5)))['ci95'] is None


def test_exact_tensor_orientation():
    fs = d.families('dev', 1)
    rows = [dict(r, score=dict(L_raw=3. if r['question']=='success' else -5.))
            for p in ('ab', 'c') for r in prompts(fs[0], p)]
    out = d.from_rows(rows, fs, 'c')
    assert all(np.all(z == [3, 5, 4]) for z in out.values())
    with pytest.raises(ValueError):
        d.from_rows(rows+rows, fs, 'c')
    with pytest.raises(ValueError):
        d.from_rows(rows[:-1], fs, 'c')


def test_sealed_development_and_gate_preflight(tmp_path, monkeypatch):
    model = report.MODEL_TAGS[0]
    release, gates = {}, {}
    for stage in ('smoke', 'dev'):
        folder = tmp_path/model/stage
        folder.mkdir(parents=True)
        gate = dict(stage=stage, model=model, reasons=[], repeat_status='pass',
                    precision_status='pass', scope='sampled_precision_checked')
        gate['pass'] = True
        (folder/'gates.json').write_text(json.dumps(gate))
        gates[stage] = gate.copy()
        metrics = dict(gate=gate.copy(), earlier_gates={s: gates[s] for s in report.PREREQS[stage]})
        (folder/'metrics.json').write_text(json.dumps(metrics))
        (folder/'report.md').write_text('')
        with gzip.open(folder/'families.jsonl.gz', 'wt') as f:
            if stage == 'dev':
                (folder/'curves.png').write_bytes(b'')
                for fam in d.families('dev'):
                    records = [{**{k: row[k] for k in ('panel', 'key', 'prior', 'mapping', 'task',
                               'history', 'question', 'polarity', 'kind', 'truth')},
                               'L_raw': 2*row['polarity'], 'mass': .95} for row in prompts(fam)]
                    f.write(json.dumps(dict(family_id=fam['family_id'], records=records))+'\n')
        report.write_seal(folder)
        release[stage] = report._verified_seal(folder, stage)
    panel, _, _ = d.admitted_development(tmp_path, model, 'dev', release)
    assert np.all(panel[50] == 2)
    with pytest.raises(ValueError, match='release binding'):
        d.admitted_development(tmp_path, model, 'dev', {})
    metrics['earlier_gates']['smoke']['scope'] = 'computation_specific'
    (folder/'metrics.json').write_text(json.dumps(metrics))
    report.write_seal(folder)
    release[stage] = report._verified_seal(folder, stage)
    with pytest.raises(ValueError, match='predecessor gate'):
        d.admitted_development(tmp_path, model, 'dev', release)
    gate['pass'] = False
    (folder/'gates.json').write_text(json.dumps(gate))
    report.write_seal(folder)
    release[stage] = sha256((folder/'SHA256SUMS').read_bytes()).hexdigest()
    monkeypatch.setattr(report, '_verified_seal', lambda *a: pytest.fail('opened outcomes before gates'))
    with pytest.raises(ValueError, match='not assessable'):
        d.admitted_development(tmp_path, model, 'dev', release)


def test_prospective_lock():
    fs, te = d.families('dev'), d.families('confirm', 120)
    train = d.Panel({50: plant(fs, 'bent')[50]}, 'dev')
    held = d.Panel({50: plant(te, 'bent')[50]}, 'dev')
    identity = dict(model=report.MODEL_TAGS[0], stage='dev', n_confirm=120,
                    **{k+'_sha256': sha256(k.encode()).hexdigest()
                       for k in ['development_release', 'plan', 'manifest', 'numerical_path', 'native_source']})
    identity['fit_sha256'] = sha256(d.fit_lock(train, fs, identity)).hexdigest()
    neutral = {50: held[50][:, :, 2]}
    with pytest.raises(ValueError, match='release identity'):
        d.forecast_lock(train, fs, neutral, te, 'arbitrary label')
    with pytest.raises(ValueError, match='split or identity'):
        d.forecast_lock(train, fs, {50: neutral[50][:1]}, te[:1], identity)
    with pytest.raises(ValueError, match='split or identity'):
        d.forecast_lock(train, fs, neutral, te, dict(identity, fit_sha256='0'*64))
    lock = d.forecast_lock(train, fs, neutral, te, identity)
    held[50][:, :, 0] += 1
    assert lock == d.forecast_lock(train, fs, neutral, te, identity)
    with pytest.raises(ValueError, match='only complete neutral'):
        d.forecast_lock(train, fs, held, te, identity)
    digest = sha256(lock).hexdigest()
    assert d.analyze(held, te, train, fs, identity=identity, lock_sha256=digest)['lock_sha256'] == digest
    held[50][:, :, 2] += 1
    with pytest.raises(ValueError, match='prospective forecast lock'):
        d.analyze(held, te, train, fs, identity=identity, lock_sha256=digest)


def test_all_evaluation_families_required_besides_dyads():
    fs, te = d.families('dev'), d.families('confirm', 240)
    train, test = plant(fs, 'bent'), plant(te, 'bent')
    used = {i for pair in d.matching(te) for i in pair}
    unpaired = sorted(set(range(len(te))) - used)
    assert len(unpaired) == 144
    for z in test.values():
        z[unpaired[::2]] += 8.
        z[unpaired[1::2]] -= 8.
    assert all(x['pass'] for x in report.neutral_checks(test[50]).values())
    assert all(x['pass'] for x in report.prior_checks(test).values())
    rank = d.ranking(test, te, 2, d.Forecast(train, 2), train)
    pred = rank['cells']['1/1/left']['forecast']
    info = pred['nonlinear_support']
    assert info['development_families']['pass']
    assert info['evaluation_dyads']['pass']
    assert info['evaluation_dyads']['n_dyads'] == info['evaluation_dyads']['n'] == 48
    assert info['evaluation_families']['n_families'] == 96
    assert info['evaluation_families']['n'] == 240
    assert not info['evaluation_families']['pass']
    assert pred['matched'] is None and 'nonlinear' not in rank['full_forecast']
    assert rank['full_forecast']['neutral_only']['switch_error']['mean'] == pytest.approx(.28)
    assert rank['full_forecast']['response']['switch_error']['mean'] == 0


def test_bound_presentation_key_and_tolerance():
    fs = d.families('dev', 1)
    rows = [dict(r, score=dict(L_raw=0.)) for r in prompts(fs[0], 'explicit')]
    panel = d.from_rows(rows, fs, 'explicit')
    with pytest.raises(ValueError, match='frequency base'):
        d.ranking(panel, fs, 2)
    rows[0]['prompt_sha256'] = '0'*64
    with pytest.raises(ValueError, match='presentation drift'):
        d.from_rows(rows, fs, 'explicit')
    mixed = ([dict(r, score=dict(L_raw=0.)) for r in prompts(fs[0], 'ab')]
             + [r for r in rows if r['prior'] != 50])
    for stage in ('c', 'explicit'):
        with pytest.raises(ValueError, match='presentation drift'):
            d.from_rows(mixed, fs, stage)
    with pytest.raises(ValueError):
        d.possible(np.zeros((3, 5)), np.nan)
