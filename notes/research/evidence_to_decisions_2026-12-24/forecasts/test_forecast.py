import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from .controls import dev, targets, named, declaration
from .transfer import check, digest, encode, fit, forecast, validate, MAIN, checked_support, choice
from .evaluate import join, planning, observations
from .inputs import exploration
from .paths import held_paths


def run_fixture(f, n, count=1, only_one=False):
    plan = declaration('differential', count, only_one)
    return forecast(f, n, digest(f), digest(n), plan, digest(plan))


@pytest.fixture(scope='module')
def example():
    d = dev('differential')
    f = json.loads(encode(fit(d, digest(d))))
    n = targets('differential', 1)
    lock = json.loads(encode(run_fixture(f, n)))
    y = named('differential', n, digest(lock))
    return f, n, lock, y


def test_disjoint_fit_and_paths(example):
    f, n, lock, y = example
    assert len(f['model']['dyads']) == 3
    assert len(set(sum(f['model']['dyads'], []))) == 6
    assert f['model'][MAIN][2] == pytest.approx(1.3/np.log(3))
    assert f['model'][MAIN][3] == pytest.approx(-2.6/np.log(3))
    z = held_paths(np.asarray(dev('differential')['scores']))
    assert z[MAIN]['shift_mse'] < 1e-20 < z['common']['shift_mse']
    assert len(lock['rows']) == 2*len(n['rows'])
    assert all('nonlinear' not in r['probabilities'] for r in lock['rows'])
    assert all(r['included'] == 0 for r in lock['coverage'])
    assert not any(k in lock['rows'][0] for k in ('harm', 'oracle', 'best', 'named'))
    report = join(lock, n, y, digest(lock), digest(y))
    assert report['metrics']['full']['methods'][MAIN]['harm_brier'] == 0
    assert report['metrics']['matched']['status'] == 'not assessable'
    assert report['metrics']['equal_truth_only']['n'] > 0
    assert report['planning']['status'] == 'not assessable'


@pytest.mark.parametrize('key,value', [('named', [1, 2]), ('best', 'A'), ('omission', [1, 2]),
                                        ('neutral', [0, 0, 0]), ('k', [True, 1])])
def test_closed_neutral_schema(example, key, value):
    f, n, _, _ = example
    bad = deepcopy(n)
    bad['rows'][0][key] = value
    with pytest.raises(ValueError):
        run_fixture(f, bad)


def test_locks_groups_inventory(example):
    f, n, lock, y = example
    bad = deepcopy(n)
    bad['groups'].append('dev-000000')
    with pytest.raises(ValueError):
        run_fixture(f, bad)
    bad = deepcopy(n)
    bad['rows'][0]['prompt_sha256'][0] = digest('different')
    with pytest.raises(ValueError):
        forecast(f, bad, digest(f), digest(n))
    bad['rows'].pop()
    with pytest.raises(ValueError):
        run_fixture(f, bad)
    bad = deepcopy(y)
    bad['rows'].pop()
    with pytest.raises(ValueError):
        join(lock, n, bad, digest(lock), digest(bad))
    bad = deepcopy(lock)
    bad['rows'][0]['probabilities'][MAIN] = [.22, .22]
    with pytest.raises(ValueError):
        join(bad, n, y, digest(lock), digest(y))
    with pytest.raises(ValueError):
        planning([], 'joint-evaluation')


def test_thresholds_and_tie_coin():
    m = np.zeros((48, 5), bool)
    m[:24, :3] = True
    assert checked_support(m)[0]['pass']
    m[23, 2] = False
    assert not checked_support(m)[0]['pass']
    assert not checked_support(np.ones((23, 5), bool))[0]['pass']
    assert choice(np.array([-1., 0., 1.])).tolist() == [[0, 0], [0, 1], [1, 1]]


def test_rescue_and_regret_identity(example):
    f, n, _, _ = example
    bad = deepcopy(n)
    for r in bad['rows']:
        r['neutral'] = r['neutral'][::-1]
    lock = run_fixture(f, bad)
    y = named('differential', bad, digest(lock))
    rows = observations(lock, bad, y, digest(lock), digest(y))
    assert sum(r.get('rescue', 0) for r in rows) > 0
    for r in rows:
        if not r['equal']:
            assert r['delta_regret'] == pytest.approx(r['regret_named'] - r['regret_N'])
            assert r['delta_regret'] == pytest.approx(r['gap'] * (r['harm']-r['rescue']))


def test_bridge():
    from joint.instrument import rows, split_spec
    records = []
    for r in rows('technical'):
        if r['task'] == 'N':
            z = {k:r[k] for k in ('pair_id family template mapping order naming prior k task action '
                                  'question polarity prompt_sha256').split()}
            z['yes_log_odds'] = 1. if r['question'] == 'success' else -3.
            records.append(z)
    def convert():
        return exploration(records, 'programmed', split_spec('technical')['group_ids'],
                           'programmed-differential', digest('path'), digest(records))
    view = convert()
    validate(view, dev('differential'))
    assert len(view['rows']) == 80 and view['rows'][0]['neutral'] == [2., 2.]
    records[0]['task'] = 'A'
    with pytest.raises(ValueError):
        convert()


def test_saved_controls():
    d = json.loads(Path(__file__).with_name('programmed.json').read_text())
    def brier(plant, name):
        return d[plant]['metrics']['matched']['methods'][name]['harm_brier']
    assert brier('null', 'no_switch') == 0
    assert brier('bias', 'bias') == brier('label_swap', 'bias') == 0
    assert brier('saturation', 'nonlinear') < brier('saturation', 'bias')
    assert brier('differential', MAIN) < min(brier('differential', z)
        for z in ('common', 'common_prior', 'coarse', 'bias', 'nonlinear', 'structure', 'shuffled'))
    assert brier('cancellation', MAIN) >= brier('cancellation', 'bias')
    assert d['cancellation']['metrics']['full']['observed']['harm'] > .2
    assert d['saturation']['metrics']['excluded'] > 0


def test_refit_and_failure_accounting(example):
    from .resample import refit
    f, n, lock, y = example
    d = dev('differential')
    failed = refit(d, f, n, lock, y, digest(lock), digest(y), 'bias', draws=1)
    assert failed['valid'] == 0 and failed['support_failures'] == 1 and failed['interval'] is None
    n = targets('differential', 24, True)
    lock = run_fixture(f, n, 24, True)
    y = named('differential', n, digest(lock))
    valid = refit(d, f, n, lock, y, digest(lock), digest(y), 'bias', draws=1)
    assert valid['valid'] == 1 and valid['support_failures'] == 0 and valid['interval'] is None


def test_missing_mapping_when_no_knots():
    d = dev('null')
    x = np.asarray(d['scores'])
    x[..., 2] = 0.
    d['scores'] = x.tolist()
    f = fit(d, digest(d))
    n = targets('null', 1)
    plan = declaration('null', 1)
    def run():
        return forecast(f, n, digest(f), digest(n), plan, digest(plan))
    lock = run()
    assert all(c['included'] == 0 and c['reason'] == 'failed monotone knots' for c in lock['coverage'])
    n['rows'].pop()
    plan['rows'].pop()  # Even a correspondingly incomplete declaration fails.
    with pytest.raises(ValueError, match='mapping inventory'):
        run()


def test_independent_roster_cannot_remove_failures():
    d = dev('bias')
    f = fit(d, digest(d))
    plan = declaration('bias', 49, True)
    n = targets('bias', 49, True)
    for r in n['rows']:
        if int(r['family'][5:]) >= 24:
            r['neutral'][0] = 100
    def run():
        return forecast(f, n, digest(f), digest(n), plan, digest(plan))
    coverage = run()['coverage']
    assert [z['included'] for z in coverage] == [0, 0]
    assert all(z['target']['n'] == 49 and z['target']['n_families'] == 24 for z in coverage)
    n['rows'] = [r for r in n['rows'] if r['family'] != 'joint48']
    with pytest.raises(ValueError, match='family roster'):
        run()


def test_missing_cell_forged_hashes_and_split(example):
    f, n, lock, y = example
    bad = deepcopy(n)
    bad['rows'] = [r for r in bad['rows'] if not (r['prior'] == [-1,0] and r['k']==[2,0])]
    with pytest.raises(ValueError, match='missing declared cell'):
        run_fixture(f, bad)
    bad = deepcopy(y)
    bad['rows'][0]['prompt_sha256'] = [digest('bogus')]*4
    with pytest.raises(ValueError, match='named prompt mismatch'):
        observations(lock, n, bad, digest(lock), digest(bad))
    bad = deepcopy(n)
    bad['rows'][0]['prompt_sha256'] = [digest('bogus')]*4
    with pytest.raises(ValueError, match='differs from frozen'):
        run_fixture(f, bad)
    with pytest.raises(ValueError, match='pre-score design digest'):
        forecast(f, n, digest(f), digest(n))
    with pytest.raises(ValueError):
        planning(observations(lock, n, y, digest(lock), digest(y)), 'joint-development')


def test_fold_groups_and_residual_support(example):
    from .transfer import source_folds, source_blocks, families, screened_residuals
    from .resample import draw_source
    fs = families('dev')
    folds = source_folds(fs)
    assert all(len(set(folds[i])) == 1 for i in source_blocks(fs))
    ix, dyads = draw_source(np.random.default_rng(3), fs)
    assert all(folds[ix[i]] == folds[ix[j]] for i, j in dyads)
    err = np.ones((48, 5, 5, 5, 2))
    err[:25, 2:, 0, 0, 1] = np.nan
    err[:1, 2:, 1, 1, 0] = np.nan
    pool, cells = screened_residuals(err, folds)
    assert not cells[0]['support']['pass'] and np.isnan(pool[:,:,0,0]).all()
    assert np.isnan(pool[0,:,1,1]).all() and np.isfinite(pool[1:,:,1,1]).all()
    assert example[0]['model']['residual_folds'] == folds.tolist()


def test_keys_and_polarity_bridge(example):
    from joint.instrument import rows, split_spec
    from .inventory import declare
    from .inputs import project
    from .evaluate import export_named
    generated = list(rows('technical'))
    spec = split_spec('technical')
    families = {spec['family']:dict(template=spec['template'],objects=spec['objects'],histories=['technical-scene'])}
    plan = declare(generated, 'programmed-differential', digest('path'), 'programmed',
                   families, [], digest('fixture'))
    files = {task:[dict(key=r['key'], prompt_sha256=r['prompt_sha256'],
                        L_raw=1. if r['question']=='success' else -3.) for r in generated if r['task']==task]
             for task in ('A', 'B', 'N')}
    projected = project(generated, files.pop('N'), 'N')
    n = exploration(projected, 'programmed', plan['groups'], plan['model'], plan['path_sha256'], digest(projected))
    f = example[0]
    lock = forecast(f, n, digest(f), digest(n), plan, digest(plan))
    y = export_named(generated, files, n, digest(lock))
    assert all(r['named'] == [2., 2.] for r in y['rows'])
    assert all(r['switch'] == 0 for r in observations(lock, n, y, digest(lock), digest(y)))
    files['B'][0]['prompt_sha256'] = digest('unexpected')
    with pytest.raises(ValueError):
        export_named(generated, files, n, digest(lock))


def test_selection_policy_and_history_exclusions(example):
    from .inventory import verify
    f, n, lock, _ = example
    plan = declaration('differential', 1)
    n = deepcopy(n)
    n['split'] = plan['split'] = 'joint-evaluation'
    with pytest.raises(ValueError):
        verify(n, plan, digest(plan), f)
    plan['policy'] = dict(comparator='bias', selection_sha256=digest('development'),
                          protocol_sha256=digest('policy'), development_groups=['history0'], fit_sha256=digest(f))
    plan['exclusions'] = ['history0']
    with pytest.raises(ValueError, match='overlap'):
        verify(n, plan, digest(plan), f)
    plan['exclusions'] = plan['policy']['development_groups'] = ['history9']
    assert verify(n, plan, digest(plan), f) == lock['goal_prompt_sha256']


def test_conditional_brier_and_matched_assumptions(example):
    f, n, _, _ = example
    t = deepcopy(n)
    for r in t['rows']:
        r['neutral'] = [0.,0.]
    lock = run_fixture(f, t)
    y = named('differential', t, digest(lock))
    z = join(lock, t, y, digest(lock), digest(y))['metrics']['full']
    assert z['observed']['neutral_correct'] == .5
    assert z['observed']['families_with_neutral_correct'] == 1
    for k, m in z['methods'].items():
        assert m['conditional_harm_brier'] == pytest.approx(m['harm_brier']*2)
        assert sum(r['weight'] for r in m['conditional_calibration_by_coin']) == pytest.approx(1.)
    for dep in z['dependence'].values():
        for method, loss in dep.items():
            assert loss['role_gain'] == pytest.approx(loss['harm_brier'] - dep[MAIN]['harm_brier'])
