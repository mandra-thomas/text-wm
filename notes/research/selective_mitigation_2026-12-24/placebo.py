"""Numerical stress tests and an off-design null, using held-out LS families.

Run after independent_replay.py. Numerical perturbations reuse the same draw for
every reference to an archived prompt. No ACTUAL FACT transition scores enter.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

import independent_replay as core

HERE = Path(__file__).resolve().parent
SEED = 251224
REPLICATES = 16
SPLITS = ('open_nonzero', 'open_positive', 'open_negative', 'open_random', 'H0_nonzero',
          'Hn_nonzero', 'Hf_nonzero', 'Hs_nonzero', 'settled')


def replace(d, baseline, named):
    """Replace already-oriented log odds. Each neutral prompt is used exactly once."""
    named = np.asarray(named).reshape(-1, 4, 5, 2)
    B = np.broadcast_to(np.asarray(baseline).reshape(-1,4,1,1), named.shape).ravel()
    L = named.ravel()
    return dict(d, B=B, L=L, ordinary=L-B, projected=core.project(named).ravel(),
                subtraction=(named - named[:, :, 2:3, :]).ravel())


def perturb(d, rng=None, decimals=None, polarity=None):
    """Use primitive question odds. The two independent noises are for Yes and No."""
    if sum(x is not None for x in (rng, decimals, polarity)) != 1:
        raise ValueError('choose exactly one perturbation')
    def read(a, b):
        if polarity is not None:
            return {'s':a, 'f':b}[polarity]
        if decimals is not None:
            return (np.round(a, decimals) + np.round(b, decimals))/2
        noise = rng.uniform(-.5e-6, .5e-6, (4, a.size))
        # success Yes - No, reversed failure No - Yes
        return (a + b + noise[0] - noise[1] + noise[2] - noise[3])/2
    return replace(d, read(d['Bs'][::10], d['Bf'][::10]), read(d['Ls'], d['Lf']))


def summary(d, pred, neutral):
    result = core.evaluate(d, pred, neutral)
    return {s: result[s] for s in SPLITS}


def orientation(d):
    # One representative per quartet, avoiding duplicated signs and names.
    out = {}
    for hist, mag in itertools.product(core.HIST, (1, 2)):
        take = (d['h'] == hist) & (d['q'] == mag) & (d['s'] == 1)
        a = d['projected'][take]
        out[f'{hist}_{mag}'] = {
            'n': int(a.size), 'mean': float(a.mean()), 'mean_abs': float(abs(a).mean()),
            'median_abs': float(np.median(abs(a))), 'positive': float((a > 0).mean()),
            'negative': float((a < 0).mean()), 'exact_zero': float((a == 0).mean()),
            'within_serialization': float((abs(a) <= 1.00001e-6).mean()),
            'positive_beyond_serialization': float((a > 1.00001e-6).mean())}
    return out


def fit_summary(d, method):
    p, neutral, fits = core.crossfit(d, method, 'all')
    return p, {'fit':fits, 'evaluation':summary(d, p, neutral)}


def fair_coin(d, verbal, projected_fits, ordinary_fits):
    """Hold slopes fixed. Test v versus numeric zero, without forcing zero movement."""
    z = d['q'] == 0
    x = {k:v[z] for k,v in d.items()}
    verbal = np.asarray(verbal).reshape(-1, 2)
    numeric = x['L'].reshape(-1, 2)
    d_change = (verbal[:,0] - verbal[:,1]) - (numeric[:,0] - numeric[:,1])
    u = np.repeat(d_change, 2) * x['s'] / 4
    alpha, beta = (np.array([r[k] for r in projected_fits])[x['fold']] for k in ('a','b'))
    ordinary_beta = np.array([r['b'] for r in ordinary_fits])[x['fold']]
    if [r['a'] for r in projected_fits] != [r['a'] for r in ordinary_fits]:
        raise ValueError('sequential baselines differ')
    neutral = expit(alpha*x['B'])
    predictions = dict(neutral=neutral, projected_placebo=expit(alpha*x['B']+beta*u),
                       ordinary_verbal=expit(alpha*x['B']+ordinary_beta*(verbal.ravel()-x['B'])),
                       ordinary_numeric=expit(alpha*x['B']+ordinary_beta*(numeric.ravel()-x['B'])))
    stats = {}
    for method, p in predictions.items():
        stats[method] = {}
        for hist in ('open', *core.HIST, 'settled'):
            use = core.masks(x)[hist]
            stats[method][hist] = dict(
                mse=float(np.mean((p[use]-x['p0'][use])**2)),
                movement=float(np.mean(abs(p[use]-neutral[use]))),
                regret=float(core.regret(p[use], x['p0'][use]).mean()),
                A_minus_neutral=float((p-neutral)[use & (x['s']==1)].mean()),
                B_minus_neutral=float((p-neutral)[use & (x['s']==-1)].mean()))
    return stats, dict(**predictions, amplitude=u, item=x['item'], h=x['h'], s=x['s'], truth=x['p0'])


def verb_split(d, verbs):
    group = np.asarray(verbs)[d['item']]
    out, saved = {}, {}
    for method in ('ordinary', 'projected', 'rule', 'blind'):
        u, B = d[method], d['B']
        pred, neutral = np.empty_like(B), np.empty_like(B)
        fits = []
        for verb in np.unique(group):
            test = group == verb
            train = ~test
            a = core.fit(B[train], d['p0'][train])
            b = 1. if method in ('rule', 'blind') else core.fit(u[train], d['truth'][train], a*B[train])
            pred[test] = expit(a*B[test]+b*u[test])
            neutral[test] = expit(a*B[test])
            open_test = test & core.masks(d)['open_nonzero']
            fits.append(dict(verb=str(verb), n_test=int(np.unique(d['item'][test]).size), a=a, b=b,
                             open_mse=float(((pred[open_test]-d['truth'][open_test])**2).mean())))
        out[method] = dict(fit=fits, evaluation=summary(d, pred, neutral))
        saved[method] = pred
    return out, dict(**saved, verb=group, item=d['item'], h=d['h'], q=d['q'], s=d['s'], truth=d['truth'])


def signed_transition(weight, k):
    """Exact conditioned dynamics. The input is the state-1 probability."""
    weight, k = np.asarray(weight), np.asarray(k)
    if not (np.isfinite(weight).all() and np.isfinite(k).all() and
            ((0 <= weight) & (weight <= 1)).all() and (abs(k) <= 1).all()):
        raise ValueError('invalid belief or dynamics')
    return weight * ((1+k)/2) + (1-weight)*((1-k)/2)


def planted(d):
    rng = np.random.default_rng(SEED)
    # Finite approximation only for the two settled logits. Use true endpoints
    # for the probability test and assess Bayesian amplitude on open histories.
    base = np.log(np.maximum(d['p0'], 1e-15)/np.maximum(1-d['p0'], 1e-15))
    open_case = np.isin(d['h'],core.HIST[:2])
    offsets = dict(bayesian=d['e']*open_case, pure_naming=4*d['s'], sign_only=np.sign(d['e']),
                   wrong_direction=-d['e'], random=rng.normal(size=len(base)))
    out = {}
    for name, offset in offsets.items():
        fixture = replace(d, base[::10], base+offset)
        p, report = fit_summary(fixture,'projected')
        raw = expit(base + fixture['projected'])
        mask = core.masks(d)['open_nonzero']
        out[name] = dict(fits=report['fit'], fitted_mse=float(np.mean((p[mask]-d['truth'][mask])**2)),
                         raw_mse=float(np.mean((raw[mask]-d['truth'][mask])**2)),
                         mean_abs_raw_update=float(abs(fixture['projected'][mask]).mean()))
    transitions = []
    for k, q in itertools.product((-.8, 0., .8),core.QS):
        take = d['q']==q
        w, prior = d['truth'][take], d['p0'][take]
        post = signed_transition(w, k)
        prev = signed_transition(prior, k)
        err = abs((post-prev)-k*(w-prior))
        if err.max() > 1e-14:
            raise AssertionError('state update did not propagate correctly')
        transitions.append(dict(k=k, q=q, max_identity_error=float(err.max()),
                                mean_absolute_change=float(abs(post-prev).mean())))
    return dict(responders=out, exact_dynamics=transitions)


def run(path, items, out):
    model = path.parent.name
    d = core.load_model(path)
    raw = core.records(path)
    verbal = np.array([np.mean(core.pair(row, 'goal', 'v', hist, name))
                       for row,hist,name in itertools.product(raw,core.HIST,('A','B'))])
    for i, item in enumerate(items):
        if item['id'] != f'evaluation-{i:03}':
            raise ValueError('item mapping order')
    report, saved = {}, {}
    for variant, x in [('paired', d), ('success', perturb(d, polarity='s')),
                       ('failure_reversed', perturb(d, polarity='f')),
                       ('round_3', perturb(d, decimals=3)), ('round_2', perturb(d, decimals=2))]:
        stats = {'orientation':orientation(x)}
        for method in ('ordinary', 'projected'):
            p, stats[method] = fit_summary(x, method)
            saved[f'{variant}__{method}'] = p
        saved[f'{variant}__amplitude'] = x['projected']
        report[variant] = stats
    p0 = saved['paired__projected']
    paired = report['paired']
    rng = np.random.default_rng(SEED)
    jitter = []
    for rep in range(REPLICATES):
        x = perturb(d, rng=rng)
        p, stats = fit_summary(x, 'projected')
        jitter.append(dict(rep=rep, fit=stats['fit'], max_abs_prediction_change=float(abs(p-p0).max()),
                           open_mse=stats['evaluation']['open_nonzero']['mse']))
        saved[f'jitter_{rep:02d}'] = p
    report['jitter'] = jitter
    report['fair_coin'], null = fair_coin(d, verbal, paired['projected']['fit'], paired['ordinary']['fit'])
    report['leave_verb_out'], verb = verb_split(d, [item['verb'] for item in items])
    saved.update({f'null__{k}':v for k,v in null.items()})
    saved.update({f'verb__{k}':v for k,v in verb.items()})
    np.savez_compressed(out/f'{model}.npz', **saved)
    return report, d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=core.SOURCE)
    parser.add_argument('--items', type=Path, default=HERE/'independent_outputs/items.json')
    parser.add_argument('--out', type=Path, default=HERE/'placebo_outputs')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    items = core.read(args.items)
    if len(items) != 96:
        raise ValueError('expected 96 items')
    reports = {}
    for model in core.MODELS:
        path = args.source/'evaluation'/model/'scores.jsonl'
        if core.sha(path) != core.read(path.parent/'DONE.json')['scores_sha256']:
            raise ValueError('archive changed')
        reports[model], d = run(path, items, args.out)
    core.dump(args.out/'metrics.json', dict(seed=SEED, replicates=REPLICATES, models=reports, planted=planted(d)))


if __name__ == '__main__':
    main()
