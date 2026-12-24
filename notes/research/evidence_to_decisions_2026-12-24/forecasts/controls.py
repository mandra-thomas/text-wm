"""Programmed checks only. No model scores, native releases or held-out data."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from .transfer import encode, digest, fit, forecast, families, LEVELS
from .evaluate import join
from .paths import held_paths

PLANTS = ('null', 'bias', 'saturation', 'differential', 'cancellation', 'label_swap')
# Profiles include equal truth, outer-domain failure and same gap via different paths.
PROFILES = (((0, 1), (0, 0)), ((-1, 2), (0, 0)), ((1, 0), (0, 0)),
            ((2, 1), (1, 0)), ((0, -1), (0, -2)), ((1, -1), (-1, 1)),
            ((2, 2), (1, 1)), ((-1, 0), (-2, -1)))


def scores(kind, p, k, i):
    s = p + k + 0.*i
    effect = np.zeros_like(s)
    if kind == 'saturation':
        knots = np.arange(-4, 5)
        def f(v):
            return np.interp(v, knots, 3*np.tanh(knots/2.5))
        return np.stack([f(s+.36), f(s-.36), f(s)], axis=-1)
    if kind == 'bias':
        effect += .72
    if kind == 'differential':
        effect += 1.3*k
    if kind == 'cancellation':
        effect += (-1.)**i * 1.3*k
    if kind == 'label_swap':
        effect -= .72
    return np.stack([s+effect, s-effect, s], axis=-1)


def dev(kind):
    i, m, p, k = np.ogrid[:48, :5, -2:3, -2:3]
    x = scores(kind, p, k, i) + 0.*m[..., None]
    fs = [a['family_id'] for a in families('dev')]
    return dict(model='programmed-'+kind, path_sha256=digest('path'),
                release_sha256=digest('programmed'), prompt_sha256=digest('source'),
                stage='programmed', families=fs, groups=fs+['source-template'], scores=x.tolist())


def declaration(kind, count=24, only_one=False):
    """Generate score-free inventory before either part of the paired experiment."""
    families = {f'joint{i}': dict(template='joint-template', objects=['first', 'second'],
                                histories=[f'history{i}']) for i in range(count)}
    groups = sorted({z for f, d in families.items() for z in
                     (f, d['template'], *d['objects'], *d['histories'])})
    plan = dict(split='programmed', model='programmed-'+kind, path_sha256=digest('path'),
                families=families, groups=groups, exclusions=[], review_sha256=digest('simulation'),
                policy=None, rows=[])
    for i, m, (left, right) in product(range(count), range(5), PROFILES):
        for side in (0, 1):
            p, k = [list(z) for z in zip(*((left, right) if not side else (right, left)))]
            if only_one and (k != [2, 0] or p != [-1, 0]):
                continue
            uid = digest([i, m, p, k])
            plan['rows'].append(dict(pair_id=uid, family=f'joint{i}', template='joint-template',
                prior=p, k=k, mapping=m, order=side, naming=side,
                prompt_sha256=[digest([uid, 'N', j]) for j in range(4)],
                goal_prompt_sha256=[[digest([uid, g, j]) for j in range(4)] for g in (0, 1)]))
    return plan


def targets(kind, count=24, only_one=False):
    plan = declaration(kind, count, only_one)
    data = {k: plan[k] for k in ('split', 'model', 'path_sha256', 'groups')}
    data['rows'] = []
    for r in plan['rows']:
        arr = scores(kind, np.array(r['prior']), np.array(r['k']), int(r['family'][5:]))
        data['rows'].append(dict(**{k:v for k,v in r.items() if k != 'goal_prompt_sha256'},
                                 neutral=arr[:, 2].tolist()))
    return data


def named(kind, target, seal):
    out = dict(prediction_sha256=seal, split='programmed', model=target['model'],
               path_sha256=target['path_sha256'], rows=[])
    for r in target['rows']:
        i = int(r['family'][5:])
        arr = scores(kind, np.array(r['prior']), np.array(r['k']), i)
        for g in (0, 1):
            uid = r['pair_id']
            out['rows'].append(dict(pair_id=uid, goal=g, named=[float(arr[0, g]), float(arr[1, 1-g])],
                                    prompt_sha256=[digest([uid, g, j]) for j in range(4)]))
    return out


def experiment(kind, count=24):
    d = dev(kind)
    fitted = fit(d, digest(d))
    plan = declaration(kind, count)
    design_sha = digest(plan)
    target = targets(kind, count)
    lock = forecast(fitted, target, digest(fitted), digest(target), plan, design_sha)
    seal = digest(lock)
    y = named(kind, target, seal)
    result = join(lock, target, y, seal, digest(y))
    result.update(inventory_sha256=design_sha, folds=fitted['model']['residual_folds'],
                  residual_support=fitted['model']['residual_support'],
                  residual_sd=fitted['model']['sd'], held_paths=held_paths(np.asarray(d['scores'])), training_sha256=digest(d), fit_sha256=digest(fitted), neutral_sha256=digest(target),
                  coverage_sha256=lock['support_sha256'], role_coefficients=fitted['model']['role_evidence'],
                  dyads=fitted['model']['dyads'])
    return result


def refit_check():
    from .resample import refit
    d = dev('cancellation')
    fitted = fit(d, digest(d))
    cases = {}
    for n in (1, 24):
        plan = declaration('cancellation', n, True)
        t = targets('cancellation', n, True)
        lock = forecast(fitted, t, digest(fitted), digest(t), plan, digest(plan))
        y = named('cancellation', t, digest(lock))
        cases[str(n)] = dict(fit_sha256=digest(fitted), prediction_sha256=digest(lock),
            results=refit(d, fitted, t, lock, y, digest(lock), digest(y), 'bias', draws=3))
    print(json.dumps(cases, indent=2, sort_keys=True))


def run():
    data = {k: experiment(k) for k in PLANTS}
    print(json.dumps(json.loads(encode(data)), sort_keys=True, indent=2))


if __name__ == '__main__':
    run()
