"""Strict transfer. No named target reader, oracle computation or paired-world fitting."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
import numpy as np
from scipy.special import ndtr, expit
from scipy.optimize import minimize
from wf.evidence_processing.stimuli import PRIORS, LEVELS, families
from wf.evidence_processing.extensions import fit_mapping, support

from .inventory import software, verify
RHOS = (0., -1., -.5, .5, 1.)
L = np.log(3.)
GRID = tuple(product(LEVELS, repeat=2))
MAIN = 'role_evidence'
METHODS = ('bias', 'common', 'common_prior', MAIN, 'shuffled', 'coarse', 'nonlinear')
BASES = ('no_switch', 'frequency', 'structure', 'bias', 'common', 'common_prior', 'coarse', 'nonlinear')
SEED = 24122026


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'),
                      default=lambda v: v.tolist()).encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def schema(obj, fields):
    check(type(obj) is dict and set(obj) == set(fields.split()), 'unexpected or absent fields')


def sha(x):
    return isinstance(x, str) and len(x) == 64 and set(x) <= set('0123456789abcdef')


def number(x):
    return type(x) in (float, int) and np.isfinite(x)


def choice(margin):
    """Conditional probability of choosing A given each of the two shared tie coins."""
    return np.column_stack([margin > 0, margin >= 0]).astype(float)


def linear(g, p, k, kind):
    cols = [np.ones_like(k), g, k * L]
    if kind in (MAIN, 'shuffled'):
        cols.append(g * k * L)
    if kind == 'common_prior':
        cols.append(p * L)
    return np.stack(cols, axis=-1)


def shift(model, g, p, k, neutral, kind):
    if kind == 'bias':
        return np.asarray(model[kind])[g]
    if kind == 'coarse':
        return np.asarray(model[kind])[g, np.sign(k) + 1]
    if kind == 'nonlinear':
        f = model[kind]
        if f is None:
            return np.full(np.broadcast_shapes(np.shape(neutral), np.shape(g)), np.nan)
        z = np.interp(neutral, f['y'], f['x'], left=np.nan, right=np.nan)
        return np.interp(z + np.asarray(f['offset'])[g], f['x'], f['y'],
                         left=np.nan, right=np.nan) - neutral
    return linear(g, p, k, kind) @ np.asarray(model[kind])


def checked_support(mask):
    info = support(mask)
    return info, mask & (mask.sum(1) >= 3)[:, None]


def meanfit(x):
    # x axes: development family, mapping, prior index, report index, matching/other/N.
    n = len(x)
    panel = {}
    for pi, prior in enumerate(PRIORS):
        # The original fit_mapping reads only the reported neutral combined scores.
        a = np.zeros((n, 5, 3, 6, 3))
        a[:, :, 2, 1:, 2] = x[:, :, pi, :, 2]
        panel[prior] = a
    mapping = fit_mapping(panel)
    d = x[..., :2] - x[..., 2:]
    m = dict(mapping=mapping, bias=d[:, :, 2, 2].mean((0, 1)),
             coarse=np.stack([d[..., j, :].reshape(-1, 2).mean(0)
                              for j in (slice(2), slice(2, 3), slice(3, 5))], 1),
             nonlinear=None, offset_support=[])
    if mapping['pass']:
        lo, hi = mapping['supported_indices']
        xx = np.arange(lo, hi + 1) - 4
        yy = np.array(mapping['ordinates'][lo:hi + 1])
        z = np.interp(x[:, :, 2, 2], yy, xx, left=np.nan, right=np.nan)
        offsets = []
        for g in range(2):
            v = z[..., g] - z[..., 2]
            info, mask = checked_support(np.isfinite(v))
            m['offset_support'].append(info)
            if info['pass']:
                offsets.append(np.mean([a[b].mean() for a, b in zip(v, mask) if b.any()]))
        if len(offsets) == 2:
            m['nonlinear'] = dict(x=xx, y=yy, offset=offsets)
    p, k, g = np.broadcast_arrays(np.arange(-2, 3)[None, None, :, None, None],
                                  np.arange(-2, 3)[None, None, None, :, None],
                                  np.arange(2)[None, None, None, None, :], subok=False)
    p, k, g = (np.broadcast_to(a, d.shape) for a in (p, k, g))
    # The same permutation for both tasks within each family, mapping and prior.
    ks = np.random.default_rng(SEED).permuted(k[..., 0], axis=-1)
    for kind in ('common', 'common_prior', MAIN, 'shuffled'):
        kval = np.broadcast_to(ks[..., None], k.shape) if kind == 'shuffled' else k
        design = linear(g, p, kval, kind)
        m[kind] = np.linalg.lstsq(design.reshape(d.size, -1), d.ravel(), rcond=None)[0]
    return m


def pairs(fs):
    # Same maximum reciprocal matching as the earlier EPROC supplementary protocol.
    used = set()
    for i, j in combinations(range(len(fs)), 2):
        a, b = fs[i], fs[j]
        if (i not in used and j not in used and a['target'] == b['other']
                and b['target'] == a['other'] and a['wording'] == b['wording']):
            used.update((i, j))
            yield i, j


def structure(n, p, k, goal, order, naming):
    """Role-aligned decision boundary. Side descriptors are crossed in pseudo-pairs."""
    sign = 1 - 2 * goal
    gap = n[:, 0] - n[:, 1]
    return np.column_stack([np.ones(len(gap)), sign * gap, abs(gap), sign, sign * (1 - 2 * order),
                            sign * (1 - 2 * naming), n.mean(1), abs(n).mean(1),
                            sign * (p[:, 0] - p[:, 1]), sign * (k[:, 0] - k[:, 1]),
                            p.mean(1), k.mean(1), abs(k[:, 0] - k[:, 1]),
                            abs(p[:, 0] - p[:, 1]), sign * gap * abs(gap)])


def pseudo(x, fs, dyads=None):
    """Frequency and ridge logistic comparison using only reciprocal dev pseudo-pairs."""
    dyads = list(pairs(fs)) if dyads is None else dyads
    if not dyads:
        return dict(dyads=[], frequency=None, structure=None)
    ij = np.array(list(product(dyads, range(5), GRID, GRID, range(2))), dtype=object)
    i, j = np.array(ij[:, 0].tolist()).T
    a, b = np.array(ij[:, 2].tolist()), np.array(ij[:, 3].tolist())
    m, g = ij[:, 1].astype(int), ij[:, 4].astype(int)
    left, right = x[i, m, a[:, 0]+2, a[:, 1]+2], x[j, m, b[:, 0]+2, b[:, 1]+2]
    n = np.column_stack([left[:, 2], right[:, 2]])
    z = left[np.arange(len(i)), g] - right[np.arange(len(i)), 1 - g]
    freq = abs(choice(n[:, 0]-n[:, 1]) - choice(z)).mean()
    p, k = (np.column_stack([a[:, t], b[:, t]]) for t in (0, 1))
    # In the single-action source, physical side and order don't exist. Balance their
    # counterfactual copies exactly. Their coefficients are fixed at zero by symmetry.
    X = structure(n, p, k, g, np.full(len(i), .5), np.full(len(i), .5))
    y = choice(z * (1 - 2*g)).mean(1)
    def loss(w):
        u = X @ w
        return (np.logaddexp(0., u).mean() - y @ u / len(y) + .0005 * (w @ w),
                X.T @ (expit(u) - y) / len(y) + .001 * w)
    opt = minimize(loss, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    check(opt.success, 'structure fit failed')
    return dict(dyads=dyads, frequency=freq, structure=opt.x)


def source_blocks(fs):
    blocks = defaultdict(list)
    for i, r in enumerate(fs):
        blocks[tuple(sorted((r['target'], r['other'])))].append(i)
    return sorted(blocks.values(), key=lambda z: (-len(z), z[0]))


def source_folds(fs):
    # Every unordered object pair stays together even under different wording.
    folds = np.zeros(len(fs), int)
    loads = np.zeros(4, int)
    for block in source_blocks(fs):
        fold = loads.argmin()
        folds[block] = fold
        loads[fold] += len(block)
    return folds


def screened_residuals(error, folds):
    """Pool out-of-fold residuals only on jointly supported family-mappings."""
    out = np.full_like(error, np.nan)
    cells = []
    for p, k in GRID:
        vals = error[:, :, p+2, k+2]
        ok = np.isfinite(vals).all(-1)
        info, mask = checked_support(ok)
        if info['pass']:
            out[:, :, p+2, k+2][mask] = vals[mask]
        cells.append(dict(prior=p, report=k, counts=ok.sum(1), support=info,
                          families_by_fold=[int(((folds == j) & (ok.sum(1) >= 3)).sum())
                                            for j in range(4)]))
    return out, cells


def fit_array(x, fs, folds=None, dyads=None):
    model = meanfit(x)
    model.update(pseudo(x, fs, dyads))
    residual = {k: np.full(x.shape[:-1]+(2,), np.nan) for k in METHODS}
    p, k, g = np.meshgrid(LEVELS, LEVELS, [0, 1], indexing='ij')
    # Held family residuals, separate from final fit. Unidentified cross-action
    # correlation is handled by the sensitivity forecasts in predict().
    if folds is None:
        folds = source_folds(fs)
    model['residual_folds'] = folds
    for fold in range(4):
        test = folds == fold
        if not test.any():
            continue
        check((~test).sum() >= 2, 'empty training complement')
        sub = meanfit(x[~test])
        neutral = x[test, ..., 2:]
        for name in METHODS:
            error = x[test, ..., :2] - neutral - shift(sub, g, p, k, neutral, name)
            residual[name][test] = error
    residual['nonlinear'], model['residual_support'] = screened_residuals(residual['nonlinear'], folds)
    model['sd'] = {}
    model['residual_n'] = {}
    for name, chunks in residual.items():
        err = chunks.reshape(-1, 2)
        ok = np.isfinite(err)
        model['residual_n'][name] = ok.sum(0)
        model['sd'][name] = ([float(np.std(v[np.isfinite(v)], ddof=1)) for v in err.T]
                             if ok.sum(0).min() > 1 else None)
    reason = None
    if not model['mapping']['pass']:
        reason = 'failed monotone knots'
    elif model['nonlinear'] is None:
        reason = 'failed zero-report offset support'
    elif model['sd']['nonlinear'] is None:
        reason = 'failed held-family residual support'
    if reason:
        model['nonlinear'] = None
        model['sd']['nonlinear'] = None
    model['nonlinear_failure'] = reason
    # Retain only support bits for training families, never their objective labels.
    model['support'] = np.isfinite(shift(model, g, p, k, x[..., 2:], 'nonlinear')).astype(int)
    return model


def fit(data, expected):
    """Require an externally pinned, admitted development panel. See README.md."""
    check(digest(data) == expected, 'development release mismatch')
    schema(data, 'model path_sha256 release_sha256 prompt_sha256 stage families groups scores')
    check(data['stage'] in ('frequency-prior-development', 'programmed') and
          all(sha(data[j]) for j in ('path_sha256', 'release_sha256', 'prompt_sha256')) and
          type(data['model']) is str and data['model'], 'identity')
    fs = families('dev')
    check(data['families'] == [a['family_id'] for a in fs], 'single-action development only')
    groups = data['groups']
    check(type(groups) is list and all(type(j) is str and j for j in groups) and
          set(data['families']) <= set(groups), 'missing exclusion groups')
    if data['stage'] != 'programmed':
        require = {r[j] for r in fs for j in ('box', 'target', 'other')} | {'EPROC-frequency-v1'}
        check(require <= set(groups), 'incomplete source group registry')
    x = np.asarray(data['scores'])
    check(x.shape == (48, 5, 5, 5, 3) and x.dtype.kind in 'fi' and np.isfinite(x).all(),
          'expected complete finite combined logits')
    return dict(identity={k: v for k, v in data.items() if k != 'scores'},
                training_sha256=expected, code_sha256=digest(software()), software=software(),
                model=fit_array(x.astype(float), fs))


def validate(target, ident):
    schema(target, 'split model path_sha256 groups rows')
    check(target['model'] == ident['model'] and target['path_sha256'] == ident['path_sha256'],
          'model or numerical path mismatch')
    check(target['split'] in (('programmed',) if ident['stage'] == 'programmed' else
                              ('joint-development', 'joint-evaluation')), 'target split mismatch')
    groups = target['groups']
    check(type(groups) is list and all(type(a) is str and a for a in groups)
          and not set(groups).intersection(ident['groups']), 'shared split group')
    seen = set()
    variants = set()
    coverage = defaultdict(set)
    check(type(target['rows']) is list and target['rows'], 'empty target')
    for row in target['rows']:
        schema(row, 'pair_id family template mapping order naming prior k neutral prompt_sha256')
        check(sha(row['pair_id']) and row['pair_id'] not in seen, 'duplicate or invalid pair')
        seen.add(row['pair_id'])
        check(all(type(row[j]) is str and row[j] and row[j] in groups for j in ('family', 'template')),
              'split binding')
        check(all(type(row[j]) is int and row[j] in range(5 if j == 'mapping' else 2)
                  for j in ('mapping', 'order', 'naming')), 'variant')
        for j in ('prior', 'k', 'neutral', 'prompt_sha256'):
            seq = row[j]
            check(type(seq) is list and len(seq) == (4 if j == 'prompt_sha256' else 2),
                  'expected A and B under exploration')
            check(all(sha(v) if j == 'prompt_sha256' else number(v) if j == 'neutral'
                      else type(v) is int and v in LEVELS for v in seq), 'bad input value')
        var = tuple(row[j] for j in ('family', 'template', 'mapping', 'order', 'naming')) + tuple(row['prior'] + row['k'])
        check(var not in variants, 'duplicate variant')
        variants.add(var)
        coverage[var[:2]+var[3:]].add(row['mapping'])
    check(all(m == set(range(5)) for m in coverage.values()), 'incomplete mapping inventory')


def rows_to_arrays(rows):
    return [np.asarray([r[key] for r in rows]) for key in ('neutral', 'prior', 'k', 'order', 'naming')]


def support_masks(rows, ok, bits, goal):
    grouped = defaultdict(dict)
    for j, r in enumerate(rows):
        key = (r['template'], r['order'], r['naming'], *r['prior'], *r['k'])
        grouped[key].setdefault(r['family'], {})[r['mapping']] = j
    mask = np.zeros(len(rows), bool)
    details = []
    for key, group in sorted(grouped.items()):
        check(all(set(z) == set(range(5)) for z in group.values()), 'incomplete mapping inventory')
        ix = np.array([[v[j] for j in range(5)] for v in group.values()])
        _, _, _, a, b, c, d = key
        dev = bits[:, :, a+2, c+2, goal] & bits[:, :, b+2, d+2, 1-goal]
        train = support(dev)
        test, keep = checked_support(ok[ix])
        if train['pass'] and test['pass']:
            mask[ix] = keep
        excluded = [rows[int(j)]['neutral'] for j in ix.ravel() if not mask[j]]
        limits = [[min(z), max(z)] for z in zip(*excluded)] if excluded else None
        details.append(dict(cell=list(key), goal=goal, training=train, target=test,
                            excluded_neutral_ranges=limits,
                            included=int(mask[ix].sum())))
    return mask, details


def predict(model, rows):
    n, p, k, order, naming = rows_to_arrays(rows)
    out = []
    details = []
    for goal in (0, 1):
        g = np.broadcast_to([goal, 1-goal], n.shape)
        neutral = choice(n[:, 0]-n[:, 1])
        prob = {'no_switch': neutral}
        if model['frequency'] is not None:
            f = model['frequency']
            prob['frequency'] = neutral * (1-f) + (1-neutral) * f
            X = structure(n, p, k, np.full(len(rows), goal), order, naming)
            prob['structure'] = np.repeat(expit((1 - 2*goal) * (X @ model['structure']))[:, None], 2, 1)
        margins = {}
        for name in METHODS:
            if model['sd'][name] is None:
                if name == 'nonlinear':
                    _, log = support_masks(rows, np.zeros(len(rows), bool), np.asarray(model['support'], bool), goal)
                    details.extend(dict(r, reason=model['nonlinear_failure']) for r in log)
                continue
            y = n + shift(model, g, p, k, n, name)
            gap = y[:, 0] - y[:, 1]
            margins[name] = gap
            a, b = model['sd'][name]
            if name == 'nonlinear':
                valid, log = support_masks(rows, np.isfinite(gap), np.asarray(model['support'], bool), goal)
                details.extend(log)
            for rho in RHOS:
                sd = np.sqrt((a-b)**2 + 2*(1-rho)*a*b)
                # Float roundoff from least-squares solutions is not residual variation.
                q = (np.repeat(ndtr(gap / sd)[:, None], 2, 1) if sd > 1e-12 else
                     choice(np.where(abs(gap) < 1e-12, 0., gap)))
                if name == 'nonlinear':
                    q[~valid] = np.nan
                prob[name if rho == 0 else f'{name}_rho{rho:+}'] = q
        for j, row in enumerate(rows):
            out.append(dict(pair_id=row['pair_id'], goal=goal, neutral=neutral[j],
                            probabilities={name: q[j] for name, q in prob.items()
                                           if np.isfinite(q[j]).all()},
                            margins={name: v[j] for name, v in margins.items()
                                     if name in prob and np.isfinite(prob[name][j]).all()}))
    return out, details


def forecast(fitted, target, fit_sha, neutral_sha, inventory=None, inventory_sha=None):
    check(sha(fit_sha) and sha(neutral_sha) and digest(fitted) == fit_sha and
          digest(target) == neutral_sha, 'unsealed input')
    check(fitted['code_sha256'] == digest(software()), 'changed code or runtime')
    validate(target, fitted['identity'])
    prompts = verify(target, inventory, inventory_sha, fitted)
    rows, coverage = predict(fitted['model'], target['rows'])
    return dict(fit_sha256=fit_sha, neutral_sha256=neutral_sha, code_sha256=fitted['code_sha256'],
                inventory_sha256=inventory_sha, policy=inventory['policy'], goal_prompt_sha256=prompts,
                split=target['split'], model=target['model'], groups=target['groups'],
                support_sha256=digest(coverage), coverage=coverage, rows=rows)
