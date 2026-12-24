"""Retrospective source response analysis. Run from a clone containing CSA at REV."""
from pathlib import Path
import gzip
import hashlib
import itertools
import json
import subprocess

import numpy as np
from scipy.stats import t

REV = '88b24f6629da7cfc63c2bfac786b2a45601e7859'
HERE = Path(__file__).resolve().parent
BASE = 'notes/research/CSA/'
Z = 2*np.log(9.)
Q = (1, 5, 9)
ORDER = ('objective_first', 'notice_first', 'equal_orders')
K = list(itertools.product((0, 2), repeat=2))
SEED, REPS = 241224, 4000


def require(x, reason):
    if not x:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source(path, hashes, manifest=None):
    data = subprocess.check_output(['git', 'show', REV+':'+BASE+path])
    hashes[BASE+path] = sha(data)
    if manifest is not None:
        require(sha(data) == manifest[path.split('/', 1)[1]], path)
    return data


def read_manifest(path, hashes):
    lines = source(path+'/SHA256SUMS', hashes).decode().splitlines()
    return {name: digest for digest, name in (s.split() for s in lines)}


def load(model, published, hashes, manifest):
    def get(suffix):
        return source('scores/'+model+'/'+suffix, hashes, manifest)
    g = get('gates.json')
    gate = json.loads(g)
    done = json.loads(get('conf/DONE.json'))
    require(done['gates_sha256'] == sha(g) and done['model'] == gate['model'] == model and
            done['run_id'] == gate['run_id'], 'run identity')
    for key in ['readout_ok', 'GC']:
        require(gate[key] == published['gate'][key], 'gate')
    raw = gzip.decompress(get('conf/scores.jsonl.gz'))
    require(sha(raw) == done['files']['scores.jsonl'], 'raw digest')
    grid = {'GN': np.full((256, 2, 3, 3, 2, 2, 2), np.nan),
            'GNnl': np.full((32, 2, 3, 3, 2, 2, 1), np.nan),
            'R1': np.full((256, 2, 3, 2, 2), np.nan)}
    seen = set()
    for line in raw.splitlines():
        r = json.loads(line)
        require(r['model'] == model and r['partition'] == 'conf' and r['run_id'] == gate['run_id']
                and r['uid'] not in seen, 'source provenance or duplicate')
        seen.add(r['uid'])
        a = r['arm']
        if a not in grid:
            continue
        f = int(r['fid'][5:])
        require(0 <= f < grid[a].shape[0] and r['fid'] == f'conf-{f:03d}', 'family')
        ix = (f, r['order'], Q.index(r['q1']))
        if a != 'R1':
            ix += (Q.index(r['q2']), r['m1'], r['m2'], r['mapping'])
        else:
            require(r['q2'] == r['m2'] == 0, 'neutral')
            ix += (r['m1'], r['mapping'])
        v = r['lp_succ']-r['lp_fail']
        require(min(ix) >= 0 and np.isnan(grid[a][ix]) and abs(r['l']-v) < 1e-9, 'cell or score')
        grid[a][ix] = v
    require(len(seen) == done['n_records'] == 90368, 'record count')
    for a, arr in grid.items():
        require(np.isfinite(arr).all(), 'missing cells')
        grid[a] = arr.mean(axis=-1)
    # Verify all 72 continuation cell-order means and six pooled coded estimates.
    nl = grid['GNnl'].mean(0)
    checks = []
    for i, j, x, y, o in itertools.product(range(3), range(3), range(2), range(2), range(2)):
        ref = published['NL_cell_means']['GNnl'][f'GNnl|{Q[i]}{x}|{Q[j]}{y}']
        checks.append(abs(nl[o, i, j, x, y]-ref[f'mean_order{o}']))
    d = response(grid['GN'].mean((0, 1)))
    for s, label in enumerate(('g', 'n')):
        for i, q in enumerate(Q):
            checks.append(abs(d[s, i]-published['secondary'][f'c{label}{q}']['est']))
    require(max(checks) < 1e-9, 'published check')
    meta = dict(n_records=len(seen), checks=len(checks), max_abs_discrepancy=max(checks),
                gates={k: gate[k] for k in ('GT', 'G0', 'G1', 'G2', 'G3', 'GC', 'readout_ok')},
                status=published['status'])
    return {a: pairs(arr) for a, arr in grid.items()}, meta


def pairs(a):
    return (a[::2]+a[1::2])/2


def response(a):
    """Input ends in objective level, notice level, objective name, notice name."""
    g = (a[..., :, 1, 1, :]-a[..., :, 1, 0, :]).mean(-1)
    n = (a[..., 1, :, :, 1]-a[..., 1, :, :, 0]).mean(-1)
    return np.stack((g, n), axis=-2)


def conflict(a):
    return np.stack([a[..., i, j, 1, int(i != j)]-a[..., i, j, 0, int(i == j)]
                     for i, j in K], axis=-1)


def contrasts(a, r=None):
    d = response(a)
    result = {}
    for label, data in [('objective', d[..., 0, :]), ('notice', d[..., 1, :]),
                        ('gap', d[..., 0, :]-d[..., 1, :])]:
        low, mid, high = np.moveaxis(data, -1, 0)
        for name, x in dict(anti=low, random=mid, reliable=high, anti_minus_random=low-mid,
                            reliable_minus_random=high-mid, gain_negative=(mid-low)/Z,
                            gain_positive=(high-mid)/Z, secant=(high-low)/(2*Z),
                            midpoint_error=(low+high)/2-mid).items():
            result[label+'/'+name] = x
    if r is not None:
        for i, q in enumerate(Q):
            for x, name in enumerate(('other', 'target')):
                result[f'neutral/r{q}/{name}'] = (a[..., i, 1, x, :]-r[..., 1, :]).mean(-1)
        for i, j in K:
            y = int(i != j)
            pre = f'conflict_neutral/{Q[i]}{Q[j]}/'
            result[pre+'target'] = a[..., i, j, 1, y]-r[..., j, y]
            result[pre+'other'] = a[..., i, j, 0, 1-y]-r[..., j, 1-y]
            result[pre+'reference_difference'] = r[..., j, y]-r[..., j, 1-y]
    for c, (i, j) in enumerate(K):
        result[f'conflict/{Q[i]}{Q[j]}'] = conflict(a)[..., c]
    return result


def stats(x):
    m = x.mean()
    h = t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [m, m-h, m+h]


def paired(panel):
    out = {}
    for name, x in panel.items():
        for order, v in zip((*ORDER, 'first_minus_second'),
                            (x[:, 0], x[:, 1], x.mean(1), x[:, 0]-x[:, 1]), strict=True):
            out.setdefault(order, {})[name] = stats(v)
    return out


def anti_fit(d):
    """Only random and reliable contrasts, last axes role and level."""
    a, high = d[..., 0], d[..., 1]
    diff = high-a
    return dict(exact=np.full_like(a, -Z), naming=a, shared_linear=a-diff.mean(-1, keepdims=True),
                role_linear=a-diff)


def conflict_fit(a):
    """Only single-active cells and both-random cells enter these predictions."""
    d = response(a)
    mid = d[..., 1:2]
    half_span = (d[..., 2:3]-d[..., :1])/2
    line = np.arange(-1., 2.)
    curves = dict(naming=mid+line*0, shared_linear=mid+half_span.mean(-2, keepdims=True)*line,
                  role_linear=mid+half_span*line, shared_quadratic=mid+(d-mid).mean(-2, keepdims=True),
                  separate=d)
    pred = {label: np.stack([v[..., 0, i]+(1 if i != j else -1)*v[..., 1, j]
                             for i, j in K], axis=-1) for label, v in curves.items()}
    pred['exact'] = np.zeros_like(pred['naming'])
    additive = np.zeros_like(a)
    for i, j in K:
        additive[..., i, j, :, :] = a[..., i, 1, :, :]+a[..., 1, j, :, :]-a[..., 1, 1, :, :]
    pred['specific_names'] = conflict(additive)
    return pred


def boot_interval(v):
    return [v[0], *np.quantile(v[1:], [.025, .975])]


def evaluate(pred, observed, test_weights, names):
    out = {}
    truth = test_weights @ observed
    loss = {}
    for name, p in pred.items():
        loss[name] = np.einsum('bi,bij->bj', test_weights, abs(observed[None]-p[:, None, :]))
    for name, p in pred.items():
        def score(v, base):
            return dict(mae=boot_interval(v), mae_minus_role_linear=boot_interval(v-base))
        val, ref = loss[name], loss['role_linear']
        cells = {label: dict(predicted=p[0, j], observed=truth[0, j],
                             **score(val[:, j], ref[:, j])) for j, label in enumerate(names)}
        out[name] = dict(cells=cells, **score(val.mean(1), ref.mean(1)))
    return out


def gap_diagnostic(anti, obs, we):
    out = {}
    for name, pred in anti.items():
        signed = pred-we @ obs
        gap = pred[:, 0]-pred[:, 1]
        observed = obs[:, 0]-obs[:, 1]
        loss = np.sum(we*abs(gap[:, None]-observed), axis=1)
        out[name] = dict(predicted=gap[0], observed=observed.mean(), mae=boot_interval(loss),
                         signed_gap_error=boot_interval(signed[:, 0]-signed[:, 1]),
                         signed_objective_error=boot_interval(signed[:, 0]),
                         signed_notice_error=boot_interval(signed[:, 1]))
    return out


def forecasts(a):
    n = len(a)//2
    train, test = a[:n], a[n:]
    rng = np.random.default_rng(SEED)
    def weights():
        return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n)/n, REPS)])/n
    wt, we = weights(), weights()
    obs = response(test)[..., 0]
    tr = response(train)[..., 1:]
    anti = anti_fit((wt @ tr.reshape(n, -1)).reshape(-1, 2, 2))
    # Mask all two-active cells before fitting, including every conflict test condition.
    single = train.copy()
    for i, j in K:
        single[:, i, j] = np.nan
    pred = conflict_fit((wt @ single.reshape(n, -1)).reshape(-1, 3, 3, 2, 2))
    return dict(n_train=n, n_test=n, posthoc_gap=gap_diagnostic(anti, obs, we),
                anti=evaluate(anti, obs, we, ('objective', 'notice')),
                conflict=evaluate(pred, conflict(test), we, [f'{Q[i]}{Q[j]}' for i, j in K]))


def main():
    hashes = {}
    require(sha((HERE/'PROTOCOL.md').read_bytes()) ==
            (HERE/'PROTOCOL.sha256').read_text().split()[0], 'changed protocol')
    published = json.loads(source('analysis/metrics.json', hashes, read_manifest('analysis', hashes)))
    manifest = read_manifest('scores', hashes)
    results = dict(revision=REV, retrospective=True, response_intervals='pointwise 95% paired t',
                   forecast_intervals='pointwise 95% percentile bootstrap, resample both halves, refit on training only',
                   triple='estimate, lower, upper', bootstrap_seed=SEED, draws=REPS, models={})
    for model, pub in published['models'].items():
        grid, meta = load(model, pub, hashes, manifest)
        results['models'][model] = meta
        if not (meta['gates']['readout_ok'] and meta['gates']['GC']):
            continue
        panels = {}
        for label, a, r in [('codes', grid['GN'], grid['R1']),
                            ('codes_matched', grid['GN'][:16], grid['R1'][:16]),
                            ('continuations', grid['GNnl'], None)]:
            panel = contrasts(a, r)
            panels[label] = panel
            meta[label] = dict(pairs=len(a), estimates=paired(panel),
                               predictions={o: forecasts(v) for o, v in zip(
                                   ORDER, [a[:, 0], a[:, 1], a.mean(1)], strict=True)})
            if r is not None:
                for split, ix in [('training', slice(None, len(a)//2)),
                                  ('evaluation', slice(len(a)//2, None))]:
                    meta[label][split+'_neutral'] = paired({
                        k: v[ix] for k, v in panel.items() if 'neutral' in k})
        meta['continuations_minus_matched_codes'] = paired({
            k: v-panels['codes_matched'][k] for k, v in panels['continuations'].items()})
    (HERE/'metrics.json').write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False)+'\n')
    (HERE/'inputs.json').write_text(json.dumps(dict(revision=REV, sha256=hashes), indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
