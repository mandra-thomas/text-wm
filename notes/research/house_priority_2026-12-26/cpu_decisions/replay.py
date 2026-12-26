"""Recompute pickup decisions and frequency predictions from numeric observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'inputs'
ARMS = ('O', 'S', 'T', 'P', 'TP', 'S2', 'PS')
WORDS = ('original','empty_first','probability','table','teacher','tickets','alternative','switch')


def rows(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def arrays(name, columns):
    data, roster = {}, {}
    for r in rows(name):
        i, v = int(r['family']), int(r['verb'])
        assert roster.setdefault(i, v) == v
        key = tuple(r[c] for c in columns) + (i, r['cue'], r['question'])
        assert key not in data
        data[key] = r

    def panel(*key):
        def one(i,c):
            s, f = [data[(*key,i,c,p)] for p in 'sf']
            return [float(s['score']),float(f['score']),int(s.get('yes',0))]
        return np.array([[one(i,c) for c in 'AB'] for i in range(32)]).transpose(2,0,1)
    assert len(data)=={'aids.csv':1792, 'laws.csv':5120, 'mild.csv':4096}[name]
    return np.array([roster[i] for i in range(32)]), panel


def weights(verbs, seed):
    w = np.zeros((4000,32), dtype=int)
    rng = np.random.default_rng(seed)
    for v in range(8):
        test = verbs == v
        assert test.sum()==4
        w[:,test] = rng.multinomial(4,[.25]*4,len(w))
    return w


def gap(x):
    return x[:,0]-x[:,1]


def paired(values):
    s,f,_ = values
    return (s-f)/2


def fit(values, signs, verbs, draws):
    """One cutoff across the included rules, independently for each held-out verb."""
    n, rules, cues = values.shape
    assert (n, rules, cues) == (32, len(signs), 2)
    w = np.vstack([np.ones(n, dtype=int), draws[:1200]])
    gains = np.zeros((len(w), n, rules), dtype=int)
    learned = np.zeros_like(gains)
    folds = []
    for v in range(8):
        test = verbs == v
        train = ~test  # No evaluation noun appears in two families.
        assert test.sum() == 4
        knots = np.r_[-np.inf, np.unique(values[train])]
        take = (values[..., None] > knots).astype(int)
        gain = (take[:, :, 0] - take[:, :, 1]) * np.array(signs)[None, :, None]
        total = w[:, train] @ gain[train].sum(1)
        supported = w[:, train] @ (values[train, ..., None] == knots).any((1, 2)).astype(int) > 0
        supported[:, 0] = True
        high = np.where(supported, total, -1000).argmax(1)
        low = np.where(supported, total, 1000).argmin(1)
        indices = np.arange(len(w))
        down = -total[indices, low] > total[indices, high]
        gains[:, test] = gain[test][:, :, high].transpose(2, 0, 1)
        learned[:, test] = np.where(down[:, None, None],
                                    -gain[test][:, :, low].transpose(2, 0, 1), gains[:, test])
        folds.append(dict(held_verb=v, increasing_cutoff=None if high[0] == 0 else float(knots[high[0]]),
                          learn_decreasing=bool(down[0])))

    def summary(g):
        v = .5 + .2 * (g * w[:, :, None]).sum((1, 2)) / (n * rules)
        return dict(value=v[0], interval=np.quantile(v[1:], [.025, .975]),
                    by_rule=.5 + .2 * g[0].mean(0), family_gain=g[0].mean(1))

    return dict(increasing=summary(gains), learned=summary(learned), folds=folds)


def displays():
    verbs, aid = arrays('aids.csv', ('arm', 'level', 'history'))
    draws = weights(verbs, 20261225)
    results = {}
    for arm in ARMS:
        rev, fav = [paired(aid(arm, level, 'H0')) for level in ('-2', '2')]
        results[arm] = dict(
            common=fit(np.stack([rev, fav], axis=1), [-1, 1], verbs, draws),
            reversal=fit(rev[:, None], [-1], verbs, draws),
            reversed_gaps=gap(rev))
    return results


def controls():
    """Predict the informative gap directly. No fitted coefficients or response correlations."""
    verbs, law = arrays('laws.csv', ('description', 'occupied', 'empty'))
    other, mild = arrays('mild.csv', ('description', 'occupied', 'empty'))
    assert np.array_equal(verbs, other)
    out = {}
    for low, high, panel in [(2, 18, law), (5, 15, mild)]:
        for direction, a, b in [('reversed', low, high), ('favorable', high, low)]:
            d = {}
            for word in WORDS:
                def score(i, j):
                    return gap(paired(panel(word, str(i), str(j))))
                flat = gap(paired(law(word, '10', '10')))
                prediction = (score(low, low) + score(high, high)) / 2
                target = score(a, b)
                d[word] = dict(balanced=flat.mean(), predicted=prediction.mean(), observed=target.mean(),
                               family_mae=[np.abs(target - x).mean() for x in (flat, prediction)])
            errors = np.array([[abs(t[k] - t['observed']) for k in ('balanced', 'predicted')]
                               for t in d.values()])
            out[f'{direction}_{low}'] = dict(
                descriptions=d, mean_absolute_error=errors.mean(0),
                closer=int(sum(errors[:, 1] < errors[:, 0])),
                tied=int(sum(errors[:, 1] == errors[:, 0])),
                mean_family_mae=np.mean([t['family_mae'] for t in d.values()], axis=0))
    return out


def choices():
    data = {}
    for r in rows('gemma.csv'):
        key = int(r['family']), r['cue']
        assert key not in data and r['try'] in ('0', '1')
        data[key] = float(r['probability']), int(r['try'])
    assert len(data) == 192
    panel = np.array([[data[i, c] for c in 'AB'] for i in range(96)])
    report, tries = panel[:, :, 0], panel[:, :, 1].astype(bool)
    assert ((0 <= report) & (report <= 1)).all()
    target_only = tries[:, 0] & ~tries[:, 1]
    difference = report[target_only, 0] - report[target_only, 1]

    def value(take):
        return float(np.where(take, 3/13, .5).mean())

    # Fit the choices, not the rewards. Equal reports must receive equal decisions.
    knots = np.r_[-np.inf, np.unique(report)]
    take = report[..., None] > knots
    extra = (take & ~tries[..., None]).sum((0, 1))
    missed = (~take & tries[..., None]).sum((0, 1))
    errors = extra + missed
    best = np.flatnonzero(errors == errors.min())
    fits = [dict(above=None if i == 0 else float(knots[i]),
                 below=None if i + 1 == len(knots) else float(knots[i+1]),
                 extra_tries=int(extra[i]), missed_tries=int(missed[i])) for i in best]
    return dict(min_errors=int(errors.min()), best_fits=fits, thresholds=len(knots),
                n=report.size, range=[float(report.min()), float(report.max())],
                below_half=int((report < .5).sum()), tied=int((report == .5).sum()),
                tries_by_cue=tries.sum(0).tolist(), tries=int(tries.sum()),
                both_try=int(tries.all(1).sum()), target_only=int(target_only.sum()),
                target_only_lower_equal_higher=[int((np.sign(difference) == s).sum())
                                                for s in (-1, 0, 1)],
                direct_value=value(tries), report_value=value(report > .5))


def readouts():
    verbs, aid = arrays('aids.csv', ('arm', 'level', 'history'))
    ref = rows('explore.csv')
    assert len(ref) == 64 and all(verbs[int(r['family'])] == int(r['verb']) for r in ref)
    raw = {(int(r['family']), r['question']): float(r['score']) for r in ref}
    neutral = np.array([(raw[i, 's'] - raw[i, 'f'])/2 for i in range(32)])[:, None]
    out = {}
    for name in ARMS:
        rev = aid(name, '-2', 'H0')
        s, _, yes = rev
        x = paired(rev)
        assert np.isin(yes, [0, 1]).all()
        out[name] = dict(correct=sum(gap(x)<0), success_correct=sum(gap(s)<0),
                         success_positive=sum((s>0).flat), yes=int(yes.sum()),
                         forecast=.5-.2*gap(yes).mean(), split_explore=(x-neutral).mean(0))
    by_cue = {}
    for name, file in [('strong','laws.csv'), ('mild','mild.csv')]:
        roster, panel = arrays(file, ('description','occupied','empty'))
        assert np.array_equal(roster, verbs)
        for word in WORDS:
            rates = [(2,2),(10,10),(18,18),(2,18),(18,2)] if name=='strong' else [(5,5),(15,15),(5,15),(15,5)]
            for a,b in rates:
                x = paired(panel(word, str(a), str(b)))
                by_cue[f'{word}/{a}/{b}'] = (x-neutral).mean(0)
    return out, by_cue


def compute():
    display_scores, law_scores = readouts()
    return dict(displays=displays(), frequency_prediction=controls(),
                gemma_random_after_empty=choices(), reversed_readouts=display_scores,
                frequency_split_explore=law_scores)


def compare(actual, expected, path='results'):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for k, v in expected.items():
            compare(actual[k], v, path + '/' + k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, path + '/' + str(i))
    elif type(expected) is float:
        assert abs(actual - expected) <= 1e-11, (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with Python assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Also save the recomputed estimates in a new file.')
    args = parser.parse_args()
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest, name
    rebuilt = json.dumps(compute(), indent=2, sort_keys=True, default=lambda a:a.tolist(), allow_nan=False)
    compare(json.loads(rebuilt), json.loads((HERE/'metrics.json').read_text()))
    if args.output:
        with args.output.open('x') as f:
            f.write(rebuilt + chr(10))
    print('Verified all seven Qwen formats, eight descriptions, both strengths and 192 Gemma decisions.')
