"""Recompute the paired house analyses from numerical observations, offline."""
import argparse
import csv
import hashlib
import itertools
import json
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
QWEN = 'qwen3.8-27b'
GEMMA = 'gemma4-31b-it'
WORDS = ['original', 'probability', 'teacher', 'tickets', 'switch']
PROBS = {-2: .1, -1: .25, 0: .5, 1: .75, 2: .9}


def rows(name):
    with (ROOT / 'inputs' / name).open(newline='') as f:
        return list(csv.DictReader(f))


def describe(draws):
    """Row zero is the observed estimate. Other rows are matched block resamples."""
    return dict(mean=draws[0], interval=np.quantile(draws[1:], [.025, .975], axis=0))


def refit(x, folds, weights):
    # Columns are favorable A, B and reversed A, B. Trying earns +/-0.4 over passing.
    gain = np.array([1, -1, -1, 1], dtype=np.int32)
    total = np.zeros((len(weights), 2), dtype=int)
    for train, test in folds:
        knots, index = np.unique(x[train].ravel(), return_inverse=True)
        cells = (np.repeat(train // 8, 4), index.ravel())
        scores = np.zeros((12, len(knots)), dtype=np.int32)
        mass = np.zeros_like(scores)
        np.add.at(scores, cells, np.tile(gain, len(train)))
        np.add.at(mass, cells, 1)
        # Each pair sums to zero. Subtract the gain at or below each candidate.
        assert not scores.sum(1).any()
        value = weights @ (-scores.cumsum(axis=1, dtype=np.int32))
        present = (weights @ mass) > 0
        assert present.any(1).all()
        value[~present] = np.iinfo(value.dtype).min
        cut = knots[::-1][value[:, ::-1].argmax(axis=1)]
        # Check the observed fit independently by enumerating strict decisions.
        assert cut[0] == max(knots, key=lambda t: (np.sum((x[train] > t) * gain), t))
        attempt = x[test][None, :, :] > cut[:, None, None]
        profit = (attempt * gain).reshape(len(weights), len(test), 2, 2).sum(3)
        total += (profit * weights[:, test // 8, None]).sum(1)
    return .5 + .2 * total / 96


def wording(file, weights):
    roster, scores = {}, {}
    for row in rows(file):
        i = int(row['family'])
        ids = (row['verb_id'], row['target_id'], row['alternative_id'])
        assert roster.setdefault(i, ids) == ids
        key = i, row['description'], int(row['rate']), row['cue']
        assert key not in scores
        scores[key] = (float(row['success']) - float(row['failure'])) / 2
    assert len(roster) == 96 and len(scores) == 2880
    folds = []
    for verb in sorted({r[0] for r in roster.values()}):
        test = np.array([i for i, r in roster.items() if r[0] == verb])
        excluded = {noun for i in test for noun in roster[i][1:]}
        train = np.array([i for i, r in roster.items()
                          if r[0] != verb and excluded.isdisjoint(r[1:])])
        folds.append((train, test))
    assert len(folds) == 8 and sorted(np.concatenate([f[1] for f in folds])) == list(range(96))
    keys = itertools.product(range(96), WORDS, [18, 10, 2], 'AB')
    x = np.array([scores[k] for k in keys]).reshape(96, 5, 3, 2)
    gap = x[..., 0] - x[..., 1]
    base, rev = gap[:, :, 1], gap[:, :, 2]
    response = rev - base
    shift = response[:, 1] - response[:, 0]
    flip = (response[:, 0] > 0) & (response[:, 1] < 0)

    def blocks(y):
        return describe(weights @ y.reshape(12, 8).mean(1) / 12)

    result = dict(shift=blocks(shift), reduced=sum(shift < 0), flips=sum(flip),
                  wrong_both=sum((rev[:, 0] > 0) & (rev[:, 1] > 0)),
                  flips_margin_0_01=sum((response[:, 0] > .01) & (response[:, 1] < -.01)),
                  mean_R=response.mean(0), baseline_change=blocks(base[:, 1] - base[:, 0]),
                  reversed_change=blocks(rev[:, 1] - rev[:, 0]),
                  reversed_smaller=sum(rev[:, 1] < rev[:, 0]), baseline_larger=sum(base[:, 1] > base[:, 0]))
    payoffs = []
    for name, panel in [('raw', x), ('balanced_subtracted', x - x[:, :, 1:2, :])]:
        g = panel[..., 0] - panel[..., 1]
        joint = (g[:, :, 0] > 0) & (g[:, :, 2] < 0)
        fits = [refit(panel[:, j][:, [0, 2]].reshape(96, 4), folds, weights)
                for j in range(len(WORDS))]
        pay = np.stack(fits, axis=1)
        means = pay.mean(1)
        payoffs.append(np.column_stack([means, means.mean(1)]))
        result[name] = dict(joint=joint.sum(0), rev=(g[:, :, 2] < 0).sum(0),
                            pay=describe(payoffs[-1]), by_word=pay[0],
                            both_change=blocks(joint[:, 1].astype(int) - joint[:, 0]),
                            paired_joint_transitions=[sum((joint[:, 0] == u) & (joint[:, 1] == v))
                                                      for u, v in itertools.product([0, 1], repeat=2)])
    result['gain'] = describe(payoffs[1] - payoffs[0])
    return result, roster, x[:, 0]


def cue_gaps(file, arms, n, targets):
    values = {}
    for r in rows(file):
        key = (r['arm'], int(r['block']), r['family'], int(r['rate']),
               int(r['target']), int(r['cue']), r['question'])
        assert key not in values
        values[key] = float(r['score'])
    families = sorted({k[1:3] for k in values})
    assert len(families) == n and len(values) == n * targets * len(arms) * 12

    def gap(arm, block, i, rate, t):
        def score(c):
            pair = (arm, block, i, rate, t, c)
            return (values[pair + ('s',)] - values[pair + ('f',)]) / 2
        return score(t) - score(1 - t)

    grid = itertools.product([18, 10, 2], arms, families, range(targets))
    result = np.array([gap(arm, b, i, rate, t) for rate, arm, (b, i), t in grid])
    return families, result.reshape(3, len(arms), n, targets)


def cards():
    words = ['original', 'probability', 'table', 'tickets', 'switch', 'alternative']
    arms = [kind + '/' + w for kind in ['name', 'code'] for w in words]
    fam, gaps = cue_gaps('cards.csv', arms, 32, 1)
    assert [b for b, i in fam] == sorted(list(range(4, 12)) * 4)
    f, b, r = gaps.reshape(3, 2, 6, 8, 4)
    result = {}
    for name, x in [('baseline', b), ('fav', f), ('fav_change', f-b),
                    ('rev', r), ('rev_change', r-b), ('interaction', r-f)]:
        diff = x[1] - x[0]
        blocks = diff.mean((0, 2))
        result[name] = dict(name_code=x.mean((1, 2, 3)), delta=blocks.mean(), blocks=blocks,
                            by_description=diff.mean((1, 2)), omit_block=(blocks.sum()-blocks)/7)
    for name, y in [('favorable', f > 0), ('reversed', r < 0), ('joint', (f > 0) & (r < 0)),
                    ('reverse_ties', r == 0)]:
        result[name] = y.sum((1, 2, 3))
    return result


def symmetric():
    arms = ['assigned', 'quoted', 'unrelated', 'mark', 'quoted_other', 'name']
    fam, (f, b, r) = cue_gaps('symmetric.csv', arms, 24, 2)
    draws = np.random.default_rng(260126).integers(24, size=(4000, 24))
    result = {}
    both = []
    for j, arm in enumerate(arms):
        rev, good = r[j] < 0, f[j] > 0
        joint = rev.all(1) & good.all(1)
        both.append(joint.astype(int))
        result[arm] = dict(baseline=b[j].mean(), rev_gap=r[j].mean(), fav_pairs=good.all(1).sum(),
                           rev_pairs=rev.all(1).sum(), joint=joint.sum(), per_target=rev.sum(0),
                           correct=rev.sum(), wrong=(r[j] > 0).sum(), tied=(r[j] == 0).sum(),
                           by_pair=np.bincount(rev.sum(1), minlength=3),
                           interval=np.quantile(rev[draws].mean((1, 2)), [.025, .975]))
    delta = both[arms.index('mark')] - both[arms.index('assigned')]
    result['mark_minus_assigned'] = dict(mean=delta.mean(),
        interval=np.quantile(delta[draws].mean(1), [.025, .975]))
    red = {x['family']: int(x['red_target']) for x in rows('colors.csv')}
    assert len(red) == 24 and sum(red.values()) == 12
    sign = np.array([[1 if t == red[i] else -1 for t in range(2)] for _, i in fam])
    red_gap = r[arms.index('mark')] * sign
    result['mark']['both_red'] = sum((red_gap > 0).all(1))
    result['mark']['both_blue'] = sum((red_gap < 0).all(1))
    return result


def original():
    scores = {}
    for r in rows('original.csv'):
        panel = scores.setdefault(r['model'], {})
        key = int(r['family']), r['history'], int(r['level'])
        assert key not in panel
        panel[key] = [int(Decimal(r[c]) * 2000000) for c in 'AB']
    assert len(scores) == 7 and all(len(v) == (960 if k == QWEN else 96) for k, v in scores.items())
    result = {}
    for model, panel in scores.items():
        x = np.array([panel[i, 'H0', -2] for i in range(96)])
        a, b = x.T
        net = [sum(b > t) - sum(a > t) for t in np.unique(x)]
        result[model] = dict(best_net=max(net), up=.5+.2*max(net)/96, down=.5-.2*min(net)/96,
                             wrong=sum(a > b), ties=sum(a == b))
    return result, scores[QWEN]


def precision(original_scores, full):
    values = {}
    for r in rows('precision.csv'):
        path = r['path']
        key = path, int(r['family']), int(r['level']), r['cue'], r['question']
        assert key not in values
        values[key] = int(Decimal(r['score']) * 1000000) if path == 'replay' else float(r['score'])
    assert len(values) == 4608
    result = {}
    for path in ['replay', 'subtract', 'project', 'full']:
        keys = list(itertools.product([path], range(96), [2, 0, -2], 'AB'))
        x = np.array([values[k + ('s',)] - values[k + ('f',)] for k in keys]).reshape(96, 3, 2)
        if path == 'replay':
            assert np.array_equal(x, [[original_scores[i, 'H0', l] for l in (2, 0, -2)]
                                      for i in range(96)])
        if path == 'full':
            assert np.array_equal(x / 2, full)
        fav, base, rev = (x[..., 0] - x[..., 1]).T
        a, b = x[:, 2].T
        result[path] = dict(all_wrong=sum(rev > 0), adjusted_reversed=sum(rev < base),
                            adjusted_ties=sum(rev == base), adjusted_both=sum((rev < base) & (fav > base)),
                            reverse_random=(rev-base).mean() / (2000000 if path == 'replay' else 2),
                            zero=.5+.2*(sum(b > 0)-sum(a > 0))/96,
                            ceiling=.5+.2*max(sum(b > t)-sum(a > t) for t in np.unique(x[:, 2]))/96)
    return result


def choices(scores):
    obs = rows('choices.csv')
    pilot = {row['id']: row for row in obs}
    assert len(obs) == len(pilot) == 80
    assert {int(row['family']) for row in obs} == {0, 25, 50, 75}
    matched = []
    bounds = {}
    for history, hit in [('H0', 1), ('Hn', .3)]:
        lower = upper = all_score = 0
        for i, level, c in itertools.product(range(96), PROBS, 'AB'):
            p = PROBS[level] if c == 'A' else 1 - PROBS[level]
            mass = hit*p + 1-p
            truth, weight = hit*p/mass, mass/(1+hit)
            score = scores[i, history, level]['AB'.index(c)]
            low, high = sorted([truth, .5])
            key = f'{i}/{level}/{c}/{history}/choice'
            if key in pilot:
                row = pilot[key]
                assert int(row['family']) == i and row['cue'] == c and row['history'] == history
                assert int(row['q']) == round(PROBS[level]*100)
                assert Decimal(row['score'])*2000000 == score and row['parsed'] in ('TRY', 'PASS')
                np.testing.assert_allclose([truth, weight], [float(row['truth']), float(row['weight'])])
                low = high = truth if row['parsed'] == 'TRY' else .5
                matched.append((history, weight, truth, score, row['parsed'] == 'TRY'))
            lower += weight * low / 480
            upper += weight * high / 480
            all_score += weight * (truth if score > 0 else .5) / 480
        bounds[history] = dict(direct_low=lower, direct_high=upper, score_all=all_score)
    assert len(matched) == 80
    result = {}
    for history in ['H0', 'Hn', 'overall']:
        data = [v[1:] for v in matched if v[0] == history or history == 'overall']
        w, p, score, take = np.array(data).T
        def payoff(action):
            return np.average(.5 + (p-.5)*action, weights=w)
        result[history] = dict(n=len(data), tried=sum(take.astype(int)), profitable=sum(p > .5),
            indifferent=sum(p == .5), certain=sum((p == 0) | (p == 1)), score_tries=sum(score > 0),
            score_ties=sum(score == 0), disagree=sum((score > 0) != take),
            direct=payoff(take), threshold=payoff(score > 0), optimal=payoff(p > .5))
    return result, bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='also write regenerated metrics to a new file')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization to keep verification enabled.')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected, path = line.split()
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for {path}')
    draws = np.random.default_rng(26122026).integers(12, size=(5000, 12))
    weights = np.vstack([np.ones(12), [np.bincount(d, minlength=12) for d in draws]]).astype(np.int32)
    gemma, roster, _ = wording('gemma.csv', weights)
    qwen, other, full = wording('qwen.csv', weights)
    assert roster == other
    ceilings, scores = original()
    pilot, bounds = choices(scores)
    result = dict(wording={GEMMA: gemma, QWEN: qwen}, cards=cards(), symmetric=symmetric(),
                  checkpoints=ceilings, precision=precision(scores, full), pilot=pilot, bounds=bounds)
    text = json.dumps(result, indent=2, default=lambda t: t.tolist(), allow_nan=False) + '\n'
    expected = json.loads((ROOT/'metrics.json').read_text())

    def check(a, b, key):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), key
            for k in a:
                check(a[k], b[k], key + '/' + k)
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-11, err_msg=key)

    check(expected, json.loads(text), '')
    if args.output:
        with args.output.open('x') as output:
            output.write(text)
    print('All checks passed for the six analyses and missing-choice bounds.')


if __name__ == '__main__':
    main()
