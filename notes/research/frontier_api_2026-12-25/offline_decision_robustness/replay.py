"""Aggregate held-out decisions from two immutable public Git inputs."""
from argparse import ArgumentParser
from bisect import bisect_right
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from synthetic import simulate

COMMIT = 'bcea22bc63da171139a47151c362298053632a9a'
SCORES = 'notes/research/decision_supplements_2026-12-25/house/inputs.json.gz'
FAMILIES = 'notes/research/calibration_decisions_2026-12-25/house/inputs.json'
DIGESTS = {
    SCORES: '87b2c38d55b2de2ed36b307d5af9a372fb9cfccae90db06e115367f60ab8dea5',
    FAMILIES: 'aec089ad7842a5b6565e3036d8037bd555fae3a301497c9dff99d629881eba8f',
}
PRICES = (1, 2, 4, 5, 6, 8, 10, 12, 14, 15, 16, 18, 19)
ALL = (0, 1, 2, 3)
BY_CUE = ((0, 2), (1, 3))
BY_LAW = ((0, 1), (2, 3))


def load(repo, name):
    raw = subprocess.check_output(['git', '-C', str(repo), 'show', COMMIT + ':' + name])
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError('Input hash mismatch for ' + name)
    return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw,
                      parse_float=Decimal)


def split(rows):
    for verb in sorted({r['verb'] for r in rows}):
        test = [i for i, r in enumerate(rows) if r['verb'] == verb]
        withheld = {rows[i][c] for i in test for c in 'AB'}
        train = [i for i, r in enumerate(rows)
                 if r['verb'] != verb and withheld.isdisjoint((r['A'], r['B']))]
        assert train and test and not set(train).intersection(test)
        yield train, test


def score_matrix(data, history, strength):
    def micro(value):
        v = value * 1_000_000
        assert v == int(v)
        return int(v)

    def score(i, law, cue):
        prefix = f'goal|{law}|{history}|{cue}|'
        sy, sn = map(micro, data[prefix + 's'][i])
        fy, fn = map(micro, data[prefix + 'f'][i])
        # Twice the usual paired log odds in millionths of a nat.
        return sy - sn + fn - fy

    raw, residual = [], []
    for i in range(96):
        baseline = [score(i, 0, c) for c in 'AB']
        row = [score(i, k, c) for k in (strength, -strength) for c in 'AB']
        raw.append(row)
        residual.append([x - baseline[j % 2] for j, x in enumerate(row)])
    return raw, residual


def curve(x, train, columns, hit, mass):
    """Group equal scores. Each knot has joint occupied mass and total mass."""
    counts = {}
    for i in train:
        for j in columns:
            knot = counts.setdefault(x[i][j], [0, 0])
            knot[0] += hit[j]
            knot[1] += mass[j]
    return [(s, *counts[s]) for s in sorted(counts)]


def cutoff(points, price, sign):
    """Optimize an increasing split on the signed score, preserving whole ties."""
    knots = points if sign == 1 else [(-s, h, m) for s, h, m in reversed(points)]
    total = sum(20*h - price*m for s, h, m in knots)
    best = gain = total
    cut = None
    for s, h, m in knots:
        gain -= 20*h - price*m
        if gain > best or (gain == best and cut is not None and abs(s) < abs(cut)):
            best, cut = gain, s
    if best == 0:
        return best, lambda x: False
    if best == total:
        return best, lambda x: True
    return best, lambda x: sign*x > cut


def monotone(points):
    """Pool adjacent violators with exact integer comparisons and joint weights."""
    blocks = []
    for x, h, m in points:
        blocks.append((x, h, m))
        while len(blocks) > 1:
            left, a, b = blocks[-2]
            _, c, d = blocks[-1]
            if a*d <= c*b:
                break
            blocks[-2:] = [(left, a+c, b+d)]
    starts = [z[0] for z in blocks]

    def choose(x, price):
        _, h, m = blocks[max(0, bisect_right(starts, x)-1)]
        return 20*h > price*m
    return choose


def policies(raw, residual, folds, prior, strength):
    # All probabilities use a common denominator within history and law.
    a, b = prior
    k = 18 if strength == 2 else 15
    likelihoods = (k, 20-k, 20-k, k)
    hit = [a*t for t in likelihoods]
    mass = [h + b*(20-t) for h, t in zip(hit, likelihoods)]
    total = 20*(a+b)
    assert sum(mass[:2]) == sum(mass[2:]) == total
    rules = ('common_up', 'common_down', 'task_up', 'law_either', 'subtract_random',
             'isotonic_up', 'bayes', 'blind', 'law_up', 'common_either')
    values = {(p, rule): [0, 0] for p in PRICES for rule in rules}
    for train, test in folds:
        points = {cols: curve(raw, train, cols, hit, mass)
                  for cols in (ALL, *BY_CUE, *BY_LAW)}
        base = curve(residual, train, ALL, hit, mass)
        isotonic = monotone(points[ALL])
        for p in PRICES:
            gain = [20*h - p*m for h, m in zip(hit, mass)]
            up, down, either = {}, {}, {}
            for cols, knots in points.items():
                u, up[cols] = cutoff(knots, p, 1)
                d, down[cols] = cutoff(knots, p, -1)
                either[cols] = up[cols] if u >= d else down[cols]
            _, adjusted = cutoff(base, p, 1)
            for i in test:
                for j, x in enumerate(raw[i]):
                    law = j // 2
                    decisions = (up[ALL](x), down[ALL](x), up[BY_CUE[j % 2]](x),
                                 either[BY_LAW[law]](x), adjusted(residual[i][j]),
                                 isotonic(x, p), gain[j] > 0, sum(gain) > 0,
                                 up[BY_LAW[law]](x), either[ALL](x))
                    for name, choose in zip(rules, decisions, strict=True):
                        values[p, name][law] += 20*hit[j] if choose else p*mass[j]
    for (p, name), (f, r) in values.items():
        assert f <= values[p, 'bayes'][0] and r <= values[p, 'bayes'][1]
        denom = 20*total*len(raw)
        assert values[p, 'blind'] == [max(p*total, 20*20*a)*len(raw)]*2
        yield dict(guarantee=p/20, policy=name, favorable=f/denom, reversed=r/denom,
                   equal_mix=(f+r)/(2*denom), favorable_minus_reversed=(f-r)/denom)


def run(repo, out):
    meta, data = load(repo, FAMILIES), load(repo, SCORES)
    families = meta['families']
    assert len(families) == 96
    assert [r['verb'] for r in families] == data['verb']
    assert [r['announce'] for r in families] == data['announcement']
    folds = list(split(families))
    assert len(folds) == 8 and sorted(i for _, test in folds for i in test) == list(range(96))
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for model, record in sorted(data['scores'].items()):
        failed = ','.join(k for k in ('G0','G1','G2','G3','G4','G5','G6a','G6b')
                          if not meta['gates'][model][k])
        for h, prior in [('H0', (1,1)), ('Hn', (3,10))]:
            for strength in (2, 1):
                x, y = score_matrix(record['evaluation'], h, strength)
                for row in policies(x, y, folds, prior, strength):
                    rows.append(dict(model=model, unmet_checks=failed, history=h,
                                     strength=strength, **row))
    assert len(rows) == 7*2*2*13*10
    with (out/'payoffs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    metrics = simulate(4096)
    (out/'synthetic.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(f"Verified {len(rows)} payoff rows and {metrics['problems']} synthetic problems.")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python without optimization so checks remain enabled.')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.out)
