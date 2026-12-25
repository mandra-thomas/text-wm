"""Exact finite-score analysis of uninspected houses. Python 3.10+, standard library."""
from collections import Counter
import csv
from decimal import Decimal as D
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EPS = D('0.000001')


def inputs(base):
    def read(name):
        if base.is_dir():
            return (base / name).read_bytes()
        with ZipFile(base) as archive:
            return archive.read(name)
    house = json.loads(gzip.decompress(read('house/inputs.json.gz')), parse_float=D)
    extra = json.loads(read('controls_and_readouts/readouts_inputs.json'), parse_float=D)
    assert house['verb'] == [x['verb'] for x in extra['items']]
    assert house['announcement'] == [x['announce'] for x in extra['items']]
    assert len(house['scores']) == 7 and len(extra['models']) == 3
    return house, extra


def questions(data, level):
    def side(obj):
        keys = [f'goal|{level}|H0|{obj}|{p}' for p in 'sf']
        for (sy, sn), (fy, fn) in zip(*(data[k] for k in keys), strict=True):
            assert all(x * 1000000 == int(x * 1000000) for x in (sy, sn, fy, fn))
            yield (D(sy) - sn - fy + fn) / 2
    return list(zip(side('A'), side('B'), strict=True))


def datasets(house, extra):
    for model, data in house['scores'].items():
        scores = {j: questions(data['evaluation'], j) for j in (-2, 2)}
        if model in extra['models']:
            for j in scores:
                assert scores[j] == [tuple(p) for p in extra['models'][model]['scores']['LS'][f'H0_{j}']]
        yield model, 'question', scores
    for model, data in extra['models'].items():
        yield model, 'reply', {j: [tuple(map(D, p)) for p in data['scores']['reply'][f'H0_{j}']] for j in (-2, 2)}


def sweep(pairs):
    # Pairs are (score for the preferable attempt, score for the preferable decline).
    changes = Counter()
    for high, low in pairs:
        changes[high] += 1
        changes[low] -= 1
    # At a strict cutoff equal to the current score, its entire block still declines.
    count = 0
    trials = []
    for score in sorted(changes, reverse=True):
        trials.append((count, score))
        count += changes[score]
    assert count == 0  # the additional all-attempt rule
    best, cut = max(trials)
    return best, cut


def fixed(pairs):
    return sum((high > 0) - (low > 0) for high, low in pairs)


def shift(pairs, delta):
    return [(a + delta, b - delta) for a, b in pairs]


def scope(model, readout):
    # Transcribed qualifications. No estimates are read from reference results.
    if readout == 'reply':
        return {'gemma4-31b-it': 'framing passed',
                'qwen3.5-9b': 'descriptive only (Q4 about zero)',
                'qwen3-8b': 'not assessable (RG2/RG3 both framings)'}[model]
    failed = {'gemma4-31b-it': '', 'llama3.1-8b': 'G6a', 'mistral-7b-v0.3': 'G6a',
              'olmo2-7b-instruct': 'G4 G5 G6a', 'qwen3-8b': 'G4',
              'qwen3.5-9b': 'G6a', 'qwen3.8-27b': ''}[model]
    return 'G0-G3 passed' + (' / failed ' + failed if failed else ' / all passed')


def omissions(rows, model, readout, condition, pairs, house):
    for field in ('verb', 'announcement'):
        groups = house[field] * (len(pairs) // 96)
        for excluded in sorted(set(groups)):
            kept = [p for p, g in zip(pairs, groups, strict=True) if g != excluded]
            k, _ = sweep(kept)
            rows.append(dict(model=model, readout=readout, condition=condition,
                             scope=scope(model, readout), field=field, excluded=excluded,
                             pairs=len(kept), best_units=k,
                             best_value=format(D('0.5') + D('0.2') * k / len(kept), '.9f')))


def report(model, readout, condition, pairs):
    n = len(pairs)
    assert n == (192 if condition == 'shared' else 96)
    def value(k):
        return format(D('0.5') + D('0.2') * k / n, '.9f')
    def share(k):
        return format(D(k) / n, '.9f')
    win = sum(a > b for a, b in pairs)
    ties = sum(a == b for a, b in pairs)
    zero = fixed(pairs)
    best, cut = sweep(pairs)
    down, up = shift(pairs, -EPS), shift(pairs, EPS)
    # Independent direct enumeration, including both constants.
    cuts = {x for pair in pairs for x in pair}
    assert best == max([0] + [sum((a > c) - (b > c) for a,b in pairs) for c in cuts])
    assert 0 <= best <= win and best >= zero
    preferred, other = map(sorted, zip(*pairs))
    rank_margin = min(b-a for a,b in zip(preferred, other, strict=True))
    assert (best == 0) == (rank_margin >= 0)
    if rank_margin >= 0:
        assert sweep(shift(pairs, rank_margin / 2))[0] == 0
        assert sweep(shift(pairs, rank_margin / 2 + EPS))[0] > 0
    return dict(model=model, readout=readout, condition=condition, scope=scope(model, readout), pairs=n, favorable=win,
                equal=ties, adverse=n-win-ties, zeros=sum(x == 0 for p in pairs for x in p),
                zero_units=zero, best_units=best, zero_value=value(zero), best_value=value(best),
                zero_fraction=share(zero), best_fraction=share(best), pair_ceiling=value(win),
                highest_best_cutoff=str(cut), min_rank_margin=str(rank_margin),
                no_gain_radius=str(rank_margin / 2) if rank_margin >= 0 else '',
                decreasing_best=value(sweep([(b, a) for a, b in pairs])[0]),
                zero_low=value(fixed(down)), zero_high=value(fixed(up)),
                best_low=value(sweep(down)[0]), best_high=value(sweep(up)[0]))


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so all checks execute')
    base = Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent
    house, extra = inputs(base)
    rows, omitted = [], []
    for model, readout, scores in datasets(house, extra):
        rev = [(b, a) for a,b in scores[-2]]
        pos = scores[2]
        for condition, pairs in [('reversed', rev), ('positive', pos), ('shared', rev + pos)]:
            rows.append(report(model, readout, condition, pairs))
            omissions(omitted, model, readout, condition, pairs, house)
    for name, records in [('bounds.csv', rows), ('omissions.csv', omitted)]:
        write(name, records)


def write(name, rows):
    with (HERE / name).open('w', newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
