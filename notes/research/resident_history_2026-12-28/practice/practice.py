"""Recompute qualification and matched discrimination from anonymized numeric records.

Python 3.10+, standard library only. Run python3 practice.py > practice_summary.json
in the folder with practice.json. An exact empirical bootstrap resamples the eight
practice families, preserving all arms and answer polarities in each draw.
"""
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean
import json

ARMS = ('frequency', 'mechanism', 'examples', 'control')
CHECKS = ('physical', 'reading')


def interval(per_family, trials):
    """2.5th and 97.5th inverse empirical CDF percentiles as fractions correct."""
    histogram = Counter({0: 1})
    for _ in per_family:
        nxt = Counter()
        for previous, multiplicity in histogram.items():
            for count in per_family:
                nxt[previous + count] += multiplicity
        histogram = nxt
    total = len(per_family) ** len(per_family)
    assert sum(histogram.values()) == total
    def quantile(numerator):
        acc = 0
        for count in sorted(histogram):
            acc += histogram[count]
            if 40 * acc >= numerator * total:
                return count / (len(per_family) * trials)
    return [quantile(1), quantile(39)]


def summarize(rows):
    for row in rows:
        y, n = row['logits']
        assert isfinite(row['s']) and abs(y - n - row['s']) < 1e-6
        assert 0 < row['mass'] <= 1.000001
    tech = [d for d in rows if d['check'] is None]
    assert len(tech) == 4 and {d['arm'] for d in tech} == set(ARMS)
    repeat = max(abs(d['repeat'] - d['s']) for d in tech)
    pad = max(abs(d['pad'] - d['s']) for d in tech)
    flips = sum(d['pad'] * d['s'] <= 0 and abs(d['s']) > .5 for d in tech)
    technical = dict(n=4, repeat_max=repeat, pad_max=pad, flips=flips,
                     passed=repeat <= .01 and pad <= 1 and flips == 0)
    cases = [d for d in rows if d['check'] is not None]
    cells = {(d['family'], d['arm'], d['check'], d['yes']): d for d in cases}
    families = sorted({d['family'] for d in cases})
    assert len(families) == 8 and len(cases) == len(cells) == 128
    assert set(cells) == set(product(families, ARMS, CHECKS, (False, True)))
    mass = [d['mass'] for d in cases]
    result = dict(technical=technical, arms={}, totals={},
                  practice_mass=dict(minimum=min(mass), mean=fmean(mass), maximum=max(mass)))
    for check in CHECKS:
        correct, ordered, gains = [], [], []
        for f in families:
            count = n_ordered = 0
            for arm in ARMS:
                no, yes = (cells[f, arm, check, y] for y in (False, True))
                assert yes['pol'] == no['pol']
                count += int(yes['s'] > 0) + int(no['s'] < 0)
                gains.append(yes['s'] - no['s'])
                n_ordered += int(gains[-1] > 0)
            correct.append(count)
            ordered.append(n_ordered)
        result['totals'][check] = dict(
            absolute_correct=sum(correct), absolute_n=64,
            absolute_fraction_interval=interval(correct, 8),
            absolute_ties=sum(d['s'] == 0 for d in cases if d['check'] == check),
            matched_correct=sum(ordered), matched_n=32,
            matched_fraction_interval=interval(ordered, 4),
            matched_ties=gains.count(0), minimum_pair_gap=min(gains), mean_pair_gap=fmean(gains))
    for arm in ARMS:
        counts = {}
        for check, yes in product(CHECKS, (False, True)):
            sign = 1 if yes else -1
            counts[f'{check}_{yes}'] = sum(sign * cells[f, arm, check, yes]['s'] > 0 for f in families)
        result['arms'][arm] = dict(counts=counts, passed=min(counts.values()) >= 7)
    result['qualified'] = technical['passed'] and all(d['passed'] for d in result['arms'].values())
    return result


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without optimization so all checks execute.')
    data = json.loads(Path(__file__).with_name('practice.json').read_text())
    assert set(data) == {'gemma', 'qwen'}
    print(json.dumps({name: summarize(rows) for name, rows in data.items()},
                     indent=2, sort_keys=True, allow_nan=False))
