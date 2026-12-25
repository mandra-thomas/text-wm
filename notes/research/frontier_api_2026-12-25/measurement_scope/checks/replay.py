"""Reproduce two independent measurement checks from archived numbers."""
import json
from pathlib import Path
from statistics import mean, stdev
from bisect import bisect_left, bisect_right
from math import sqrt, isfinite

HERE = Path(__file__).resolve().parent

def verify(test):
    if not test:
        raise ValueError('Input or reference check failed')

def babyai(z):
    p, n = z['positive'], sorted(z['negative'])
    verify(len(n) == len(p) == 600 and all(map(isfinite, p + n)))
    wins = sum(bisect_left(n, v) for v in p)
    ties = sum(bisect_right(n, v) for v in p) - wins
    auc = (wins + ties / 2) / (len(p) * len(n))
    verify(abs(auc - z['expected']) < 1e-12 and abs(z['gate'] - 0.769975) < 1e-12)
    return dict(working=len(p), failed=len(n), wins=wins, ties=ties, auc=auc,
                threshold=z['gate'], passed=auc >= z['gate'])

def interval(x):
    # The 97.5th percentile of Student's t distribution with 11 degrees of freedom.
    delta = 2.200985160082949 * stdev(x) / sqrt(12)
    return [mean(x) - delta, mean(x) + delta]

def house(z):
    other, rows, ref = z['other'], z['rows'], z['reference']
    verify(len(rows) == 12 and all(len(r) == 8 and all(map(isfinite, r)) for r in rows))
    verify(set(other) == {'G0','G1','G2','G3','G4','G5','G6b'})
    def content(a, b, c, d):
        return ((a - b) - (c - d)) / 2 if other['G2'] else a - b
    sure = [content(*r[:4]) for r in rows]
    gap = [content(*r[4:]) - v for r, v in zip(rows, sure)]
    negative = sum(v < 0 for v in sure)
    spacing = sum(x > 0 for x in gap) >= 10 and mean(gap) > 1 and interval(gap)[0] > 0
    written = spacing and interval(sure)[1] < 0
    executable = written and negative >= 10
    for x, key in ((sure, 'sure_failure_below_0'), (gap, 'noisy_minus_sure')):
        verify(abs(mean(x) - ref[key]['estimate']) < 1e-10)
        verify(all(abs(a-b) < 1e-9 for a,b in zip(interval(x), ref[key]['ci95'])))
    verify(executable == ref['pass'] and spacing == ref['noisy_minus_sure']['pass'])
    verify(abs(negative / 12 - ref['sure_failure_below_0']['share_negative']) < 1e-12)
    rest = all(other.values())
    return dict(sure_mean=mean(sure), sure_interval=interval(sure), negative=negative,
                gap_mean=mean(gap), gap_interval=interval(gap), gap_pass=spacing,
                other_pass=rest, settled_written=written, settled_executable=executable,
                all_written=rest and written, all_executable=rest and executable)

if __name__ == '__main__':
    data = json.loads((HERE/'inputs.json').read_text())
    result = {k:{m:fn(z) for m,z in data[k].items()} for k,fn in [('house',house),('babyai',babyai)]}
    verify(len(result['babyai']) == 4 and len(result['house']) == 7)
    verify(not any(v['passed'] for v in result['babyai'].values()))
    core = {'gemma4-31b-it','qwen3.8-27b'}
    for k, eligible in [('all_executable',core), ('all_written',core | {'mistral-7b-v0.3'})]:
        verify({m for m,z in result['house'].items() if z[k]} == eligible)
    (HERE/'metrics.json').write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n')
