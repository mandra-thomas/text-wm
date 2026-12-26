"""Verify aggregate parity with a new replay and the independent integer calculation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import json
import math

FILES = {'score_intervals':3780, 'policy_intervals':532, 'score_leave_out':17640,
         'policy_leave_out':8085, 'ceilings':10920, 'policies':32760}
ROOT = Path(__file__).resolve().parent/'results'


def rows(directory, name):
    with (directory/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)


def compatible(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
    except ValueError:
        return False


def verify(directory):
    for name,n in FILES.items():
        count = 0
        for actual, expected in zip(rows(directory,name),rows(ROOT,name),strict=True):
            count += 1
            assert actual.keys()==expected.keys()
            for k in actual:
                assert compatible(actual[k],expected[k]), (name,count,k,actual[k],expected[k])
        assert count==n
    for key in ('seed','resamples','min_positive_train_families','gates','inputs','commit'):
        assert json.loads((directory/'provenance.json').read_text())[key] == json.loads((ROOT/'provenance.json').read_text())[key]
    assert (directory/'TABLES.md').read_bytes()==(ROOT/'TABLES.md').read_bytes()

    def key(r):
        return tuple(r[k] for k in ('model','history','strength','guarantee','readout','policy'))
    data = {key(r):r for r in rows(directory,'policies')}
    assert len(data)==FILES['policies']
    comparisons = 0
    for r in rows(ROOT,'payoffs'):
        r['readout']='paired'
        if r['policy']=='subtract_random':
            r.update(readout='minus_random',policy='common_up')
        match=data[key(r)]
        for field in ('favorable','reversed','equal_mix','favorable_minus_reversed'):
            assert compatible(r[field],match[field])
            comparisons+=1
    assert comparisons==14560

    for r in rows(directory,'policy_intervals'):
        cell=(r['model'],'H0','2','0.5')
        point=float(data[cell+(r['readout'],r['policy'])][r['quantity']])
        base=float(data[cell+('paired','common_up')][r['quantity']])
        assert compatible(r['mean'],point)
        assert compatible(r['vs_raw_up_mean'],point-base)
    for name,fields in [('score_leave_out',('model','history','readout','metric')),
                        ('policy_leave_out',('model','readout','policy'))]:
        labels={}
        for r in rows(directory,name):
            labels.setdefault(tuple(r[k] for k in fields),set()).add(r['omit'])
        for label in labels.values():
            assert Counter(x.split()[0] for x in label)=={'noun':97,'verb':8}
    print('Verified all six aggregate CSVs, summary tables, source identifiers, '
          'deletion sets and 14,560 independent payoff comparisons.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use Python without optimization so checks remain enabled.')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    verify(parser.parse_args().out)
