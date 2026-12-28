"""Retrospective algebraic comparisons of recorded gaps, by card and model.

Usage: python -B analysis.py CROSS_DIR EARLIER_CARD_DIR (requires NumPy).
The sibling precision audit verifies journal digests and constructs scores
for each saved representation. Nothing is sampled or sent to a model.
"""
from pathlib import Path
import json
import sys
import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root/'card_score_precision_2026-12-28'))
from analysis import read_scores


def measure(scores, wording, dictionary):
    families = sorted({key[2] for key in scores})
    assert len(families) == 32
    def gap(family, rule):
        contrasts = []
        for first in 'AB':
            key = (wording, dictionary, family, first, rule)
            vals = {cue: scores[key+(cue,'s')] - scores[key+(cue,'f')] for cue in 'AB'}
            contrasts.append(vals['A'] - vals['B'])
        return (contrasts[0]+contrasts[1])/4
    f,n,r = np.array([[gap(k, rule) for k in families] for rule in (18,10,2)])
    assert f.shape == (32,3) and np.isfinite([f,n,r]).all()
    o,mid = (f-r)/2, (f+r)/2
    shift = mid-n
    assert np.array_equal(o > abs(mid), (f>0)&(r<0))
    out = {}
    for name,center in [('observed',mid),('zero_shift',n),('zero_random_gap',shift),('zero_midpoint',0)]:
        delta = o-abs(center)
        assert np.array_equal(delta>0, (center+o>0)&(center-o<0))
        out[name] = {label: dict(correct=int(sum(col>0)),ties=int(sum(col==0)),
                               min_margin_nats=float(min(col)/unit),max_margin_nats=float(max(col)/unit))
                     for col,label,unit in zip(delta.T, ('recorded','unrounded','logits'),(1e6,1,1),strict=True)}
    return out


if __name__ == '__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit(__doc__)
    baseline=json.loads((root/'card_score_precision_2026-12-28/metrics.json').read_bytes())
    data={}
    for model in ('gemma','qwen'):
        scores=read_scores(Path(sys.argv[1]),Path(sys.argv[2]),model)
        data[model]={}
        for word in ('original','revised'):
            for dictionary in (False,True):
                kind='dictionary' if dictionary else 'bare'
                stats=measure(scores,word,dictionary)
                assert {k:v['correct'] for k,v in stats['observed'].items()} == baseline[model][word]['joint_'+kind]
                data[model][word+'_'+kind]=stats
    print(json.dumps(data,indent=2,sort_keys=True,allow_nan=False))
