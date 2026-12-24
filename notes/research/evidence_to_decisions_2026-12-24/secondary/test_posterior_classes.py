import copy
import numpy as np
import pytest
import posterior_classes as p

def fixture():
    groups=sorted({p.posterior(a) for a,b in p.PATHS});rows={}
    for task in ['A','B']:
        for i,(a,b) in enumerate(sorted(p.PATHS)):
            q=p.posterior(a);level=1 if q==groups[3] else 0
            rows[f'{task}/{i}']={'task':task,'paths':[list(a),list(b)],'posterior':float(q),'item_delta':np.full((4,5),level).tolist()}
    return rows

def test_class_not_pair_weighted():
    r=p.summarize(fixture())['tasks']['A']
    assert len(r['classes'])==7 and sum(x['paths'] for x in r['classes'].values())==30
    assert r['equal_class_signed']['mean']==pytest.approx(1/7)
    assert r['equal_pair_signed']['mean']==pytest.approx(1/3)
    assert r['equal_class_signed']['families']==4

def test_preserve_absolute_before_cancellation():
    rows=fixture()
    for r in rows.values():r['item_delta']=[[1]*5,[-1]*5,[1]*5,[-1]*5]
    r=p.summarize(rows)['tasks']['B']
    assert r['equal_class_signed']['mean']==0
    assert r['equal_class_absolute']['mean']==1

def test_reject_incomplete_and_misaligned():
    rows=fixture();rows.pop(next(iter(rows)))
    with pytest.raises(ValueError,match='incomplete'):p.summarize(rows)
    rows=fixture();next(iter(rows.values()))['posterior']=.123
    with pytest.raises(ValueError,match='posterior'):p.summarize(rows)


def test_reject_neutral_nonfinite_and_duplicate_json(tmp_path):
    rows=fixture()
    for r in rows.values():
        if r['task']=='B':r['task']='N'
    with pytest.raises(ValueError,match='named tasks'):p.summarize(rows)
    rows=fixture();next(iter(rows.values()))['posterior']=float('nan')
    with pytest.raises(ValueError,match='posterior'):p.summarize(rows)
    f=tmp_path/'bad.json';f.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError,match='duplicate'):p.load(f)
