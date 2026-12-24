import numpy as np
import pytest
import heterogeneous as h

def test_exact_matched_source_contrast():
    c=h.make(0,'source',records=h.records(0,4,(3,1)),j=0,g=1)
    other={**c,'j':1}
    assert h.truth(c)==pytest.approx(2/3)
    assert h.truth(other)==pytest.approx(1/3)
    assert h.controls(c)['pooled']==.5
    for name in ['analytic','empirical','pooled','history_only','last_example']:
        assert 0<=h.controls(c)[name]<=1

def test_integrated_reference_and_settled():
    for n in [0,4,6,8,10]:
        for k in range(n+1):
            for p in [0,.2,.5,.8,1]:
                for g in [0,1]:assert h.numeric_reference(p,k,n,g)==pytest.approx(h.posterior(p,(k+1)/(n+2),g),abs=1e-12)
    assert h.posterior(0,1,1)==0
    assert h.posterior(1,0,1)==1

def test_all_technical_parser_and_counts():
    rows=h.panel('technical');assert len(rows)==192
    assert len({h.digest(h.render(c)) for c in rows})==192
    for c in rows:
        if c['kind']=='source':assert h.controls(c)['analytic']==pytest.approx(h.truth(c))
    ids=[{v for f in fs for x in h.labels(f) for v in x} for fs in h.SPLITS.values()]
    assert not ids[0]&ids[1] and not ids[1]&ids[2]

def test_valid_reversal_and_irrelevant():
    c=h.make(100,'source',records=h.records(100,8,(6,2)),j=0,g=1)
    flipped={**c,'records':[{**r,'g':1-r['g']} if r['source']==0 else r for r in c['records']]}
    irrelevant={**c,'records':[{**r,'g':1-r['g']} if r['source']==1 else r for r in c['records']]}
    assert h.truth(flipped)==pytest.approx(1-h.truth(c))
    assert h.truth(irrelevant)==h.truth(c)
    assert h.controls(irrelevant)['analytic']==h.truth(c)
    assert h.controls(irrelevant)['pooled']!=h.controls(c)['pooled']

def test_binding_no_index_shortcut():
    rows=[c for c in h.panel('technical') if c['kind']=='lookup' and c['probe']=='binding']
    for c in rows:
        assert 'earlier case 1?' in h.render(c)[-1]['content']
        assert (c['j']==c['records'][0]['source'])==bool(c['answer'])

def test_independent_source_population_simulation():
    rng=np.random.default_rng(421);n=200000
    r=rng.beta(1,1,n);k=rng.binomial(4,r);s=rng.integers(0,2,n);g=np.where(rng.random(n)<r,s,1-s)
    ix=(k==3)&(g==1)
    assert abs(np.mean(s[ix])-2/3)<.015

def test_signed_action_composition():
    for k in [-.8,0,.8]:
        f0=(1-k)/2; f1=(1+k)/2
        assert (f0+(f1-f0)*2/3)-(f0+(f1-f0)*.5)==pytest.approx(k/6)
        assert 0<=f0+(f1-f0)*2/3<=1
