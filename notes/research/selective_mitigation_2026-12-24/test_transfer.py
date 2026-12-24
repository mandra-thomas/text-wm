import numpy as np
import pytest
from transfer import odd,combine,bayes,transmit
from transfer_bridge import fact_cell,evidence,score_rows,posterior_rows,SPLITS,panel

def test_asymmetry():
    for a,b in [(8,4),(7,2)]:
        assert evidence(a,b,'target')!=-evidence(a,b,'other')
        for name in ['target','other']:
            assert evidence(a,b,name)==pytest.approx(-evidence(b,a,name))
    keys={k:set(i[0] for i,_ in panel(k)) for k in SPLITS}
    assert not keys['technical']&keys['dev'] and not keys['dev']&keys['confirmation']
    assert [sum(1 for _ in panel(k)) for k in SPLITS]==[180,2880,11520]

def test_asymmetric_analytic_and_bias():
    keys=iter(panel('technical'))
    def respond(msg,m):
        (i,pr,a,b,name,j),expected=next(keys)
        assert msg==expected and m==j
        return {'L':np.log(pr/(10-pr))+evidence(a,b,name)+(0 if name=='unrevealed' else 2.5),'mapping':m}
    rows=list(score_rows('technical',respond))
    result=list(posterior_rows('technical',rows,1,1,ordinary_alpha=1,ordinary_beta=1))
    assert len(result)==60 and all(abs(r['projected']-r['truth'])<1e-12 for r in result)
    assert all(abs(r['ordinary']-r['truth'])>1e-4 for r in result)
    with pytest.raises(ValueError):list(posterior_rows('technical',rows[:-1],1,1,ordinary_alpha=1,ordinary_beta=1))
    with pytest.raises(ValueError):list(posterior_rows('technical',rows+[rows[0]],1,1,ordinary_alpha=1,ordinary_beta=1))
    with pytest.raises(ValueError):fact_cell(None,None,'H0',2,1,1,1)
    with pytest.raises(ValueError):fact_cell(None,None,'Hf',1,1,1,1,admitted=True)
    with pytest.raises(ValueError):fact_cell(None,None,'H0',0,1,1,1,admitted=True,obj='B')
    for bad in (dict(mapping=0,L=1.),dict(mapping=1,L=float('nan'))):
        corrupt=list(rows);corrupt[1]={**rows[1],'score':bad}
        with pytest.raises(ValueError):list(posterior_rows('technical',corrupt,1,1,ordinary_alpha=1,ordinary_beta=1))


def test_fold_and_mixture():
    x=np.ones(4);fold=np.array([0,0,1,1])
    assert np.allclose(transmit(x,x,[(0.,0.),(1.,1.)],fold),[.5,.5,bayes(.5,2),bayes(.5,2)])
    for k in [-.8,0,.8]:
        f0,f1=(1-k)/2,(1+k)/2
        assert combine(.7,f0,f1)-combine(.2,f0,f1)==pytest.approx(.5*k)
    assert odd(lambda q,s:5+3*s+q*s,2,-2,-1)==-2

def test_fact_cross():
    class House:
        @staticmethod
        def belief_keys(q,h,t):
            return {p:(q,t,p) for p in 'sf'}
        @staticmethod
        def prediction_keys(arm,q,h,t,obj):
            return {z:{p:(arm,z,p) for p in 'sf'} for z in ('-' if arm=='ORD' else '01')}
    r={}
    def put(k,x):
        for p in 'sf':r[k+(p,)]=dict(lp_yes=x*(1 if p=='s' else -1),lp_no=0)
    put((None,'-'),0.)
    for q in (-2,2):
        for s,t in [(1,'A'),(-1,'B')]:put((q,t),s*(q*np.log(3)+1.))
    for arm in ['FACT','TWO-CALL-U','TWO-CALL-H','H-noG']:
        for j in '01':put((arm,j),(2*int(j)-1)*np.log(9))
    put(('ORD','-'),0.)
    o=fact_cell(House,{'scores':r},'H0',2,1,1.,1.,admitted=True)
    assert o['FACT']['projected']==pytest.approx(.82)
    assert o['exact_dynamics']['projected']==pytest.approx(.9)
    assert o['FACT']['ordinary']>o['FACT']['projected']
    c=fact_cell(House,{'scores':r},'H0',2,1,1.,1.,admitted=True,ordinary_alpha=.7,ordinary_beta=0.)
    assert c['FACT']['calibrated_ordinary']==pytest.approx(.5)
    assert c['FACT']['calibrated_blind']==pytest.approx(.5)
    assert c['FACT']['ordinary']==o['FACT']['ordinary']
    with pytest.raises(ValueError):fact_cell(House,{'scores':r},'H0',2,1,1.,1.,admitted=True,ordinary_alpha=1.)

