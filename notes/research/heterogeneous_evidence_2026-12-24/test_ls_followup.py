"""Planted and independent checks on follow-up methods."""
import itertools
import numpy as np
import pytest
from scipy.special import expit
import ls_followup as ls

def test_visible_parser_uses_rule_and_observation():
    sure='A look into a box never misses an object that is there.'
    noisy='A look into a box misses an object that is there 6 times out of 20, and then reports the box as empty.'
    steps='Your task is to: find the ball.\n> look in box 6\nYou look in box 6. You see nothing in it.'
    obs='\n> look in box 3\nYou look in box 3. You see nothing in it.'
    def parser(rule,report):
        return ls.retain(ls.visible(rule+'\n\nHistory:\n'+steps+report+'\n\nAction: take the ball from box 3'))
    assert parser(noisy,obs) and parser(sure,'')
    assert not parser(sure,obs)
    assert not parser(sure,obs.replace('nothing','a ball'))
    with pytest.raises(ValueError): parser('unrecognized',obs)
    with pytest.raises(KeyError): parser(sure,obs.replace('nothing','a sock'))

def test_two_paths_sum_to_same_gap_but_allocate_differently():
    r={'cal_zero':.02,'raw_zero':.04}
    for base,mul in [('cal',1.),('raw',2.)]:
        for k,v in dict(V_one=.27,U_one=.11,V_v=.41,U_u=.10,U_v=.19,V_u=.25).items():
            r[base+'_'+k]=v*mul
    z=ls.decomp(r)
    np.testing.assert_allclose([z['swap_first']+z['slope_second'],z['slope_first']+z['swap_second']],z['endpoint'])
    np.testing.assert_allclose([z['swap_first'],z['swap_second'],z['interaction_one']],[.15,.22,-.16])

def test_nested_weight_and_saturation():
    x=np.array([1.,3.])
    assert ls.direct_weight(0*x,x) is None
    assert ls.direct_weight(x,-x)==0 and ls.direct_weight(x,2*x)==1
    assert ls.direct_weight(x,.37*x)==pytest.approx(.37)
    np.testing.assert_allclose(ls.exact(np.array([0.,.5,1.]),np.array([1000.,0.,-1000.])),[0,.5,1])
    assert ls.slope(x,expit(.15*x))==pytest.approx(.15)
    assert ls.slope(x,np.zeros(2))==0 and ls.slope(x,np.ones(2))==100

def test_tie_and_local_decisions():
    x=np.array([.65,.7,.9,.1])
    r=np.array([.8,.5,.1,.9])
    y=np.array([1.,.8,.65,.3])
    assert ls.switches(x,r,y,.65)==(1,2,4)
    np.testing.assert_allclose(ls.regret(x,y,.65),[.35,0,0,0])

def test_gates_guard_sign_and_missing_signal():
    n=np.array([[.8,.8,.8,.8]])
    p=np.array([[.6,.6,.6,.6]])
    y=np.array([[.6,.8,.8,.8]])
    h=np.array([['Hn','Hn','Hf','Hs']])
    code=np.arange(4)[None,:]
    threshold,rule=ls.choose_gates(n,p,y,code,np.array([[-1,1,1,1]]),h)
    assert threshold>=.8 and rule.tolist()==[True,False,False,False]
    threshold,rule=ls.choose_gates(n,n,y,code,np.array([[-1,1,1,1]]),h)
    assert threshold==1 and rule.all()

def test_variation_vs_direct_individual_scoring():
    rng=np.random.default_rng(19)
    X=rng.normal(size=(96,2,3,2,2))
    verbs=np.arange(96)%5
    axes=['history','reliability','role','polarity']
    for purge in [False,True]:
        ids=np.hstack([rng.integers(k,k+24,24) for k in (0,24,48,72)])
        vals=ls.variation(('goal','U','signed_open',axes,X),verbs,ids[None,:],purge)
        checks=[]
        for f in range(2):
            tr=ids[ids//48!=f]
            if purge: tr=tr[tr!=48-f]
            te=ids[ids//48==f]
            mean=X[tr].mean(0)
            def loss(pred): return ((X[te]-pred)**2).mean()
            verb=np.stack([X[tr[verbs[tr]==verbs[i]]].mean(0) if np.any(verbs[tr]==verbs[i]) else mean for i in te])
            add=mean.mean(0,keepdims=True)+mean.mean(2,keepdims=True)-mean.mean((0,2),keepdims=True)
            checks.append([loss(mean),loss(mean.mean(1,keepdims=True))-loss(mean),loss(mean)-loss(verb),loss(add)-loss(mean)])
        np.testing.assert_allclose([vals[k][0] for k in ('risk_full','reliability','verb','history*role')],np.mean(checks,axis=0),atol=1e-13)

def test_outer_fold_isolation():
    rng=np.random.default_rng(22)
    d={k:rng.normal(size=(96,40)) for k in ['B','projected','ordinary','e']}
    d.update(p0=expit(d['B']),truth=expit(d['e']),h=np.tile(np.repeat(ls.H,10),(96,1)),
             q=np.tile(np.repeat(np.arange(-2,3),2),(96,4)),code=np.tile(np.repeat(np.arange(4),10),(96,1)))
    d['keep']=d['code']<2
    tr=np.arange(48)
    te=tr+48
    p=ls.predict(d,tr,te)
    d['truth'][te]=0
    d['e'][te]=1000
    d['h'][te]='Hf'
    p2=ls.predict(d,tr,te)
    for k,z in p[0].items(): np.testing.assert_equal(z,p2[0][k])
