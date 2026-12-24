import numpy as np
import pytest
from paperb_reuse import (groups,support,decision,shape,match,nested,estimate_weight,
                          history_ids,visible_mean)

def test_support_neutral_not_named():
    rows=[dict(hist=[k]) for k in range(3)]
    p=np.array([[.12,.08,.08],[.21,.08,.08],[.11,.079,.079]])
    s=support(rows,p)
    assert s['aligned_exact']['varying_n']==2
    assert s['other_exact']['varying_n']==0
    np.testing.assert_array_equal(groups(rows,p)[3]['coarse'],[4,4,3])
    with pytest.raises(ValueError):
        support(rows,p*0)

def test_history_duplicates():
    h,f=history_ids([dict(hist=[['look',1]],kind=k) for k in ['take','look']])
    assert h[0]==h[1] and f[0]==f[1]

def test_shape():
    e=np.array([.25,.50,.60,.80])
    g=np.array([0,0,1,1])
    w=np.array([2,1,1,3])
    truth=np.average((e-np.array([1/3,1/3,.75,.75]))**2,weights=w)
    gain,slope=shape(np.array([e,e+[4,4,1,1],-e,0*e]),e,g,w)
    np.testing.assert_allclose(gain,[truth,truth,-3*truth,0],atol=1e-12)
    np.testing.assert_allclose(slope,[1,1,-1,0],atol=1e-12)
    assert np.isfinite(shape(e[None,:],e,g,np.array([0,0,1,3]))[0]).all()

def test_visible_backoff():
    u=np.array([[1.,2.,7.,8.,9.]])
    m=visible_mean(u,np.array([[0.,0.,-8.,0.,0.]]),np.array([1,1,1,2,3]),np.array([1,1,0,1,0]))
    np.testing.assert_allclose(m,[[1.5,1.5,1.5,8.,11/3]])

def test_no_leakage():
    rng=np.random.default_rng(500)
    u=rng.normal(size=(4,100))
    b=rng.normal(size=u.shape)
    length=rng.integers(6,size=100)
    fold=np.arange(100)%5
    e=rng.random(100)
    m,v,lam=nested(u,b,e,length,fold)
    upd=u.copy()
    upd[:,fold==1]+=700
    e[fold==1]-=300
    ma,va,la=nested(upd,b,e,length,fold)
    np.testing.assert_allclose(lam[:,1],la[:,1])
    np.testing.assert_allclose(m[:,fold==1],ma[:,fold==1])
    np.testing.assert_allclose((va-v)[:,fold==1],np.repeat(700*lam[:,1,None],20,axis=1))
    r=match(u,b,fold,np.ones(100))
    ra=match(upd,b,fold,np.ones(100))
    np.testing.assert_allclose(r[:,fold==1],ra[:,fold==1])

def test_weight_and_zero_denominator():
    u=np.array([[1.,2.],[0.,0.],[-1.,-2.],[.1,.2]])
    np.testing.assert_allclose(estimate_weight(u,np.zeros_like(u),np.array([.25,.50]),np.ones(2)),
                               [.25,np.nan,0.,1.],equal_nan=True)
    with pytest.raises(ValueError):
        match(u,u,np.array([0,1]),np.ones(2))

def test_decision_strict_ties():
    v=decision(np.array([[.65,.90,.9,.1]]),np.array([[.8,.3,.2,.95]]),np.array([.95,.65,.2,.1]),.65)
    assert v['harm'][0]==.5 and v['benefit'][0]==.25
    assert v['regret'][0]==pytest.approx((.30+.45)/4)

def test_roundoff_ties_in_utility_only():
    for c in (.70,.80):
        up,down=np.nextafter(c,1.),np.nextafter(c,0.)
        # A reversed decision on an analytic utility tie cannot create gain or loss.
        tied=decision(np.array([[up,c]]),np.array([[c,up]]),np.array([down,up]),c)
        assert all(v[0]==0 for v in tied.values())
        # A one-ulp change in the prediction still toggles the strict action.
        distinct=decision(np.array([[up,c]]),np.array([[c,up]]),np.array([c+2e-12,c+2e-12]),c)
        assert distinct['harm'][0]==distinct['benefit'][0]==.5
        assert distinct['regret'][0]==(c+2e-12-c)/2
