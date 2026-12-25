import numpy as np
from verify import joint,events,per_item,best,rule,sign,score
from decimal import Decimal
def test_direction():
    e=events(np.array([3,3,3,3,-3]),np.array([2,1,-2,5,-4]),1)
    assert [v.sum() for v in e.values()]==[0,1,2,2,2,1]
    assert sign(np.arange(-2,3),1).tolist()==[-1,0,0,0,1]
def test_units():
    r={f'goal|2|H0|{c}|{p}':dict(lp_yes=Decimal(a),lp_no=Decimal(b)) for c in 'AB' for p,a,b in [('s','-1.1','-1'),('f','-0.2','-0.1')]}
    v=score([r],'H0',2)
    assert not v['avg'].any() and v['s'][0,0]==-200000 and v['f'][0,0]==200000
def test_policy():
    rng=np.random.default_rng(43)
    for _ in range(60):
        p,a,c,b=rng.random(4)
        g,o,blind=joint(p,a,c,b)
        wa=p*a+(1-p)*c
        assert np.allclose(g,[p*a-b*wa,p*(1-a)-b*(1-wa)])
        x=rng.integers(-2,3,(12,2))
        gain,t=best(x,g)
        values=np.stack([(x>=i)@g for i in range(-2,4)])
        assert np.isclose(gain,values.mean(axis=1).max()) and np.isclose(gain,(rule(x,t)@g).mean())
        assert np.allclose(values.max(axis=0),per_item(x,g))
        assert o>=blind-1e-10
def test_reversal():
    g,o,blind=joint(.5,.1,.9,.5)
    assert np.allclose(g,[-.2,.2]) and np.isclose(o,.7) and blind==.5
    assert np.allclose(per_item(np.array([[1,0],[0,0],[0,1]]),g),[0,0,.2])
