import numpy as np
from cross import effects
from selection import idx
def test_order():
    a=np.array([1,0,-1])
    assert idx(a,'cut',1)==0
    assert idx(np.array([-1,0,1]),'cut',0)==2
    assert idx(np.array([-1,0,0]),'max',0)==1
def test_effect():
    a=effects(18,125,166,140)
    assert (a['interaction'],a['diagonal'],a['score'],a['cutoff'])==(-133,122,40.5,81.5)
    assert a['score_B']==107 and a['score_A']==-26 and a['cutoff_B']==148
def test_partition():
    from pathlib import Path
    if not Path(__file__).with_name('openings.json').exists():
        import pytest
        pytest.skip('requires regenerated opening menus')
    import forecast as f
    assert set(f.test).isdisjoint(f.train)
    for m in f.models:
        for arm in 'BN':
            d,s=f.fit(m,arm)
            assert all(f.family(x)!=f.family(m) and s[x]>0 for x in d)
    for g in f.names:
        assert len({tuple(f.D[m,g,k]['actions']) for m in f.models for k in 'ABN'})==1
        assert len({tuple(f.D[m,g,k]['feas']) for m in f.models for k in 'ABN'})==1
