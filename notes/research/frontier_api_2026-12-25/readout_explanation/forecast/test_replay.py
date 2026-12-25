"""Numerical, leakage and prospective join checks. No live inference."""
import argparse, itertools, json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import replay as r

def numerical():
    p=np.array([0,.1,.5,.75,1]);c=np.array([.15,.5,.5,.65,.85]);q=np.arange(1,6)/6
    model=r.losses(q,p,c);other=r.losses(1-q,p,c)
    for a in (0,1):
        np.testing.assert_allclose(model['regret_mse'][:,a],(r.regret(p,c,q)-r.regret(p,c,a))**2)
    for y in itertools.product([-1,0,1],repeat=5):
        options=list(itertools.product(*[(0,1) if j==-1 else (j,) for j in y]))
        for metric in model:
            d=model[metric]-other[metric];v=r.endpoints(d,np.array(y)).mean(axis=0)
            direct=[d[np.arange(5),list(o)].mean() for o in options]
            np.testing.assert_allclose(v,[min(direct),max(direct)],atol=1e-13)
    assert r.auc(np.array([.4,.4,.8]),np.array([1,0,1]))==.75
    assert r.auc(np.array([1.]),np.array([1])) is None
    np.testing.assert_allclose(r.regret(p,c,np.where(p>c,1.,0.)),0,atol=1e-15)

def leakage(sets,lex):
    for key,rows in sets:
        ids=np.array([x['f'] for x in rows])
        for mode in ['verb','family']:
            for tr,te in r.splits(ids,lex,mode):
                assert tr.any() and te.any() and not (tr&te).any()
                for f,g in itertools.product(set(ids[te]),set(ids[tr])):
                    assert not lex[f][0]&lex[g][0] and (mode=='family' or lex[f][1]!=lex[g][1])
        if key[-1]=='none' or key[3]!='core8':continue
        for row in rows:row['channel']=key[-1]
        forecasts=r.fit(rows,lex,'family')[4]
        test_id=rows[0]['f'];held=ids==test_id
        perturbed=[dict(x,y=1-int(x['y']==1)) if x['f']==test_id or lex[x['f']][0]&lex[test_id][0] else x for x in rows]
        other=r.fit(perturbed,lex,'family')[4]
        for k in forecasts:np.testing.assert_allclose(forecasts[k][held],other[k][held],atol=1e-14)
        if key[-1]=='binary':
            np.testing.assert_allclose(forecasts['route'],forecasts['within'],atol=1e-13)

def future_price(base):
    # Override only coded outcomes in memory. Verify control exclusions, midpoint
    # linkage, training support, and a changed reused anchor that must fail closed.
    import panels,analyze,threshold_design as d,threshold_analysis as a
    m=d.MODELS[0];h=base/'reliability_interventions/live'/m/'low'
    pref='hetero_decision_fixed8'
    obj=json.loads((h/'hetero_decision_core8.observations.json').read_bytes())
    rows=analyze.templates(pref)
    predictions=json.loads((h/'hetero_prediction_fixed8.observations.json').read_bytes())['panels']['hetero_prediction_fixed8']
    obj['panels'][pref]=[int(i%2) for i in range(528)]
    mp={(int(x['family'].split('-')[-1]),100*r.F(*x['posterior']),x['level'],x['cue'],x['hist'],x['treatment']):i
        for i,x in enumerate(rows)}
    idx=[mp[g[:-1]] for g in d.design() if g[-1]==50]
    src=json.loads((base/'variable_thresholds/live'/(m+'.observations.json')).read_bytes())
    src.update(grid=[0,1]*44,anchors=[obj['panels'][pref][i] for i in idx],
               predictions=[predictions[i] for i in idx if rows[i]['treatment'] in d.ARM])
    files={}
    def fake(root,prefix,o,s):
        for suf,data in [('observations',o),('summary',s)]:
            files[root/(prefix+'.'+suf+'.json')]=panels.canonical(data).encode()
    fake(h,pref,obj,analyze.replay(obj))
    original=Path.read_bytes;exists=Path.exists
    def load():
        fake(base/'variable_thresholds/live',m,src,a.summary(src))
        with patch.object(Path,'exists',lambda p:p in files or exists(p)),patch.object(Path,'read_bytes',lambda p:files[p] if p in files else original(p)):
            return r.read(base)
    sets,lex,_=load()
    key,main=next((k,rows) for k,rows in sets if k[0]==m and k[3]=='price')
    assert len(main)==80 and key[-1]=='binary' and len({x['f'] for x in main})==4
    for row in main:row['channel']=key[-1]
    result=r.fit(main,lex,'family')
    assert sorted(v['training_families'] for v in result[-1].values())==[1,1,2,2]
    assert all(v['support']==0 for v in result[-1].values())
    np.testing.assert_allclose(result[4]['route'],result[4]['within'],atol=1e-13)
    assert r.stats(result)[0][0]['ties']==8
    src['anchors'][0]^=1
    try:load()
    except ValueError as ex:assert 'price linkage mismatch' in str(ex)
    else:raise AssertionError('reused changed anchor accepted')

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--release',type=Path,default=r.HERE.parent)
    base=args.parse_args().release.resolve()
    numerical();sets,lex,_=r.read(base);leakage(sets,lex);future_price(base)
    print('PASS loss identities, 243 missingness patterns, lexical purges, outcome perturbations, synthetic price linkage and corrupt anchor rejection')
