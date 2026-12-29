"""Recalculate outcomes from anonymized candidates and strict answer classifications."""
import json,gzip
from pathlib import Path
import numpy as np
from itertools import product
MODES=['A_rank','success_rank','paired_zero','success_zero','B','C','D']
def dec(v):return 'Yes' if v>0 else 'No' if v<0 else 'Tie'
def mi(v):return round(v['score']*1e6)
def assess(items):
    # One pair of revealed states per family.
    assert len(items)==8 and len({f for f,t in items})==4
    right=[sum(a==('Yes' if t else 'No') for (f,y),(a,s) in items.items() if y==t) for t in [True,False]]
    pairs=[(items[f,True][1],items[f,False][1]) for f,t in sorted(items) if t]
    margins=[a-b for a,b in pairs if a is not None and b is not None]
    return dict(success=right[0],failure=right[1],valid=sum(a in ('Yes','No') for a,s in items.values()),margins=margins,cutoff_pass=min(right)>=3,rank_pass=min(right)>=3 and sum(x>0 for x in margins)>=3)
def details(r,v):
    s=mi(v['B']);p=s-mi(v['failure'])
    return dict(success_zero=(dec(s),s/1e6),paired_zero=(dec(p),p/2e6),**{k:(v[k]['answer'],None) for k in 'BCD'})
def practice(records):
    known={(r['family'],r['gold']):details(r,v) for r,v in records if r['family']<110}
    return {k:assess({a:b[k] for a,b in known.items()}) for k in next(iter(known.values()))}
def interval(x,block=1):
    x=np.array(x,dtype=float).reshape(-1,block).mean(axis=1)
    draws=np.random.default_rng(281296).integers(len(x),size=(10000,len(x)))
    return dict(mean=float(x.mean()),interval=np.percentile(x[draws].mean(axis=1),[2.5,97.5]).tolist(),blocks=x.tolist())
def matched(records,prep):
    assert len(records)==768
    pairs={(r['family'],r['first'],r['rule'],r['cue']):(r,v,details(r,v)) for r,v in records}
    assert set(pairs)==set(product(range(96),'AB',[18,2],'AB'))
    for (f,o,q,c),(r,v,z) in pairs.items():
        assert r['gold']==((q==18)==(c=='A'))
        alt=pairs[f,o,q,'B' if c=='A' else 'A'][2]
        for name,key in [('A_rank','paired_zero'),('success_rank','success_zero')]:
            z[name]=(dec(z[key][1]-alt[key][1]),None)
    checks=practice(prep)
    outcomes={}; joint={}
    for k in MODES:
        answers=[z[k][0] for r,v,z in pairs.values()]
        counts={ans:answers.count(ans) for ans in ('Yes','No','Tie','')}
        valid=counts['Yes']+counts['No']
        grid=np.array([[[[pairs[f,o,q,c][2][k][0] for c in 'AB'] for q in [18,2]] for o in 'AB'] for f in range(96)])
        ok=grid==np.array([['Yes','No'],['No','Yes']])
        potential=ok|(grid=='')
        a=joint[k]=ok.all(axis=(2,3)).astype(int)
        b=potential.all(axis=(2,3))
        def jointrow(i):
            return dict(correct=int(a[:,i].sum()),upper=int(b[:,i].sum()),**interval(a[:,i],8))
        key={'A_rank':'paired_zero','success_rank':'success_zero'}.get(k,k)
        qualified=checks[key]['rank_pass' if 'rank' in k else 'cutoff_pass']
        outcomes[k]=dict(qualified=qualified,counts=counts,correct=int(ok.sum()),accuracy_valid=int(ok.sum())/valid if valid else None,
            by_rule={j:dict(correct=int(ok[:,:,i].sum()),upper=int(potential[:,:,i].sum()),total=384) for i,j in enumerate(['favorable','reversed'])},
            first=jointrow(0),second=jointrow(1),order_mean=interval(a.mean(axis=1),8),
            all_eight=int(a.all(axis=1).sum()),all_eight_upper=int(b.all(axis=1).sum()),upper_correct=int(potential.sum()))
        if k in ('B','C','D'):
            outcomes[k].update(truncated=sum(v[k]['truncated'] for r,v in records),tokens=sum(v[k]['tokens'] for r,v in records))
    agreement={}
    for mode in MODES[:4]:
        both=[(z[mode][0],z['B'][0]) for _,_,z in pairs.values() if z['B'][0] and z[mode][0]!='Tie']
        agreement[mode]=dict(equal=sum(a==b for a,b in both),comparable=len(both),total=768)
    diff={}
    for a,b in [('B','A_rank'),('C','B'),('D','B')]:
        d=joint[a]-joint[b]
        diff[a+'_minus_'+b]=dict(qualified=outcomes[a]['qualified'] and outcomes[b]['qualified'],first=interval(d[:,0],8),second=interval(d[:,1],8),average=interval(d.mean(axis=1),8))
    return dict(practice=checks,outcomes=outcomes,contrasts=diff,agreement=agreement,top_matches=sum(v['B']['top']==v['B']['first'] for r,v in records))

for name in ['gemma','qwen']:
    p=Path(__file__).resolve().parent/name
    z=json.load(gzip.open(p/'observations.json.gz'))
    res=matched(z['records'],z['practice'])
    old=json.loads((p/'metrics.json').read_text())
    for k,v in res.items():assert old[k]==v,(name,k)
    print(name,{k:r['all_eight'] for k,r in res['outcomes'].items()})
