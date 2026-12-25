"""Aggregate the anonymized paired games. No model or access to histories required."""
import csv, json
from pathlib import Path
import numpy as np
rows=list(csv.DictReader((Path(__file__).parent/'games.csv').open()))
rng=np.random.default_rng(2026122503)
w=np.zeros((20000,180))
for i in range(6):
    ix=rng.integers(0,30,(len(w),30))
    for j in range(30):w[:,i*30+j]=(ix==j).sum(1)
def estimates(v):
    t=np.array(list(v.values())).T
    means=t.mean(0);q=np.percentile((w@t)/180,[2.5,97.5],axis=0)
    return {k:[means[i],*q[:,i].tolist()] for i,k in enumerate(v)}
models=sorted(set(r['model'] for r in rows))
assert len(rows)==720 and len(models)==4
estimates_by_model = {}
for m in models:
    data=[r for r in rows if r['model']==m]
    assert [(r['visibility'],int(r['depth'])) for r in data]==[(o,d) for o in ['explicit','history_only'] for d in [2,3,4] for _ in range(30)]
    x=lambda k:np.array([int(r[k]) for r in data])
    a,b,n=map(x,['AA','BB','NN'])
    cells=['AA','AB','BA','BB','NN']
    f={p:x(p+'_open_fail') for p in cells}
    d=dict(diagonal=a-b,shown_neutral=a-n,neutral_omission=n-b,
           opening_DB=f['AB']-f['BB'],opening_DA=f['AA']-f['BA'],
           opening_interaction=f['AA']-f['BA']-f['AB']+f['BB'])
    for p in cells:
        d['opening_fail_'+p]=f[p];d['opening_default_'+p]=x(p+'_open_default')
    totals={p:{field:int(x(p+'_open_'+field).sum()) for field in ('fail','default','feas','infeas','feas_acc','infeas_acc','ties')} for p in cells}
    complete={p:int(x(p+'_complete').sum()) for p in ('AB','BA','AA_fallback','BB_fallback')}
    for p in complete:
        assert np.all(x(p+'_lo')<=x(p+'_hi'))
        assert np.all((x(p+'_complete')==0)|(x(p+'_lo')==x(p+'_hi')))
    for s,t in [('lo','hi'),('hi','lo')]:
        ab,ba,af,bf=[x(p+'_'+s) for p in complete]
        upper_ab,upper_ba,upper_af,upper_bf=[x(p+'_'+t) for p in complete]
        for k,v in dict(AA=a,BB=b,NN=n,AB=ab,BA=ba,D_B=ab-b,D_A=a-upper_ba,T_A=a-upper_ab,
             T_B=ba-b,interaction=a-upper_ba-upper_ab+b,AA_fallback=af,BB_fallback=bf,
             shown_saving=a-upper_af,omission_saving=b-upper_bf,fallback_gap=af-upper_bf,
             gap_attenuation=a-b-upper_af+bf).items():d[k+'_'+s]=v
    estimates_by_model[m] = dict(model=m,opening_totals=totals,complete_prefixes=complete,statistics=estimates(d))
    print(json.dumps(estimates_by_model[m], sort_keys=True))
