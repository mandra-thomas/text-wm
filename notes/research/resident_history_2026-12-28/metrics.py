"""Whole-family summaries. All comparisons pair within the family before resampling."""
import numpy as np
from collections import defaultdict,Counter
from statistics import fmean,stdev
import gzip,sys,json,math
from functools import lru_cache
from pathlib import Path

@lru_cache(None)
def draws(n):
    ids=np.random.default_rng(281410).integers(0,n,(10000,n))
    return np.array([(ids==i).sum(1) for i in range(n)]).T/n
def ci(xs):
    x=list(xs)
    if not x:return None
    y=np.einsum('ij,j->i',draws(len(x)),np.array(x,dtype=float))
    return dict(mean=fmean(x),interval=np.percentile(y,[2.5,97.5]).tolist(),n=len(x))
def table(rows):
    cols=set().union(*(x.keys() for x in rows))
    return {k:ci([r[k] for r in rows if r.get(k) is not None]) for k in sorted(cols)}
def meanrow(rows):
    d={}
    for k in set().union(*(x.keys() for x in rows)):
        vals=[x[k] for x in rows if x.get(k) is not None]
        d[k]=fmean(vals) if vals else None
    return d
def groups(rows,key):
    d=defaultdict(list)
    for r in rows:d[key(r)].append(r)
    return d
def byfamily(rows):
    return table([meanrow([v for _,v in g]) for g in groups(rows,lambda a:a[0]).values()])
def load(stage,path,snap):
    data=json.loads(Path(path).read_bytes())
    rows=list(map(json.loads,gzip.open(Path(snap)/(stage+'.jsonl.gz'))))
    assert len(rows)==len(data)==len({r['id'] for r in rows}) and all(r['id'] in data for r in rows)
    for r in rows:
        v=data[r['id']]
        if r['mode']=='score':
            assert abs(v['logits'][0]-v['logits'][1]-v['s'])<1e-6
            r.update(s=v['s'],mass=v['mass'])
        else:r.update(answer=v['answer'],status=v['status'],length=v['generated'])
    return rows
def quality(rows):
    out={}
    for mode,g in groups(rows,lambda r:r['mode']).items():
        d=out[mode]=dict(n=len(g))
        if mode=='score':
            m=[r['mass'] for r in g]
            d.update(mean_mass=fmean(m),min_mass=min(m),below_half=sum(x<.5 for x in m))
        else:d.update(status=Counter(r['status'] for r in g),mean_tokens=fmean(r['length'] for r in g),max_tokens=max(r['length'] for r in g))
    return out
def utility(a,p,y=None):
    take=a is not None and a>0
    val=p if take else .5
    d=dict(attempt=int(take),tie=int(a==0),unresolved=int(a is None),payoff=val,optimal=max(.5,p),
        regret=max(.5,p)-val,lower=val if a is not None else min(p,.5),upper=val if a is not None else max(p,.5),
        correct=None if p==.5 else int(a is not None and take==(p>.5)))
    if y is not None:
        d.update(realized=y if take else .5,realized_optimal=y if p>.5 else .5,realized_full=max(.5,y),realized_blind_try=y)
    return d
def contrast(a,b,sign):
    v=dict(match=a,other=b,missing=int(a is None or b is None))
    delta=None if v['missing'] else a-b
    v.update(gap=delta,tie=int(delta==0))
    if sign:v.update(rank=int(delta is not None and sign*delta>0),inversion=int(delta is not None and sign*delta<0))
    return v
def dump(x):print(json.dumps(x,sort_keys=True,allow_nan=False))
