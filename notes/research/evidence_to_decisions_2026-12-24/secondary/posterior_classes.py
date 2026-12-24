"""Equal-posterior-class aggregation of the existing EPROC paired contrast export."""
from fractions import Fraction
from itertools import product,combinations
import json
import numpy as np
from scipy.stats import t

PRIORS=(10,25,50,75,90);LEVELS=(-2,-1,0,1,2)
def posterior(cell):
    p,k=cell
    if p not in PRIORS or k not in LEVELS:raise ValueError('unknown design cell')
    odds=Fraction(p,100-p)*Fraction(3)**k
    return odds/(1+odds)
CELLS=list(product(PRIORS,LEVELS))
PATHS={tuple((a,b)) for a,b in combinations(CELLS,2) if posterior(a)==posterior(b)}
def stats(x):
    x=np.asarray(x,float);f=x.mean(axis=1);n=len(f)
    if n<2:raise ValueError('at least two families')
    mean=float(f.mean());width=float(t.ppf(.975,n-1)*f.std(ddof=1)/np.sqrt(n))
    return {'mean':mean,'pointwise_interval':[mean-width,mean+width],'families':n,'family_values':f.tolist()}
def summarize(rows):
    tasks=sorted({r['task'] for r in rows.values()});out={}
    if tasks!=['A','B']:raise ValueError('exact named tasks A/B required')
    shape=None
    for task in tasks:
        grouped={};seen=set()
        for row in rows.values():
            if row['task']!=task:continue
            a,b=map(tuple,row['paths']);key=(a,b)
            if key not in PATHS or key in seen:raise ValueError('invalid or duplicate path')
            seen.add(key);truth=posterior(a)
            if not isinstance(row['posterior'],(int,float)) or not np.isfinite(row['posterior']) or abs(float(truth)-row['posterior'])>1e-14:raise ValueError('posterior mismatch')
            delta=np.asarray(row['item_delta'],float)
            if delta.ndim!=2 or delta.shape[1]!=5 or not np.isfinite(delta).all():raise ValueError('family/mapping values required')
            if shape is None:shape=delta.shape
            if delta.shape!=shape:raise ValueError('family count mismatch')
            grouped.setdefault(truth,[]).append(delta)
        if seen!=PATHS:raise ValueError('incomplete paired panel')
        cls={};signed=[];absolute=[];all_pairs=[]
        for q,values in sorted(grouped.items()):
            x=np.stack(values);signed.append(x.mean(axis=0));absolute.append(abs(x).mean(axis=0));all_pairs.extend(values)
            cls[str(q)]={'paths':len(values),'signed':stats(signed[-1]),'absolute':stats(absolute[-1])}
        out[task]={'classes':cls,'equal_class_signed':stats(np.mean(signed,axis=0)),'equal_class_absolute':stats(np.mean(absolute,axis=0)),'equal_pair_signed':stats(np.mean(all_pairs,axis=0)),'equal_pair_absolute':stats(np.mean(abs(np.stack(all_pairs)),axis=0))}
    return {'status':'descriptive class-balanced extension; original paired analyses unchanged','independent_unit':'family, conditional on the shared templates; classes are repeated contrasts','tasks':out}
def load(path):
    def unique(items):
        d=dict(items)
        if len(d)!=len(items):raise ValueError('duplicate JSON keys')
        return d
    return json.loads(open(path).read(),object_pairs_hook=unique,parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('pairs_json');p.add_argument('output');a=p.parse_args()
    with open(a.output,'x') as f:json.dump(summarize(load(a.pairs_json)),f,indent=2,allow_nan=False)
