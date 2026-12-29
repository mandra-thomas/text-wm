"""Recompute the policy estimates and paired bootstrap intervals from per-scene scores."""
from pathlib import Path
import json, gzip, functools
import numpy as np
@functools.lru_cache(None)
def boot(n):
 return np.random.default_rng(281230).integers(n,size=(10000,n))
@functools.lru_cache(None)
def weights(n):
 b=boot(n)
 return np.stack([(b==i).sum(1) for i in range(n)],1).astype(float)
def vector(vals):
 keys=list(vals);x=np.array([vals[k] for k in keys]).T;ok=np.isfinite(x);b=weights(len(x))
 den=np.einsum('ij,jk->ik',b,ok.astype(float));num=np.einsum('ij,jk->ik',b,np.where(ok,x,0.))
 out={}
 for j,k in enumerate(keys):
    v=x[ok[:,j],j];g=den[:,j]>0
    out[k]=dict(total=len(x),n=len(v),mean=float(v.mean()) if len(v) else None,ci95=np.quantile(num[g,j]/den[g,j],[.025,.975]).tolist() if len(v)>=4 else None)
 return out
def summarize(vals):
 # Shared scene draws preserve denominators even for conditional recovery.
 out=vector(vals)
 miss=1-vals['correct'];num=vals['recovered_mass']
 if np.nansum(miss)>1e-9:
    idx=boot(len(miss));a=np.nansum(num[idx],axis=1);b=np.nansum(miss[idx],axis=1)
    out['conditional_recovery']=dict(mean=float(np.clip(np.nansum(num)/np.nansum(miss),0,1)),ci95=np.quantile(np.clip(a[b>1e-9]/b[b>1e-9],0,1),[.025,.975]).tolist())
 else:out['conditional_recovery']=None
 return out
def compare(g,h):
 return vector({k:g[k]-h[k] for k in ['correct','commands','possession','observe2_possession','rejected','base_return'] if k in g and k in h})
for model in ['gemma','qwen']:
    path=Path(__file__).resolve().parent/model
    original=json.loads((path/'metrics.json').read_text())
    scenes=json.load(gzip.open(path/'pilot-scenes.json.gz'))
    for panel,results in original.items():
        scores={}
        for policy,expected in results['policies'].items():
            a=scenes[panel+'/'+policy]
            scores[policy]={k:np.array([r[k] for r in a],float) for k in a[0]}
            assert expected==summarize(scores[policy]),(model,panel,policy)
        for comparison,expected in results['paired'].items():
            f,g=comparison.split(' minus ')
            assert expected==compare(scores[f],scores[g]),(model,panel,comparison)
    print(model,len(original),'panels verified')
