"""Matched comparisons. All classifiers accept strictly above the stated cutoff."""
from functools import lru_cache
import numpy as np
N=10000
SEED=2026122504
@lru_cache(maxsize=10)
def counts(n):
    # Sort games upstream. The same weights apply to every model and arm.
    return np.vstack((np.ones(n), np.random.default_rng(SEED+n).multinomial(n,np.full(n,1/n),N)))
def win(a,b):
    return (a>b).astype(float)+.5*(a==b)
def auc_matrix(s,y,g,n):
    # A[g,h] sums the credit for all wins by positives in g over negatives in h.
    a=np.zeros((n,n))
    for j in np.unique(g[~y]):
        v=np.sort(s[(g==j)&~y])
        a[:,j]=np.bincount(g[y],weights=.5*(v.searchsorted(s[y])+v.searchsorted(s[y],'right')),minlength=n)
    return a
def ratio(p,d):
    return np.divide(p,d,out=np.full(np.shape(d),np.nan),where=d>0)
def cancel(v,a):
    return np.clip(1-ratio(np.abs(v),a),0,1)
def desc(d):
    if not len(d): return {}
    return dict(signed=d.mean(),absolute=np.abs(d).mean(),Cscore=float(cancel(d.sum(),abs(d).sum())))
def boundary(a,b,y,t):
    h=((a>t)==y)&((b>t)!=y)
    r=((a>t)!=y)&((b>t)==y)
    return h,r
def thresholds(a,b,y,ts):
    records=[]
    for t in sorted(set(ts)):
        h,r=boundary(a,b,y,t)
        clear=(abs(a-t)>.5)&(abs(b-t)>.5)
        records.append(dict(cutoff=t,n=len(y),harm=int(h.sum()),repair=int(r.sum()),turnover=(h|r).mean(),
            net=h.mean()-r.mean(),Cdecision=float(cancel(h.sum()-r.sum(),(h|r).sum())),
            tie_switches=int(((h|r)&((a==t)|(b==t))).sum()),harm_clear_half=int((h&clear).sum()),
            repair_clear_half=int((r&clear).sum())))
    return records
def summary(a,b,y,g,t=0.,pairs=None,boot=True):
    assert a.shape==b.shape==y.shape==g.shape and y.dtype==bool
    assert np.isfinite(a).all() and np.isfinite(b).all() and len(a)
    _,g=np.unique(g,return_inverse=True)
    n=g.max()+1
    w=counts(n) if boot else np.ones((1,n))
    def agg(v,gg=g):
        return np.bincount(gg,weights=v,minlength=n)
    h,r=boundary(a,b,y,t)
    d=b-a
    out=dict(n=len(y),games=int(n),harm=int(sum(h)),repair=int(sum(r)),switch_games=len(np.unique(g[h|r])),
        cutoff=t,ties_switched=int(((h|r)&((a==t)|(b==t))).sum()),
        abs_after_half=np.maximum(0,abs(d)-.5).mean(),abs_after_tenth=np.maximum(0,abs(d)-.1).mean(),
        active_games=len(np.unique(g[d!=0])))
    cols=[np.ones(len(a)),d,abs(d),h,r,(a>t)!=y,(b>t)!=y,y,~y,d*y,d*~y]
    m=w@np.column_stack([agg(v) for v in cols])
    pop,s,z,h0,r0,e0,e1,p,f,sp,sf=m.T
    result=dict(signed=s/pop,absolute=z/pop,Cscore=cancel(s,z),error0=e0/pop,error1=e1/pop,
        harm_rate=h0/pop,repair_rate=r0/pop,turnover=(h0+r0)/pop,net=(h0-r0)/pop,Cdecision=cancel(h0-r0,h0+r0))
    if y.any() and not y.all():
        result.update(success=ratio(sp,p),failure=ratio(sf,f),separation=ratio(sp,p)-ratio(sf,f))
        for k,v in enumerate((a,b)):
            mat=auc_matrix(v,y,g,n)
            result['auc'+str(k)]=ratio(((w@mat)*w).sum(axis=1),p*f)
        result['dauc']=result['auc1']-result['auc0']
        if pairs is not None:
            i,j=pairs
            assert np.all(y[i]) and not np.any(y[j]) and np.array_equal(g[i],g[j])
            out['pairs']=len(i)
            den=w@agg(np.ones(len(i)),g[i])
            for k,v in enumerate((a,b)):
                result['rank'+str(k)]=ratio(w@agg(win(v[i],v[j]),g[i]),den)
            result['drank']=result['rank1']-result['rank0']
    for k,v in result.items():
        out[k]=float(v[0])
        if boot:
            q=v[1:][np.isfinite(v[1:])]
            out[k+'_valid']=len(q)
            if len(q):
                out[k+'_lo'],out[k+'_hi']=np.quantile(q,[.025,.975])
    out['score_flag']='undefined' if not z[0] else ('small_0.1nat' if z[0]/pop[0]<.1 else 'reported')
    out['decision_flag']='undefined' if not (h|r).any() else ('sparse' if out['switch_games']<5 or (h|r).mean()<.01 else 'reported')
    return out,result
