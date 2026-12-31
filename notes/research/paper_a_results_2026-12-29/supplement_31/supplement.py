import numpy as np
import fac,lex
def vectorize(rs,d,kind='paired'):
 original=fac.lp
 def value(v):
    if not v.get('available',True):return np.nan
    if kind in ('projected','raw','lp'):
        a,b=v[dict(raw='logits',lp='logprobs',projected='projected')[kind]]
        return (a-b)*1e6
    return original(v)
 fac.lp=value
 try:
    if kind in ['positive','negative']:
        d={r['id']:(d[r['id']] if r['pol']==('s' if kind=='positive' else 'f') else dict(logprobs=[0,0])) for r in rs}
    ids,slots,x=fac.assemble(rs,d)
    return ids,slots,x*(2 if kind in ['positive','negative'] else 1)
 finally:fac.lp=original
def full(rs,d,kind='paired'):
 ids,slots,x=vectorize(rs,d,kind)
 groups=None if x.shape[1]==4 else [[i for i,h in enumerate(ids) if slots[h]==[o]] for o in fac.orders]
 b=fac.boot(len(ids),groups)
 out={}
 for o,a in [('pooled',x.mean(1))]+([(v,x[:,j]) for j,v in enumerate(fac.orders)] if x.shape[1]==4 else []):
    effects=fac.decompose(a);effects['twice_E']={k:2*y for k,y in effects['midpoint_minus_random'].items()}
    m=effects['midpoint'];h=effects['directional']
    effects['strict_margin']={k:h[k]-abs(m[k]) for k in m if k.startswith(('aligned/','swapped/'))}
    out[o]=dict(metrics=fac.measure(effects,ids,b),ranking=fac.rank(a),gaps={str(i):(v/1e6).tolist() for i,v in zip(ids,a)} if np.isfinite(a).all() else None)
 return out
def ordinary(rs,d):
 b=[i//2 for i in range(32)];idx={i:i for i in range(32)};gs={}
 for form in ('exact','synonym','description','unrelated'):
    gs[form]=lex.gaps([r for r in rs if r['form']==form],d,idx)
 return dict(by_form={k:lex.byorder(v,b) for k,v in gs.items()},minus_exact={k:lex.contrast(v.mean(1),gs['exact'].mean(1),b) for k,v in gs.items() if k!='exact'})
def skew(rs,d):
 # H high and low are encoded by the occupied frequencies. A synthetic neutral slot is algebraic padding only.
 idx=[r for r in rs if r['rule']==18]
 pad=[dict(r,rule=10,id='pad/'+r['id']) for r in idx]
 ids,slots,x=vectorize(rs+pad,{**{r['id']:d[r['id']] for r in rs},**{r['id']:dict(logprobs=[0,0]) for r in pad}})
 return x
def controls(main,unequal):
 out={};b=fac.boot(32)
 for k,x,y in [('pooled',main.mean(1),unequal.mean(1))]+[(o,main[:,j],unequal[:,j]) for j,o in enumerate(fac.orders)]:
    total=fac.decompose(x)['midpoint_minus_random'];y=y.copy();y[...,1]=x[...,1]
    u=fac.decompose(y);sk=u['midpoint_minus_random']
    out[k]=fac.measure(dict(total=total,skew=sk,residual={n:total[n]-sk[n] for n in total},high=u['forward'],low=u['reverse']),list(range(32)),b)
 return out
