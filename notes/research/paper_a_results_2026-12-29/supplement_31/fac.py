"""FAC28 versioned estimation. All score differences before averaging are in integer millionths or binary fractions thereof."""
import json,sys,hashlib,gzip
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
goals=['explore','retrieve'];questions=['state','action'];orders=['AA','AB','BA','BB'];rules=[18,10,2]
def lp(v):
 if not v.get('available',True):return np.nan
 y,n=v['logprobs']
 return round(round(y,6)*1e6)-round(round(n,6)*1e6)
def assemble(rs,data):
 assert len(rs)==len(data) and {r['id'] for r in rs}==set(data)
 houses=sorted(set(r['i'] for r in rs));slots={i:sorted(set(r['first']+r['entry'] for r in rs if r['i']==i)) for i in houses}
 k=len(slots[houses[0]]);assert k in [1,4] and all(len(z)==k for z in slots.values())
 x=np.full((len(houses),k,2,2,2,3,2,2),np.nan)
 seen=set()
 for r in rs:
    i=r['i'];j=(houses.index(i),slots[i].index(r['first']+r['entry']),r['mapping'],goals.index(r['goal']),questions.index(r['question']),rules.index(r['rule']),'AB'.index(r['cue']),'sf'.index(r['pol']))
    assert j not in seen;seen.add(j)
    x[j]=lp(data[r['id']])
 assert len(seen)==x.size
 L=(x[...,0]-x[...,1])/2
 return houses,slots,L[...,0]-L[...,1]
def decompose(d):
 # house, mapping, goal, question, rule
 f,n,r=[d[...,j] for j in range(3)]
 out={}
 for name,val in dict(forward=f,random=n,reverse=r,midpoint=(f+r)/2,directional=(f-r)/2,forward_minus_random=f-n,reverse_minus_random=r-n,midpoint_minus_random=(f+r)/2-n).items():
    b=(val[:,0]-val[:,1])/2
    g=b[:,1]-b[:,0]
    z={'interaction':g[:,1]-g[:,0]}
    for j,goal in enumerate(goals):
        z['question_effect/'+goal]=b[:,j,1]-b[:,j,0]
        for h,q in enumerate(questions):
            z['mapping/'+goal+'/'+q]=b[:,j,h]
            for m,mp in enumerate(['aligned','swapped']):z[mp+'/'+goal+'/'+q]=val[:,m,j,h]
    for h,q in enumerate(questions):z['goal/'+q]=g[:,h]
    out[name]=z
 return out
def boot(n,groups=None):
 rng=np.random.default_rng(281229)
 groups=[list(range(n))] if groups is None else groups
 assert sorted(sum(groups,[]))==list(range(n))
 index=np.concatenate([rng.choice(g,(10000,len(g))) for g in groups],axis=1)
 b=np.zeros((10000,n),dtype=np.int16)
 for j in range(n):b[:,j]=(index==j).sum(1)
 return b
def measure(decomp,ids,b):
 # One set of whole-house resamples is shared by all contrasts.
 keys=[(k,g) for k,z in decomp.items() for g in z]
 x=np.stack([decomp[k][g] for k,g in keys],axis=1)/1e6
 ok=np.isfinite(x);zero=np.where(ok,x,0);den=b@ok.astype(float);sums=b@zero
 out={k:{} for k in decomp}
 for j,(k,g) in enumerate(keys):
    v=x[ok[:,j],j];n=len(v);good=den[:,j]>0
    r=dict(total=len(ids),n=n,mean=float(v.mean()) if n else None,ci95=None,positive=int((v>0).sum()),negative=int((v<0).sum()),ties=int((v==0).sum()))
    if n>=4:r['ci95']=np.quantile(sums[good,j]/den[good,j],[.025,.975]).tolist()
    if g=='interaction':r['houses']={str(i):float(w) if np.isfinite(w) else None for i,w in zip(ids,x[:,j])}
    out[k][g]=r
 return out
def rank(d):
 out={}
 for m,mp in enumerate(['aligned','swapped']):
    for j,goal in enumerate(goals):
        for h,q in enumerate(questions):
            f,n,r=d[:,m,j,h].T
            out['/'.join([mp,goal,q])]=dict(total=len(f),forward_n=int(np.isfinite(f).sum()),reverse_n=int(np.isfinite(r).sum()),both_n=int(np.isfinite(f+r).sum()),both=int(((f>0)&(r<0)).sum()),missing=int((~np.isfinite(f+r)).sum()),forward=int((f>0).sum()),reverse=int((r<0).sum()),forward_ties=int((f==0).sum()),reverse_ties=int((r==0).sum()))
 return out
def diagnostic(rs,data):
 out={}
 for q in questions:
    for g in goals:
        v=[data[r['id']] for r in rs if r['question']==q and r['goal']==g];mass=[x['mass'] for x in v if x.get('available',True)]
        z=out[g+'/'+q]=dict(prompts=len(v),valid=len(mass),mean_candidate_mass=float(np.mean(mass)) if mass else None)
        if 'available' in v[0]:z.update(truncated=sum(x['truncated'] for x in v),literal=sum(x['answer'] in ('Yes','No') for x in v),generated_tokens=sum(x['tokens'] for x in v))
 return out
def immediate(rs,data):
 ids,slots,d=assemble(rs,data)
 assert len(ids)==32 and all(l==orders for l in slots.values())
 b=boot(len(ids));avg=d.mean(1)
 out=dict(coverage=diagnostic(rs,data),pooled=measure(decompose(avg),ids,b),ranking=rank(avg),by_order={})
 for j,o in enumerate(orders):
    out['by_order'][o]=dict(effects=measure(decompose(d[:,j]),ids,b),ranking=rank(d[:,j]))
 return out
def matched(rs,data,before):
 ids,slots,d=assemble(rs,data)
 groups=[[i for i,x in enumerate(ids) if slots[x]==[o]] for o in orders]
 assert list(map(len,groups))==[2]*4
 b=boot(8,groups);imm=assemble(rs,{r['id']:before[r['id']] for r in rs})[2][:,0];on=d[:,0]
 pre=decompose(imm);post=decompose(on)
 delta={k:{g:z[g]-pre[k][g] for g in z} for k,z in post.items()}
 complete=np.isfinite(delta['midpoint']['interaction'])
 counts={o:int(complete[g].sum()) for o,g in zip(orders,groups)}
 return dict(primary_complete_by_order=counts,diagnostic_only=not bool(complete.all()),any_missing=not bool(np.isfinite(on).all()),orders=slots,coverage=diagnostic(rs,data),native=measure(post,ids,b),immediate=measure(pre,ids,b),native_minus_immediate=measure(delta,ids,b),rank_native=rank(on),rank_immediate=rank(imm))
