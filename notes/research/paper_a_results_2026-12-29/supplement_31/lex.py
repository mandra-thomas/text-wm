"""Offline analysis of verified house forecasts. All score algebra through contrasts is exact in millionths and dyadic fractions."""
from pathlib import Path
import json,gzip,sys,numpy as np,hashlib
base=Path(__file__).resolve().parent
arms=['state','action','reply','feasible']; forms=['exact','synonym','description']
def lp(v):
 if v.get('available',True):
    y,n=v['logprobs']
    return round(round(y,6)*1e6)-round(round(n,6)*1e6)
 return np.nan
def summarize(x,blocks):
 x=np.asarray(x,dtype=float);good=np.isfinite(x)
 o=dict(n=int(good.sum()),planned=len(x),mean=None,ci95=None)
 if not good.any():return o
 o['mean']=float(x[good].mean())
 if len(set(blocks))<4 or len(set(np.array(blocks)[good]))<4:return o
 b,idx=np.unique(blocks,return_inverse=True)
 sums=np.bincount(idx,weights=np.where(good,x,0));ns=np.bincount(idx,weights=good)
 pick=np.random.default_rng(281203).integers(len(b),size=(5000,len(b)))
 num=sums[pick].sum(1);den=ns[pick].sum(1)
 o['ci95']=np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist()
 return o
def moments(g):
 f,n,r=g.T
 return dict(forward=f,random=n,reverse=r,midpoint=(f+r)/2,directional=(f-r)/2,forward_minus_random=f-n,reverse_minus_random=r-n,midpoint_minus_random=(f+r)/2-n)
def correct(g):
 f,n,r=g.T
 return np.where(np.isfinite(f+r),((f>0)&(r<0)).astype(float),np.nan)
def counts(g):
 c=correct(g);f,n,r=g.T
 return dict(total=len(g),joint=int(np.nansum(c)),missing=int(np.isnan(c).sum()),forward_correct=int((f>0).sum()),reverse_correct=int((r<0).sum()),forward_tie=int((f==0).sum()),reverse_tie=int((r==0).sum()),upper_joint=int(np.nansum(c)+np.isnan(c).sum()))
def describe(g,blocks,rank=True):
 out={k:summarize(x,blocks) for k,x in moments(g).items()}
 if rank:out['ranking']=counts(g)
 return out
def contrast(a,b,blocks,rank=True):
 out=describe(a-b,blocks,False)
 if rank:
    x=correct(a);y=correct(b)
    out['paired_ranking']=dict(only_first=int(((x==1)&(y==0)).sum()),only_second=int(((x==0)&(y==1)).sum()),both=int(((x==1)&(y==1)).sum()),neither=int(((x==0)&(y==0)).sum()),difference=summarize(x-y,blocks))
 return out
def gaps(rs,data,idx,visible=False):
 # order x rule x cue x polarity
 x=np.full((len(idx),2,3,2,2),np.nan)
 assert len(rs)==x.size
 cells=set()
 for r in rs:
    k=(idx[r['i']],'AB'.index(r['first']),[18,10,2].index(r['rule']),'AB'.index(r['cue']),'sf'.index(r['pol']))
    assert k not in cells
    cells.add(k);v=data[r['id']]
    x[k]={'Yes':1,'No':-1,'':np.nan}[v['answer']] if visible else lp(v)
 paired=(x[...,0]-x[...,1])/2
 return (paired[...,0]-paired[...,1])/(1 if visible else 1e6)
def byorder(g,b):
 return {k:describe(z,b) for k,z in [('pooled',g.mean(1)),('A_first',g[:,0]),('B_first',g[:,1])]}
def direct(rs,data,visible=False):
 ids=sorted(set(r['i'] for r in rs));idx={i:j for j,i in enumerate(ids)};b=[i//4 for i in ids]
 gs={a:gaps([r for r in rs if r['arm']==a],data,idx,visible) for a in arms}
 out={a:byorder(g,b) for a,g in gs.items()}
 out['minus_state']={a:contrast(gs[a].mean(1),gs['state'].mean(1),b) for a in arms[1:]}
 out['items']=ids
 return out,{a:g.mean(1) for a,g in gs.items()},b
def lexical(rs,data):
 out={};idx={i:i for i in range(32)};b=[i//2 for i in idx]
 for a in ['ordinary','card']:
    panel={};levels={};out[a]=panel
    for f in forms:
        w=[r for r in rs if r['arm']==a and r['form']==f];p=panel[f]={}
        if a=='ordinary':
            z=gaps(w,data,idx);p['ordinary']=byorder(z,b);levels[f]=z.mean(1)
        else:
            raw={}
            for m in (0,1):
                side=[]
                for e in 'AB':
                    z=gaps([r for r in w if r['mapping']==m and r['entry']==e],data,idx)
                    side.append(z)
                    p[str(m)+'_'+e]=byorder(z,b)
                raw[m]=np.mean(side,axis=0)
                p['swapped' if m else 'aligned']=byorder(raw[m],b)
            levels[f]=((raw[0]-raw[1])/2).mean(1)
            p['mapping_component']=describe(levels[f],b,False)
        pr=[r for r in rs if r['arm']==a+'_probe' and r['form']==f]
        p['recognition']={}
        for truth in (True,False):
            vals=np.asarray([lp(data[r['id']]) for r in pr if r['truth']==truth])
            assert len(vals)==(384 if a=='ordinary' else 1536)
            p['recognition'][str(truth)]=dict(total=len(vals),correct=int((vals*(1 if truth else -1)>0).sum()),ties=int((vals==0).sum()))
        pairs={}
        for r in pr:
            v=lp(data[r['id']])*(1 if r['truth'] else -1)>0
            pairs.setdefault(r['id'].rsplit('/',1)[0],[]).append(bool(v))
        assert all(len(z)==2 for z in pairs.values())
        p['recognition']['both']=dict(total=len(pairs),correct=sum(all(z) for z in pairs.values()))
        p['recognition']['by_context']={}
        for law in (18,10,2):
            for first in 'AB':
                group=[r for r in pr if r['rule']==law and r['first']==first]
                keys={r['id'].rsplit('/',1)[0] for r in group}
                p['recognition']['by_context'][str(law)+first]=dict(pairs=len(keys),both=sum(all(pairs[k]) for k in keys))
    panel['minus_exact']={f:contrast(levels[f],levels['exact'],b,a=='ordinary') for f in forms[1:]}
 return out
def analyze(rs,data,st):
 assert {r['id'] for r in rs}==set(data) and len(data)==len(rs)
 if st=='L':return lexical(rs,data)
 out,_,_=direct(rs,data)
 if st!='D':
    out['literal_answer_diagnostic']=direct(rs,data,True)[0]
    out['coverage']={a:dict(total=len(v),scored=sum(x['available'] for x in v),truncated=sum(x['truncated'] for x in v),literal=sum(bool(x['answer']) for x in v),tokens=sum(x['tokens'] for x in v)) for a in arms for v in [[data[r['id']] for r in rs if r['arm']==a]]}
 return out
def coverage(rs,data):
 out={}
 from collections import defaultdict
 groups=defaultdict(list)
 for r in rs:groups[r['arm']+'/'+r.get('form','all')+'/'+r['pol']].append(r)
 for label,group in groups.items():
    vs=[data[r['id']] for r in group]
    mass=[x['mass'] for x in vs if x.get('available',True)]
    d=out[label]=dict(total=len(group),available=len(mass),candidate_mass_mean=float(np.mean(mass)) if mass else None,candidate_mass_median=float(np.median(mass)) if mass else None)
    if '_probe' in label:continue
    for law in [18,2]:
        for cue in 'AB':
            cell=[r for r in group if r['rule']==law and r['cue']==cue]
            if not cell:continue
            yes=((law==18)==(cue=='A'))==(cell[0]['pol']=='s')
            scores=[lp(data[r['id']])*(1 if yes else -1) for r in cell]
            diag=dict(total=len(cell),correct=sum(int(x>0) for x in scores),tie=sum(int(x==0) for x in scores),missing=sum(int(np.isnan(x)) for x in scores))
            if cell[0]['mode']=='on':
                diag['literal_correct']=sum(data[r['id']]['answer']==('Yes' if yes else 'No') for r in cell)
            d[str(law)+cue]=diag
 return out
