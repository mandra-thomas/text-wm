"""Analyze the public score projection by family. No text generation or network."""
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction

import numpy as np

NEG, POS = -math.inf, math.inf
UNKNOWN = (NEG, POS)
def diff(a,b): return (a[0]-b[1],a[1]-b[0])
def avg(a,b): return ((a[0]+b[0])/2,(a[1]+b[1])/2)
def clean(x): return x if np.isfinite(x) else ("-inf" if x<0 else "+inf")

def stats(intervals, weights):
    v=np.array(intervals)
    # Selecting rows (rather than multiplying weights) keeps zero weights off infinities.
    means=v[weights].mean(axis=1)
    return dict(n=len(v),mean=[clean(x) for x in v.mean(axis=0)],
                outer95=[clean(np.sort(means[:,0])[124]),clean(np.sort(means[:,1])[4875])])

def score_rows(rows):
    by=defaultdict(dict)
    for r in rows:
        key=(r['family'],r['section'],r['treatment'],r['hist'],r['level'],r['cue'],
             tuple(r['prior']),tuple(r['posterior']))
        pol=r['readout']
        if pol in by[key]:raise ValueError('Duplicate polarity')
        by[key][pol]=r['odds']
    out={}
    for k,p in by.items():
        if set(p)!={'s','f'}:raise ValueError('Incomplete paired roster')
        out[k]=UNKNOWN if None in p.values() else ((p['s']-p['f'])/2,)*2
    return out

def value(p,action):
    v=[.5+(float(p)-.5)*x for x in action]
    return (min(v),max(v))

def analyze(rows):
    scores=score_rows(rows); families=sorted({k[0] for k in scores})
    unit=defaultdict(dict)
    def add(k,f,x):
        if f in unit[k]:raise ValueError('Duplicate contrast')
        unit[k][f]=x
    pairs=defaultdict(dict)
    for (f,sec,t,h,q,c,prior,post),v in scores.items():
        pairs[f,sec,t,h,q,prior][c]=(v,Fraction(*post))
    for (f,sec,t,h,q,prior),partners in pairs.items():
        if set(partners)!={'A','B'}:continue
        a,b=partners['A'][0],partners['B'][0]
        key=(sec,t,h,str(q),str(Fraction(*prior)))
        add((*key,'gap'),f,diff(a,b))
        if q==0:
            gap=diff(a,b)
            add((*key,'absolute_gap'),f,(0 if gap[0]<=0<=gap[1] else min(abs(x) for x in gap),max(abs(x) for x in gap)))
        if Fraction(*prior)==Fraction(1,2) and h in ('H0','Hs','Hf'):
            vals=[];oracles=[]
            for cue in ('A','B'):
                s,p=partners[cue]
                vals.append(value(p,(int(s[0]>0),int(s[1]>0))))
                oracles.append(max(.5,float(p)))
            w=.5 if h=='H0' else (.5+.2*q if h=='Hs' else .5-.2*q)
            v=tuple(w*vals[0][i]+(1-w)*vals[1][i] for i in (0,1));add((*key,'payoff'),f,v);add((*key,'oracle_loss'),f,diff((w*oracles[0]+(1-w)*oracles[1],)*2,v))
    for sec,t,h,q,p,out in list(unit):
        if q!='2' or out!='gap':continue
        plus=unit[sec,t,h,q,p,out];minus=unit.get((sec,t,h,'-2',p,out),{})
        for f in plus.keys() & minus.keys():
            a,b=plus[f],minus[f]
            vals={'B':avg(a,b),'R':avg(a,(-b[1],-b[0])),
                  'M':(min(a[0],-b[1]),min(a[1],-b[0]))}
            vals['strict_both']=(int(vals['M'][0]>0),int(vals['M'][1]>0))
            for prefix,gap,sign in [('favorable',a,1),('reversed',b,-1)]:
                lo,hi=gap if sign==1 else (-gap[1],-gap[0])
                vals[prefix+'_wrong']=(int(hi<0),int(lo<0))
                vals[prefix+'_tie']=(int(lo==hi==0),int(lo<=0<=hi))
                vals[prefix+'_unidentified']=(int(lo!=hi and lo<=0<=hi),)*2
            for name,v in vals.items():add((sec,t,h,'both',p,name),f,v)
    # Matched route contrasts retain distinct priors and do not mix posterior targets.
    routes=defaultdict(dict)
    for (f,sec,t,h,q,c,prior,post),s in scores.items():
        routes[sec,t,h,post][q,c,prior,f]=s
    for (sec,t,h,post),rs in routes.items():
        variants=sorted({k[:3] for k in rs})
        for a,b in itertools.combinations(variants,2):
            for f in families:
                if (*a,f) in rs and (*b,f) in rs:
                    key=(sec,t,h,str(Fraction(*post)),str((a,b)),'fixed_posterior_diff')
                    add(key,f,diff(rs[*a,f],rs[*b,f]))
    for key,vs in list(unit.items()):
        sec,t,h,law,p,name=key
        if t not in ('table','posterior','both','repeat','sham'):continue
        refs=['original']+(['sham'] if t!='sham' else [])+(['table','posterior'] if t=='both' else [])
        if t=='both':
            for f in vs:
                parts=[unit.get((sec,a,h,law,p,name),{}).get(f) for a in ('table','posterior','sham')]
                if all(x is not None for x in parts):
                    add((sec,'factorial interaction',h,law,p,name),f,diff(diff(vs[f],parts[0]),diff(parts[1],parts[2])))
        for ref in refs:
            base=unit.get((sec,ref,h,law,p,name),{})
            for f in vs.keys() & base.keys():
                add((sec,t+' minus '+ref,h,law,p,name),f,diff(vs[f],base[f]))
    rng=np.random.default_rng(25122026)
    ix=rng.integers(0,len(families),size=(5000,len(families)))
    report={}
    for k,v in sorted(unit.items()):
        if set(v)!=set(families):raise ValueError('Contrast denominator differs from complete family roster')
        report['|'.join(k)]=stats([v[f] for f in families],ix)
    return dict(families=len(families),scheduled=len(rows),exact=sum(r['odds'] is not None for r in rows),
                family_order=families,summaries=report,
                distributions={'|'.join(k):[[clean(x) for x in v[f]] for f in families] for k,v in sorted(unit.items()) if k[-1] in ('B','R','M','strict_both','payoff','oracle_loss')})

if __name__=='__main__':
    import sys
    print(json.dumps(analyze(json.load(open(sys.argv[1]))),allow_nan=False,sort_keys=True))
