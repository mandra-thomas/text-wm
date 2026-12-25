"""Replay hosted practice availability on archived native candidate scores. No API client."""
import collections
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import numpy as np

SOURCE='53ed938770a03bed451658777fa12f51c3a43f18'
MODELS=('gemma4-31b-it','llama3.1-8b','mistral-7b-v0.3','olmo2-7b-instruct','qwen3-8b','qwen3.5-9b','qwen3.8-27b')
HIST=('H0','Hn','Hf','Hs')
ARMS=('goal','card','label')
INF=math.inf
EPS=0.000000501

def bounds(row,mask,residual):
    names=mask['candidates'] if mask['status']=='completed' and mask['aligned'] else []
    truth=row['lp_yes']-row['lp_no']
    intervals={t:([row['lp_'+t.lower()]-EPS,min(0.,row['lp_'+t.lower()]+EPS)] if t in names else [-INF,0.]) for t in ('Yes','No')}
    if residual and len(names)==1:
        shown=names[0];other='No' if shown=='Yes' else 'Yes'
        observed=math.exp(intervals[shown][0])
        intervals[other][1]=math.log(max(1-observed+4*math.ulp(1.),1e-300))
    y,n=intervals['Yes'],intervals['No']
    out=(y[0]-n[1], y[1]-n[0], truth)
    assert out[0]-1e-5<=truth<=out[1]+1e-5
    return out
def sub(x,y):
    return (x[0]-y[1],x[1]-y[0],x[2]-y[2])
def prob(x):
    if x>=0:return 1/(1+math.exp(-x))
    return math.exp(x)/(1+math.exp(x))
def scored(scores,arm,k,h,cue,pattern,residual):
    pair=[]
    for pol in 'sf':
        key=f'{arm}|{k}|{h}|{cue}|{pol}'
        pair.append(bounds(scores[key],pattern[h+'|'+pol],residual))
    z=sub(*pair)
    return tuple(x/2 for x in z)
def bounded_summary(values):
    a=np.array(values,float)
    lo,hi,truth=a.mean(axis=0)
    known=(a[:,0]>0)|(a[:,1]<0)
    wrong=((a[:,0]>0)&(a[:,2]<=0))|((a[:,1]<0)&(a[:,2]>=0))
    return dict(n=len(a),finite_mean_bounds=[float(lo) if math.isfinite(lo) else None,
        float(hi) if math.isfinite(hi) else None],reference=float(truth),identified_strict_directions=int(known.sum()),
        wrong_certified_directions=int(wrong.sum()),covered=int(((a[:,0]<=a[:,2]+1.1e-6)&(a[:,2]<=a[:,1]+1.1e-6)).sum()),
        mean_interval_width=float(hi-lo) if math.isfinite(hi-lo) else None)
def utility(pairs,level):
    # Each family contributes two named cues; physical marginal action gain is +/-0.2.
    a=np.array(pairs); weights=np.array([.2,-.2])*(level/2)
    endpoints=np.unique(a[:,:,:2][np.isfinite(a[:,:,:2])]); refs=np.unique(a[:,:,2])
    thresholds=np.unique(np.r_[-np.inf,np.nextafter(min(min(endpoints,default=0.),min(refs,default=0.)),-np.inf),0.,endpoints,refs,np.inf])
    lower=[];upper=[];oracle=[]
    for cut in thresholds:
        if cut==-np.inf:
            d0=d1=dt=np.ones(a.shape[:2])
        elif cut==np.inf:
            d0=d1=dt=np.zeros(a.shape[:2])
        else:
            d0=a[:,:,0]>cut;d1=a[:,:,1]>cut;dt=a[:,:,2]>cut
        lower.append(.5+np.minimum(weights*d0,weights*d1).sum(axis=1).mean())
        upper.append(.5+np.maximum(weights*d0,weights*d1).sum(axis=1).mean())
        oracle.append(.5+(weights*dt).sum(axis=1).mean())
    pivot=int(np.argmin(abs(thresholds)))
    return dict(increasing_optimum=[max(lower),max(upper)],oracle_increasing_optimum=max(oracle),
        fixed_zero=[lower[pivot],upper[pivot]],oracle_fixed_zero=oracle[pivot])
def evaluate(repo,maskfile):
    masks=json.loads(maskfile.read_text())
    output=[]
    for model in MODELS:
        base=f'{SOURCE}:notes/research/LS_analysis/evaluation/{model}/scores.jsonl'
        families=[json.loads(x) for x in subprocess.check_output(['git','-C',str(repo),'show',base]).splitlines()]
        assert len(families)==96
        for host,each in sorted(masks.items()):
            # Transfer the WHOLE empirical family mask, including exact named identities,
            # cycling by archived family number; no borrowing native probabilities.
            ps=[each[k] for k in sorted(each)]
            for residual in (False,True):
                for arm in ARMS:
                    effects={};reversed_pairs=[]
                    for level,hist in itertools.product((-2,0,2),('H0','Hn','Hf','Hs')):
                        pairs=[]
                        for i,family in enumerate(families):
                            vals=[scored(family['scores'],arm,level,hist,c,ps[i%len(ps)],residual) for c in 'AB']
                            pairs.append(vals)
                        effects[level,hist]=[sub(a,b) for a,b in pairs]
                        if level==-2 and hist=='H0': reversed_pairs=pairs
                    contrasts={f'{l}/{h}/naming':bounded_summary(v) for (l,h),v in effects.items()}
                    contrasts['helpful_minus_reversed_uninspected']=bounded_summary([sub(a,b) for a,b in zip(effects[2,'H0'],effects[-2,'H0'])])
                    contrasts['settled_success_minus_failure_random']=bounded_summary([sub(a,b) for a,b in zip(effects[0,'Hs'],effects[0,'Hf'])])
                    # Conditional success probabilities on the paired-polarity scale give finite widths.
                    pchange=[sub(tuple(map(prob,a)),tuple(map(prob,b))) for a,b in reversed_pairs]
                    contrasts['normalized_reversed_naming']=bounded_summary(pchange)
                    u=utility(reversed_pairs,-2)
                    assert u['increasing_optimum'][0]-1e-10<=u['oracle_increasing_optimum']<=u['increasing_optimum'][1]+1e-10
                    assert all(v['wrong_certified_directions']==0 and v['covered']==96 for v in contrasts.values())
                    output.append(dict(native=model,host_mask=host,residual=residual,presentation=arm,contrasts=contrasts,utility=u))
    return output
if __name__=='__main__':
    repo,maskfile,dest=map(Path,sys.argv[1:])
    rows=evaluate(repo,maskfile)
    dest.write_text(json.dumps(rows,sort_keys=True,indent=1,allow_nan=False)+'\n')
