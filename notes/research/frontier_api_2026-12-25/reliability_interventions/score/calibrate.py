"""Offline calibration of the event-worded paired candidate log-odds instrument.

Run with LIVE PACKAGE HOUSE directories. This module reads only completed public
projections of separately qualified score panels. It never calls an API.

The strict training cutoff and purge rules adapt selective_reasoning/history/history.py
(split, learn). Float scores stay on the event-specific instrument's native scale.
The 5,000 family resamples and outer order statistics follow the new registration.
"""
import argparse
import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
import numpy as np

ARMS = ('original','sham','table','posterior','both','repeat')
MODELS = ('deepseek-flash','deepseek-v4-pro')
GAIN = np.array([1,-1,-1,1],dtype=int)
def need(value,msg):
    if not value:raise ValueError(msg)
def load(p):return json.loads(p.read_bytes())
def endpoint(x):
    if np.isnan(x):raise ValueError('Undefined endpoint')
    return float(x) if np.isfinite(x) else ('-inf' if x<0 else '+inf')
def cut(x):return float(x) if np.isfinite(x) else None

@lru_cache(None)
def bootstrap(n):
    picks=np.random.default_rng(25122026).integers(n,size=(5000,n))
    # Row zero is the point estimate, followed by the same paired family draws in all arms.
    w=np.zeros((5001,n),dtype=np.int32)
    w[0]=1
    np.add.at(w,(np.arange(1,5001)[:,None],picks),1)
    return picks,w

def summarize(x):
    x=np.asarray(x,float)
    need(x.shape==(len(x),2) and np.all(x[:,0]<=x[:,1]),'Invalid bounds')
    means=np.sort(x[bootstrap(len(x))[0]].mean(axis=1),axis=0)
    return dict(n=len(x),identified=int((x[:,0]==x[:,1]).sum()),
                mean=list(map(endpoint,x.mean(axis=0))),outer95=[endpoint(means[124,0]),endpoint(means[4875,1])])

def folds(items):
    # Purge the union of both nouns over the whole left-out verb group.
    out=[]
    for verb in sorted({r['verb'] for r in items}):
        te=[i for i,r in enumerate(items) if r['verb']==verb]
        nouns={items[i][k] for i in te for k in ('A','B')}
        tr=[i for i,r in enumerate(items) if r['verb']!=verb and not nouns.intersection((r['A'],r['B']))]
        need(tr and te,'Empty verb training or test set')
        out.append((np.array(tr),np.array(te)))
    need(sorted(i for _,te in out for i in te)==list(range(len(items))),'Invalid split')
    return out

def fit(z,g,tr,w):
    # Equal scores move together. Prefer a cutoff close to zero, then the smaller
    # signed value. Without positive training gain the policy always declines.
    x=z[tr].ravel()
    need(np.isfinite(x).all(),'Missing training score')
    order=x.argsort(kind='stable')
    start=np.r_[0,1+np.flatnonzero(np.diff(x[order]))]
    values=x[order][start]
    weights=w[:,tr[order//len(g)]]
    seen=np.add.reduceat(weights,start,axis=1)>0
    delta=np.add.reduceat(weights*g[order%len(g)],start,axis=1)
    gain=delta.sum(axis=1,keepdims=True)-np.cumsum(delta,axis=1)
    gain[~seen]=-10**8
    priority=np.lexsort((values,abs(values)))
    best=priority[np.argmax(gain[:,priority],axis=1)]
    return np.where(gain[np.arange(len(w)),best]>0,values[best],np.inf)

def ceiling(z,g):
    # An unobserved score is unbounded. Place all unknown profitable actions
    # below and all unknown harmful ones above every observed score for the
    # lower envelope. Reverse those placements for the upper envelope.
    valid=np.isfinite(z)
    known=np.where(valid,z,0)
    raw=np.unique(z[valid])
    thresholds=np.r_[-np.inf,raw,np.inf]
    gain=((known[None,:,:]>thresholds[:,None,None])*valid*g).sum(axis=(1,2))
    bad=((~valid)*np.minimum(g,0)).sum()
    good=((~valid)*np.maximum(g,0)).sum()
    den=len(z)*5*(len(g)//2)
    return [.5+max(0,int(gain.max()+v))/den for v in (bad,good)]

def cv_scores(z,g,splits):
    n=len(z)
    _,w=bootstrap(n)
    signs=np.empty((len(w),n,len(g)),dtype=bool)
    point_cuts=np.empty(n)
    zero_train=0
    for tr,te in splits:
        thresholds=fit(z,g,tr,w)
        zero_train+=int(np.sum((w[:,tr].sum(1)==0)&(w[:,te].sum(1)>0)))
        point_cuts[te]=thresholds[0]
        signs[:,te,:]=z[None,te,:]>thresholds[:,None,None]
    gains=(signs*g).reshape(len(w),n,-1,2).sum(axis=3)
    value=.5+(gains*w[:,:,None]).sum(axis=1)/(n*5)
    def report(v):
        ordered=np.sort(v[1:])
        return dict(value=float(v[0]),outer95=[float(ordered[124]),float(ordered[4875])])
    out=dict(heldout=report(value.mean(axis=1)),cutoffs_signed=[cut(x) for x in point_cuts],
             resampled_test_folds_without_training=zero_train)
    if len(g)==4:
        out.update(positive_test=report(value[:,0]),reversed_test=report(value[:,1]))
    return out

def policies(x,splits):
    report={}
    for label,cols in [('positive',[0,1]),('reversed',[2,3]),('common',[0,1,2,3])]:
        g=GAIN[cols];z=x[:,cols];den=5*(len(cols)//2)
        finite=np.isfinite(z)
        known=((z>0)*g).sum(axis=1)
        lo=.5+(known+((~finite)*np.minimum(g,0)).sum(axis=1))/den
        hi=.5+(known+((~finite)*np.maximum(g,0)).sum(axis=1))/den
        issue=int((~finite).sum())
        result=report[label]=dict(zero=summarize(np.column_stack([lo,hi])),unresolved_contexts=issue)
        for name,orientation in [('increasing',1),('decreasing',-1)]:
            q=z*orientation
            side=result[name]=dict(ceiling=ceiling(q,g))
            if issue:
                side['heldout']='not assessable with unresolved training or test scores'
                continue
            t=fit(q,g,np.arange(len(q)),np.ones((1,len(q)),dtype=int))[0]
            check=.5+((q>t)*g).sum()/(len(q)*den)
            need(np.allclose(side['ceiling'],check,atol=1e-12,rtol=0),'Cutoff/enumeration disagreement')
            side['ceiling_signed_cutoff']=cut(t)
            side.update(cv_scores(q,g,splits))
    return report

def matched(rows,stage):
    # Match the complete scheduled paired grid, including unusable scores.
    n={'core8':8,'fixed8':8,'to24':16}[stage]
    count={'core8':384,'fixed8':1056,'to24':768}[stage]
    first=8 if stage=='to24' else 0
    families=[f'evaluation-{i:03d}' for i in range(first,first+n)]
    need(len(rows)==count and len({r['id'] for r in rows})==count,'Wrong score denominator')
    values={}
    for r in rows:
        k=(r['family'],r['section'],r['treatment'],r['hist'],r['level'],r['cue'],tuple(r['prior']),tuple(r['posterior']))
        pol=r['readout'];v=r['odds']
        need(v is None or (type(v) in (int,float) and math.isfinite(v)),'Invalid candidate log odds')
        pair=values.setdefault(k,{})
        need(pol not in pair and pol in ('s','f'),'Duplicate or invalid polarity')
        pair[pol]=v
    need(len(values)*2==count,'Missing paired question')
    out={}
    for (f,sec,t,h,l,c,prior,post),pair in values.items():
        need(f in families and set(pair)=={'s','f'},'Wrong family or polarity')
        if sec=='offset':continue
        need(prior==(1,2),'Different prior')
        index=f,t,h,l,c
        need(index not in out,'Duplicate score context')
        out[index]=np.nan if None in pair.values() else (pair['s']-pair['f'])/2
    required=[('H0',0),('Hs',-2),('Hf',-2)] if stage=='fixed8' else [('H0',2),('H0',-2)]
    arms=ARMS[:-1] if stage=='fixed8' else ARMS
    need(set(out)=={(f,t,h,l,c) for f in families for t in arms for h,l in required for c in 'AB'},'Invalid matched grid')
    return families,out

def policy_grid(cells,families,t,h,l):
    return np.array([[cells[f,t,h,l,c] for c in 'AB'] for f in families],float)
def sub(x,y):return x-y[:,::-1]
def actions(x):
    return np.stack((x>0,(x>0)|~np.isfinite(x)),axis=-1).astype(float)
def direct_values(cells,families,t):
    # These are zero-cutoff utilities on event scores, never executed choices.
    def grid(h,l):return policy_grid(cells,families,t,h,l)
    out={}
    for h,l,name,g in [('H0',2,'positive',[.2,-.2]),('H0',-2,'reversed',[-.2,.2]),
                       ('Hs',-2,'settled_success',[.05,.45]),('Hf',-2,'settled_failure',[-.45,-.05])]:
        a=actions(grid(h,l))
        out[name]=.5+sum(v*a[:,i,::(1 if v>0 else -1)] for i,v in enumerate(g))
    x=grid('H0',0)
    gap=np.abs(x[:,0]-x[:,1])
    out['random_absolute_gap']=np.where(np.isfinite(gap)[:,None],gap[:,None],[0.,np.inf])
    out['random_choice_disagreement']=np.where(np.isfinite(gap)[:,None],((x[:,0]>0)!=(x[:,1]>0))[:,None],[0.,1.])
    return out

def decision(values):
    # Test all requirements jointly against each baseline. Only the raw absolute
    # score gap enters the random criterion. Disagreement is reported separately.
    def number(x):return float(x)
    rev=values['reversed']
    tests=dict(reversal_positive=number(rev['outer95'][0])>0,
               reversal_material=number(rev['mean'][0])>=.05-1e-12,
               random_reduced=number(values['random_absolute_gap']['outer95'][1])<0)
    for k in ('positive','settled_success','settled_failure'):
        tests[k+'_preserved']=number(values[k]['outer95'][0])>-.02+1e-12
    return tests

def selective(core,controls,families):
    need(len(families)==8,'Selectivity requires the eight control families')
    joined={**core,**controls}
    metrics={t:direct_values(joined,families,t) for t in ARMS[:-1]}
    report={}
    for t in ('table','posterior','both'):
        results={}
        for ref in ('original','sham'):
            v={k:summarize(sub(x,metrics[ref][k])) for k,x in metrics[t].items()}
            checks=decision(v)
            results[ref]=dict(changes=v,criteria=checks,all_criteria_met=all(checks.values()))
        ok=all(z['all_criteria_met'] for z in results.values())
        results['all_criteria_met']=ok
        results['has_unresolved_inputs']=any(s['identified']!=8 for ref in ('original','sham')
                                               for s in results[ref]['changes'].values())
        report[t]=results
    return report

def run(live,package,house):
    live,package,house=map(Path,(live,package,house))
    result={}
    for model in MODELS:
        d=live/model/'none'
        def file(s,kind):return d/f'hetero_score_{s}.{kind}.json'
        def ready(s):return all(file(s,k).is_file() for k in ('summary','observations'))
        if not ready('core8'):continue
        pilot=file('pilot','summary')
        need(pilot.is_file() and load(pilot)['gate']['score'] is True,'Missing passed event score gate')
        spec=importlib.util.spec_from_file_location('intervention_renderer',package/'panels.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        generator=mod.configure(house).ls
        eight,core=matched(load(file('core8','observations')),'core8')
        tiers=[('core8',eight,core)]
        if ready('to24'):
            more,extra=matched(load(file('to24','observations')),'to24')
            tiers.extend([('additional_16',more,extra),('cumulative_24',eight+more,{**core,**extra})])
        for tier,families,data in tiers:
            items=[generator.make_item('evaluation',int(f.split('-')[1])) for f in families]
            groups=folds(items)
            out=dict(families=len(families),family_order=families,
                     training_sizes=[len(tr) for tr,_ in groups],test_sizes=[len(te) for _,te in groups],
                     instrument='paired event first position scores',readout='induced policies',
                     oracle=.7,cue_blind=.5,treatments={})
            for t in ARMS:
                matrix=np.column_stack([policy_grid(data,families,t,'H0',l) for l in (2,-2)])
                out['treatments'][t]=policies(matrix,groups)
            if tier=='core8' and ready('fixed8'):
                f,controls=matched(load(file('fixed8','observations')),'fixed8')
                need(f==families,'Different fixed control families')
                out['selectivity']=selective(data,controls,f)
            result[f'{model}/none/{tier}']=out
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('live','package','house'):parser.add_argument(name,type=Path)
    print(json.dumps(run(**vars(parser.parse_args())),sort_keys=True,allow_nan=False))
