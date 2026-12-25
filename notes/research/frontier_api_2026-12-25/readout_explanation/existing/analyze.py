"""Paired, descriptive family contrasts. Input contains only numeric codes and design labels."""
import csv
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

MISSING = (0.,1.)
def bound(x):
    return MISSING if x.startswith('missing') else (float(x),float(x))
def diff(a,b):
    return (a[0]-b[1],a[1]-b[0])
def avg(values):
    a=list(values)
    if not a:raise ValueError('empty cell')
    return tuple(sum(q[k] for q in a)/len(a) for k in (0,1))
def summary(units):
    a=np.array([units[k] for k in sorted(units)])
    if a.shape!=(len(units),2) or np.any(a[:,0]>a[:,1]+1e-12):raise ValueError('bounds')
    draw=np.random.default_rng(25122026).integers(len(a),size=(5000,len(a)))
    boot=a[draw].mean(axis=1);interval=[np.quantile(boot[:,0],.025),np.quantile(boot[:,1],.975)]
    return {'families':len(a),'effect_bounds':a.mean(axis=0).tolist(),'outer95':interval}
def orient_no(v):return 1-v[1],1-v[0]
def logistic(x):return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def contrasts(path):
    design=defaultdict(dict)
    with path.open() as stream:
        source_rows=list(csv.DictReader(stream))
    for r in source_rows:
        key=tuple(r[k] for k in ('model','effort','panel','family','section','history','treatment','cue','law','prior','p'))
        if r['rubric'] in design[key]:raise ValueError('duplicate')
        design[key][r['rubric']]=(r['result'],int(r['pure_task_swap']))
    groups=defaultdict(list)
    for (m,e,panel,f,section,h,t,c,l,prior,p),vs in design.items():
        if 'odds_s' in vs:
            a,b=(vs['odds_'+k][0] for k in 'sf')
            odds=None if 'missing' in a+b else (float(a)-float(b))/2
            orient={'paired_event_index': MISSING if odds is None else (logistic(odds),)*2,
                    'emitted_success_event':bound(vs['text_s'][0]),'emitted_complement_failure_event':orient_no(bound(vs['text_f'][0]))}
            if odds is not None:orient['paired_event_nats']=(odds,odds)
            for rubric,raw,sign in [('success_question_index',a,1),('failure_question_inverted_index',b,-1)]:
                orient[rubric]=MISSING if 'missing' in raw else (logistic(sign*float(raw)),)*2
            s,failure=bound(vs['text_s'][0]),bound(vs['text_f'][0])
            compatible=list(itertools.product(set(s),set(failure)))
            for tag,predicate in [('endorsed_both',lambda x,y: x==1 and y==1),
                                  ('incompatible_event_answers',lambda x,y:x==y)]:
                possible=[int(predicate(x,y)) for x,y in compatible]
                orient[tag]=(min(possible),max(possible))
            # A censored nats cell has no finite bounds. Omit its entire panel contrast below.
            if odds is None:orient['paired_event_nats']=(float('-inf'),float('inf'))
        else:orient={k:bound(v[0]) for k,v in vs.items()}
        pure=all(v[1] for v in vs.values())
        for mode,x in orient.items():
            groups[(m,e,panel,section,h,t,mode,f)].append((Fraction(p),c,int(l),Fraction(prior),x,pure))
    effects=defaultdict(dict)
    for (m,e,panel,section,h,t,mode,f),g in groups.items():
        base=(m,e,panel,section,h,t,mode)
        def save(metric,x):effects[base+(metric,)][f]=x
        save('mean',avg(q[4] for q in g))
        for p in sorted(set(q[0] for q in g)):
            cell=[q for q in g if q[0]==p]
            bycue={c:avg(q[4] for q in cell if q[1]==c) for c in 'AB' if any(q[1]==c for q in cell)}
            if set(bycue)=={'A','B'}:
                name='task_only' if all(q[5] for q in cell) else 'route_or_display'
                # Some pooled core/offset rows may pair across laws, even when another
                # same-law match exists elsewhere. Only random or settled qualify here.
                if section not in ('random','settled'):name='route_or_display'
                save(f'D/{name}/{p}',diff(bycue['A'],bycue['B']))
            for c,x in bycue.items():save(f'level/{p}/{c}',x)
        for lo,hi in itertools.combinations(sorted(set(q[0] for q in g)),2):
            for c in 'AB':
                vals={p:avg(q[4] for q in g if q[0]==p and q[1]==c) for p in (lo,hi)}
                save(f'R/{lo}/{hi}/{c}',diff(vals[hi],vals[lo]))
        if section=='core':
            for l in [-2,2]:
                v={q[1]:q[4] for q in g if q[2]==l}
                save(f'gap/{l}',diff(v['A'],v['B']))
            strict=[]
            for l in [2,-2]:
                v={q[1]:q[4] for q in g if q[2]==l}
                d=diff(v['A'],v['B']) if l==2 else diff(v['B'],v['A'])
                strict.append((int(d[0]>0),int(d[1]>0)))
            save('both_orderings',tuple(min(z[k] for z in strict) for k in (0,1)))
    # Same-family contrasts of independently obtained readouts or model outputs.
    matched={}
    for key,units in effects.items():
        m,e,panel,sec,h,t,mode,metric=key
        if mode=='paired_event_index' and metric=='both_orderings':
            for other in ('emitted_success_event','emitted_complement_failure_event','prediction'):
                other_panel=panel.replace('_score_', '_prediction_') if other=='prediction' else panel
                match=effects.get((m,e,other_panel,sec,h,t,other,metric))
                if match is not None and units.keys()==match.keys():
                    matched[m,e,panel,sec,h,t,mode+' minus '+other,metric]={f:diff(units[f],match[f]) for f in units}
        if m=='gpt-6.3-astra' and mode=='prediction':
            match=effects.get(('deepseek-v4-pro','none',panel,sec,h,t,mode,metric))
            if match is not None and units.keys()==match.keys():
                matched['Astra minus Pro','low vs none',panel,sec,h,t,mode,metric]={f:diff(units[f],match[f]) for f in units}
    effects.update(matched)
    # Paired comparisons with the matched formatting sham on exactly the same families.
    for key,z in list(effects.items()):
        m,e,panel,sec,h,t,mode,metric=key
        for reference in ('sham','original'):
            if t not in ('sham','posterior','table','both') or t==reference:continue
            comp=effects.get((m,e,panel,sec,h,reference,mode,metric))
            if comp is None:continue
            if z.keys()!=comp.keys():raise ValueError('unequal family rosters')
            effects[m,e,panel,sec,h,t+'-'+reference,mode,metric]={f:diff(z[f],comp[f]) for f in z}
    return {'|'.join(k):summary(v) if np.isfinite(list(v.values())).all() else {'families':len(v),'unbounded':True}
            for k,v in sorted(effects.items())}
if __name__=='__main__':
    path=Path(sys.argv[1]);(path/'paired_estimates.json').write_text(json.dumps(contrasts(path/'coded.csv'),sort_keys=True,allow_nan=False)+'\n')
