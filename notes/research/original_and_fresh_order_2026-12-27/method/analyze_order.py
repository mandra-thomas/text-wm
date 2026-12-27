"""Finite-panel summaries and paired-family bootstrap for the disjoint replication."""
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

def read(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]

def calculate(manifest, values, fresh):
    if len(values)!=len(manifest) or {r['id'] for r in manifest}!=values.keys():
        raise ValueError('Incomplete or duplicated score grid')
    families=sorted({r['family'] for r in manifest})
    forms=sorted({r['form'] for r in manifest})
    arms=sorted({r['arm'] for r in manifest})
    if len(families)!=(32 if fresh else 96):
        raise ValueError('Unexpected family count')
    draws=np.random.default_rng(271228).integers(len(families),size=(10000,len(families))) if fresh else None
    def estimate(x):
        x=np.asarray(x,dtype=float)
        v={'mean':float(x.mean())}
        if draws is not None:
            v['interval']=np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()
        return v
    keys=['arm','form','family','rule','first','cue','pol']
    cells={tuple(r[k] for k in keys):round(1_000_000*values[r['id']]) for r in manifest}
    expected=len(families)*len(forms)*len(arms)*24
    if len(cells)!=expected or len(manifest)!=expected or not np.isfinite(list(cells.values())).all():
        raise ValueError('Invalid cells')
    details={}; summaries={}; contrasts={}
    for arm,form in itertools.product(arms,forms):
        gaps={}
        for rule in (18,10,2):
            for o in ('A','B'):
                def gap(f):
                    def v(c,p): return cells[arm,form,f,rule,o,c,p]
                    return (v('A','s')-v('A','f')-v('B','s')+v('B','f'))/2_000_000
                gaps[rule,o]=np.asarray([gap(f) for f in families])
            gaps[rule,'avg']=(gaps[rule,'A']+gaps[rule,'B'])/2
            gaps[rule,'pos']=(gaps[rule,'A']-gaps[rule,'B'])/2
        details[arm,form]=gaps
        summary=summaries[f'{arm}/{form}']={}
        for o in ('A','B','avg','pos'):
            s=summary[o]={'rule_response':estimate(gaps[18,o]-gaps[2,o]),'rules':{}}
            for rule in (18,10,2):
                x=gaps[rule,o]
                s['rules'][str(rule)]={**estimate(x),'positive':int((x>0).sum()),'negative':int((x<0).sum()),'ties':int((x==0).sum()),'within_0.125_inclusive':int((abs(x)<=.125).sum())}
            if o!='pos':
                joint=(gaps[18,o]>0)&(gaps[2,o]<0)
                s['correct_both']=int(joint.sum())
                s['correct_both_share']=estimate(joint)
        summary['families']={f:{str(r):[float(gaps[r,o][i]) for o in ('A','B')] for r in (18,10,2)} for i,f in enumerate(families)}
    if fresh:
        for form in forms:
            name,code=(details[a,form] for a in ('name','code'))
            cond=lambda g:(g[18,'avg']>0)&(g[2,'avg']<0)
            n,c=cond(name),cond(code)
            contrasts[form]={'name_only_correct':int((n&~c).sum()),'code_only_correct':int((c&~n).sum()),'both_correct':int((c&n).sum()),'neither_correct':int((~c&~n).sum()),'joint_share_difference':estimate(n.astype(int)-c.astype(int)), 'name_minus_code':{str(rule):{o:estimate(name[rule,o]-code[rule,o]) for o in ('pos','avg')} for rule in (18,10,2)}}
    return dict(families=len(families),summaries=summaries,contrasts=contrasts)
