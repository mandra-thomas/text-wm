"""Joint scores and paired, family-resampled contrasts for two frozen interventions."""
from collections import Counter
from itertools import product
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def roster(root):
    return list(map(json.loads,gzip.open(root/'prospective.jsonl.gz','rt')))

def estimate(values):
    x=np.asarray(values,dtype=float)
    assert len(x)==32
    draws=np.random.default_rng(271226).integers(0,32,(10000,32))
    return {'mean':float(x.mean()),'family_interval':np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()}

def analyze(root,folder,tag,panel):
    rows=[r for r in roster(root) if r['study']==panel]
    rev=read(root/(tag+'-registration.json'))['policy']['model'].split()[-1]
    data=read(root/(tag+'-reuse.json')) if panel=='diagnostic' else {}
    for line in (folder/(panel+'.jsonl')).open():
        r=json.loads(line)
        if r['id'] in data or r['model']!=tag:raise ValueError('Duplicate or incorrect checkpoint')
        data[r['id']]=r
    if set(data)!={r['id'] for r in rows}:raise ValueError('Panel incomplete')
    if any(r['revision']!=rev or not np.isfinite(r['score']) for r in data.values()):raise ValueError('Invalid score or revision')
    families=sorted({r['family'] for r in rows});assert len(families)==32
    if panel=='instruction':
        fields=['family','arm','form','first','rule','cue','pol']
        scores={tuple(r[k] for k in fields):data[r['id']]['score'] for r in rows}
        cells={}
        for arm,form in product(('name','code'),('original','table')):
            details={}
            for f in families:
                def value(o,rule,c):
                    k=f,arm,form,o,rule,c
                    return (scores[k+('s',)]-scores[k+('f',)])/2
                gaps=np.array([[value(o,r,'A')-value(o,r,'B') for r in (18,2)] for o in ('A','B')])
                evidence=gaps.mean(axis=0);position=(gaps[0]-gaps[1])/2
                details[f]=dict(evidence=evidence.tolist(),position=position.tolist(),gaps=gaps.tolist(),
                                joint=int(evidence[0]>0 and evidence[1]<0),ties=int((evidence==0).sum()))
            cells[arm+'/'+form]=dict(joint_count=sum(r['joint'] for r in details.values()),joint_share=estimate([r['joint'] for r in details.values()]),ties=sum(r['ties'] for r in details.values()),mean_evidence=[estimate([r['evidence'][k] for r in details.values()]) for k in (0,1)],mean_position=[estimate([r['position'][k] for r in details.values()]) for k in (0,1)],families=details)
        return dict(rows=len(rows),cells=cells,rule_order=['favorable','reversed'])
    fields=['family','sensitivity','supplied','rule','cue','polarity']
    scores={tuple(r[k] for k in fields):data[r['id']]['score'] for r in rows}
    details={}
    for f in families:
        d=details[f]={}
        for sens,supplied in product((90,10),(False,True)):
            gaps=[]
            for law in ('favorable','reversed'):
                def value(c):
                    k=f,sens,supplied,law,c
                    return (scores[k+(0,)]-scores[k+(1,)])/2
                gaps.append(value('inspection')-value('certification'))
            sign=1 if sens==90 else -1
            d[f'{sens}/{int(supplied)}']=dict(gaps=gaps,joint=int(gaps[0]*sign>0 and gaps[1]*sign<0),ties=gaps.count(0))
    effects={}
    for sens in (90,10):
        a,b=[[d[f'{sens}/{i}']['joint'] for d in details.values()] for i in (0,1)]
        effects[str(sens)]=dict(control=sum(a),supplied=sum(b),change=estimate(np.subtract(b,a)),paired_counts={f'{i}/{j}':list(zip(a,b)).count((i,j)) for i,j in product(range(2),repeat=2)})
    joint={str(s):sum(d[f'90/{s}']['joint']*d[f'10/{s}']['joint'] for d in details.values()) for s in (0,1)}
    return dict(rows=len(rows),reused=256,effects=effects,both_mechanisms=joint,families=details)
