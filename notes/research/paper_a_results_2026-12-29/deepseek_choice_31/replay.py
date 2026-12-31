"""Offline replay of card choices, binary responses and numerical candidate contrasts."""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
import csv, gzip, json, math, runpy
import numpy as np

root = Path(__file__).resolve().parent
read = lambda p: json.load(gzip.open(p))
plan = read(root/'design.json.gz')
houses = plan['order']
assert sorted(h//4 for h in houses) == list(range(16))
ref = root.parent/'behavioral_rules'
bindings = {r['id']:r['message_hash'] for r in map(json.loads,gzip.open(ref/'bindings.jsonl.gz'))}
assert all(bindings[k] == v['source'] for k,v in plan['forced'].items())
gemma = [r for r in read(root.parent/'rule_controls/controls.json.gz') if r['variant']=='forced']
rows = read(root/'observations.json.gz')
assert len(set((r['panel'], r['id']) for r in rows)) == len(rows)
assert {r['id'] for r in gemma} == set(plan['forced']) == {r['id'] for r in rows if r['panel']=='XY'}
assert {r['id'] for r in rows if r['panel']=='U'} == set(plan['unrelated'])
S = (-1,1)
forms = ('table','tickets')
def cell(t):
    return tuple(t[x] for x in ('h','form','r','l','d','m','x'))
def sign(v):
    return None if v is None else int(v>0)-int(v<0)
def observed(values, fn):
    return int(fn(*values)) if None not in values else None
def export(name,table):
    with (root/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
data = defaultdict(dict)
for row in gemma:
    assert cell(row)==cell(plan['forced'][row['id']])
    data['Gemma short','literal'][cell(row)] = row['y']
delivery = Counter()
for row in rows:
    panel = row['panel']
    xy = panel=='XY' or panel.startswith('H')
    t = row['tag'] if panel=='F64' else plan['forced' if xy else 'unrelated'][row['id']]
    if panel.startswith('H'):
        assert t['h']==houses[int(panel[1:])]
    mode = {'F64':'relevant','U':'unrelated','XY':'DeepSeek short'}.get(panel,'DeepSeek high')
    assert (row['answer'] is not None)==(row['kind']=='literal')
    assert row['answer'] in (None,-1,1) and row['relaxed'] in (None,-1,1)
    if row['score'] is not None:assert math.isfinite(row['score'])
    delivery[mode,t['form'],row['status'],row['kind']]+=1
    for field,v in [('literal',row['answer']),('relaxed',row['relaxed']),('candidate',sign(row['score']))]:
        got=data[mode,field]
        assert cell(t) not in got
        got[cell(t)] = None if v is None else v*(t['x'] if xy else 1)
        if field=='candidate' and not xy and v is not None:
            got[cell(t)] = row['score']
export('delivery.csv',[dict(condition=m,format=f,status=s,kind=k,count=n) for (m,f,s,k),n in sorted(delivery.items())])
obs=defaultdict(list)
def add(mode,field,f,scope,metric,h,v):
    obs[mode,field,f,scope,metric].append((h//4,v))
def passed(t,h,f,l,x):
    vals=[t[h,f,r,l,0,0,x] for r in S]
    return observed(vals,lambda a,b:a==-1 and b==1)
def distinctions(a,b,r):
    if a is None or b is None:return None
    return sign(a-b)*r
def choices(mode,field,t):
    hs=sorted({k[0] for k in t})
    assert len(t)==80*len(hs)
    short=data['DeepSeek short',field] if mode=='DeepSeek high' else None
    for h,f in product(hs,forms):
        allpass=[passed(t,h,f,l,x) for l,x in product(S,repeat=2)]
        full=observed(allpass,lambda *vs:all(vs))
        put=lambda scope,metric,v:add(mode,field,f,scope,metric,h,v)
        put('bare','all settings pass',full)
        for l,x in product(S,repeat=2):
            ok=passed(t,h,f,l,x)
            put('bare','both rules pass',ok)
            for r in S:
                b=t[h,f,r,l,0,0,x]
                put('bare','correct',observed([b],lambda y:y==r))
                put('bare','first listed',observed([b],lambda y:y==l))
                put('bare','X selected',observed([b],lambda y:y==x))
                put('bare','available',int(b is not None))
                if x==1:
                    put('bare','label invariant',observed([b,t[h,f,r,l,0,0,-x]],lambda a,z:a==z))
                if short is not None:
                    sb=short[h,f,r,l,0,0,x]
                    put('paired','bare change',None if None in (sb,b) else int(b==r)-int(sb==r))
                for d in S:
                    a,c=[t[h,f,r,l,d,m,x] for m in (1,-1)]
                    put('mapped','directed',observed([a,c],lambda u,v:u==1 and v==-1))
                    put('mapped','reverse',observed([a,c],lambda u,v:u==-1 and v==1))
                    put('mapped','both correct',observed([a,c],lambda u,v:u==v==r))
                    put('mapped','both incorrect',observed([a,c],lambda u,v:u==v==-r))
                    put('mapped','either tie',observed([a,c],lambda u,v:0 in (u,v)))
                    agree,conflict = (a,c) if r==1 else (c,a)
                    put('mapped','agreement minus conflict',None if None in (a,c) else int(agree==r)-int(conflict==r))
                    if f=='table':
                        ta,tc=[t[h,'tickets',r,l,d,m,x] for m in (1,-1)]
                        put('format comparison','table minus ticket directed',None if None in (a,c,ta,tc) else int(a==1 and c==-1)-int(ta==1 and tc==-1))
                    if short is not None:
                        if passed(short,h,f,l,x):
                            put('short strict setting','both mappings and both bare rules correct',observed([ok,a,c],lambda good,u,v:good and u==v==r))
                        sa,sc=[short[h,f,r,l,d,m,x] for m in (1,-1)]
                        put('paired','both correct change',None if None in (sa,sc,a,c) else int(a==c==r)-int(sa==sc==r))
                        put('paired','directed change',None if None in (sa,sc,a,c) else int(a==1 and c==-1)-int(sa==1 and sc==-1))
                    for m in S:
                        k=h,f,r,l,d,m,x
                        v=t[k]
                        relation='agreement' if m==r else 'conflict'
                        correct=observed([v],lambda y:y==r)
                        put(relation,'available',int(v is not None))
                        put(relation,'correct',correct)
                        put('mapped','name following',observed([v],lambda y:y==m))
                        put('mapped','first listed',observed([v],lambda y:y==l))
                        put('mapped','X selected',observed([v],lambda y:y==x))
                        if x==1:
                            put(relation,'label invariant',observed([v,t[h,f,r,l,d,m,-x]],lambda a,z:a==z))
                        if ok:put('strict setting',relation,correct)
                        if full:put('strict house',relation,correct)
                        if short is not None:
                            sv=short[k]
                            put('paired',relation+' change',None if None in (sv,v) else int(v==r)-int(sv==r))
                            if passed(short,h,f,l,x):put('short strict setting',relation,correct)
        for scope in ('strict house','strict setting'):
            for rel in ('agreement','conflict'):obs[mode,field,f,scope,rel]
for (mode,field),t in list(data.items()):
    if mode not in ('relevant','unrelated'):choices(mode,field,t)
for field in ('literal','relaxed','candidate'):
    old=data['relevant',field]
    other=data['unrelated',field]
    assert len(old)==1280 and len(other)==1024
    for h,f,r,l in product(houses,forms,S,S):
        def gap(t,d,m):
            u,v=[t[h,f,r,l,d,m,x] for x in (1,-1)]
            return None if None in (u,v) else (u-v)*r
        bare=gap(old,0,0)
        def report(group,g):
            for state,value in [('correct',1),('inverted',-1),('tie',0)]:
                add('binary',field,f,group,state,h,None if g is None else int(sign(g)==value))
        report('bare',bare)
        for d in S:
            for x in S:
                changes=[]
                for group,t in [('relevant',old),('unrelated',other)]:
                    aa,bb=[t[h,f,r,l,d,m,x] for m in S]
                    ch=observed([aa,bb],lambda a,b:sign(a)!=sign(b))
                    add('binary',field,f,group,'individual change',h,ch)
                    changes.append(ch)
                add('binary',field,f,'paired','relevant minus unrelated',h,
                    None if None in changes else changes[0]-changes[1])
            for m in S:
                for group,t in [('relevant',old),('unrelated',other)]:
                    g=gap(t,d,m)
                    report(group,g)
                    add('binary',field,f,group,'correct minus bare',h,None if None in (bare,g) else int(g>0)-int(bare>0))
# Recompute ratios from whole sampled blocks, including blocks with zero eligible settings.
intervals=[];omissions=[]
for key,vals in sorted(obs.items()):
    mode,field,f,scope,metric=key
    blocks=sorted({h//4 for h in houses} if mode!='DeepSeek high' else {k[0]//4 for k in data[mode,field]})
    num=np.array([sum(v for i,v in vals if i==b and v is not None) for b in blocks])
    den=np.array([sum(i==b and v is not None for i,v in vals) for b in blocks])
    assert len(vals)>=sum(den)
    labels=dict(condition=mode,readout=field,format=f,scope=scope,metric=metric)
    w=np.random.default_rng(291529).multinomial(len(blocks),[1/len(blocks)]*len(blocks),10000)
    totals=w@den
    valid=totals>0
    ratios=(w@num)[valid]/totals[valid]
    lo,hi=np.quantile(ratios,[.025,.975]) if np.count_nonzero(den)>1 else ('','')
    intervals.append(dict(**labels,eligible=len(vals),resolved=int(sum(den)),missing=len(vals)-sum(den),
              numerator=int(sum(num)),estimate=sum(num)/sum(den) if sum(den) else '',lo=lo,hi=hi,
              blocks_with_data=np.count_nonzero(den),empty_draws=10000-int(sum(valid))))
    for b,n,k in zip(blocks,num,den):
        omissions.append(dict(**labels,omit=b,remaining=sum(den)-k,estimate=(sum(num)-n)/(sum(den)-k) if sum(den)>k else ''))
export('estimates.csv',intervals)
export('omissions.csv',omissions)
# Reuse the previous binary reasoning analysis on the new cumulative roster.
native=runpy.run_path(str(root.parent/'update_0026/native/replay.py'))
native['main'].__globals__['ROOT']=root/'native'
native['main']()
print('Replayed',len(rows),'coded rows and',len(intervals),'estimates')
