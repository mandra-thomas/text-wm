"""Matched neutral, unrelated and relevant comparisons for the frozen subset."""
import json,sys,gzip,csv,collections,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'cross_family'))
from analysis import key,classify,sign,pilot,load
def compare(rows,dest):
 table=collections.defaultdict(dict)
 for v in rows:
    k=key(v)
    assert k[0] in pilot and v['condition'] not in table[k]
    table[k][v['condition']]=v
 def score(v):return v['lp'][0]-v['lp'][1]
 def choice(v):return {1:1,0:-1,None:None}[v['literal']]
 def change(u,v):
    a,b=choice(u),choice(v)
    return 'unresolved' if None in (a,b) else 'same' if a==b else 'to_yes' if b==1 else 'to_no'
 groups=collections.defaultdict(list);paired=[];seen=set()
 for k,t in table.items():
    h,f,l,r,d,perm,x=k
    assert k[-1] in (-1,1) and d and perm
    if x<0:continue
    alt=table[k[:-1]+(-1,)]
    for control,treat in [('B','F'),('F','U'),('U','T')]:
        if control not in t or treat not in t:continue
        a,b,c,e=t[control],alt[control],t[treat],alt[treat]
        ids=tuple(v['input_hash'] for v in (a,b,c,e))
        if ids in seen:continue
        seen.add(ids)
        assert c['input_tokens']==a['input_tokens'] or control=='B'
        assert e['input_tokens']==b['input_tokens'] or control=='B'
        before=classify(choice(a),choice(b),r);after=classify(choice(c),choice(e),r)
        sb=classify(score(a),score(b),r);sa=classify(score(c),score(e),r)
        z=dict(form=f,comparison=treat+' minus '+control,house=h,block=h//4,listing=l,rule=r,entry=d if control!='B' else 0,permutation=perm if control!='B' else 0,
               A=change(a,c),B=change(b,e),before=before,after=after,score_before=sb,score_after=sa,
               added_A=c['input_tokens']-a['input_tokens'],added_B=e['input_tokens']-b['input_tokens'],
               delta_A=score(c)-score(a),delta_B=score(e)-score(b))
        paired.append(z)
        for group in ['both',str(l)]:groups[f,z['comparison'],group].append(z)
 summary=[];mat=[];draws=np.random.default_rng(301231).multinomial(16,[1/16]*16,size=10000)
 for (f,comp,l),g in sorted(groups.items()):
    assert len(g)==(32 if comp=='F minus B' else 128)*(2 if l=='both' else 1)
    meta=dict(form=f,comparison=comp,listing=l)
    for prefix in ['','score_']:
        for u in ('correct','inverted','tie','unresolved'):
            for v in ('correct','inverted','tie','unresolved'):
                mat.append(dict(meta,readout=prefix+'pair',before=u,after=v,n=sum(t[prefix+'before']==u and t[prefix+'after']==v for t in g)))
    points=collections.defaultdict(list)
    for t in g:
        def add(name,value):points[name].append((t['block'],value))
        for x in ('A','B'):
            for state in ['to_yes','to_no','same','unresolved']:add('reply_'+state,int(t[x]==state))
            add('score',t['delta_'+x]);add('absolute_score_change',abs(t['delta_'+x]))
        add('statistically_oriented_gap',t['rule']*(t['delta_A']-t['delta_B']))
        for prefix in ['','score_']:
            for state in ['correct','inverted','tie','unresolved']:
                add(prefix+state,int(t[prefix+'after']==state)-int(t[prefix+'before']==state))
    for metric,vals in points.items():
        y=np.zeros((16,2))
        for block,v in vals:y[block]+=[v,1]
        a,b=(draws@y).T
        lo,hi=np.quantile(a/b,[.025,.975])
        summary.append(dict(meta,metric=metric,n=len(vals),estimate=y[:,0].sum()/len(vals),low=lo,high=hi,positive=sum(y[:,0]>0),negative=sum(y[:,0]<0)))
 for f,rs in [('filler_pairs',paired),('filler_metrics',summary),('filler_matrix',mat)]:
    with (dest/(f+'.csv')).open('w',newline='') as stream:
        w=csv.DictWriter(stream,list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
if __name__=='__main__':
 d=Path(__file__).resolve().parent;compare(load(d/'matched.json.gz'),d)
