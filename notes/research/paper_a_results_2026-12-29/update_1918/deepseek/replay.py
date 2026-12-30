"""Offline replay of the preregistered full-panel bounds and a descriptive complete-house subset."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import csv,gzip,json,hashlib,math
import numpy as np
import formats
root=Path(__file__).resolve().parent
src=root/'observations.json.gz'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((root/'checks.json').read_text())['numerical_export_sha256']
rows=json.load(gzip.open(src))
forms=('table','tickets')
D={};complete=Counter();units=[];per_form=defaultdict(list)
for x in rows:
 h,r,l,e,f,m,c=(x[n] for n in 'house rule first entry form arm cue'.split())
 k=h,r,l,e,f,m,c
 assert k not in D and h in range(64) and r in (18,2) and l in ('A','B') and c in ('A','B') and f in forms
 assert (m=='bare' and e=='none') or (m in ('aligned','exchanged') and e in ('A','B'))
 y=x['answer'];a,b=x['yes_logp'],x['no_logp']
 if x['status'] in ('completed','malformed'):
    assert (y in (0,1))==(x['status']=='completed') and max(a,b)<=0 and abs(math.exp(a)+math.exp(b)-x['mass'])<1e-9
    score=a-b;complete[h]+=int(y!=None);per_form[f].append(x)
 else:
    assert x['status'] in ('unsent','uncertain_charge') and y==a==b==x['mass']==None
    score=None
 D[k]=dict(score=score,reply=y)
 units.append(dict(x,score=score))
assert len(D)==5120
result=formats.analyze(units)
def save(name,x):
 (root/name).write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
save('bounds.json',result)
assert Counter(r['status'] for r in rows)=={'completed':5118,'uncertain_charge':1,'malformed':1}
# Every opportunity remains in the analysis, including partially observed pairs.
def pair(f,h,l,r,d,m,field):
 return tuple(D[h,r,l,d,f,m,x][field] for x in 'AB')
def label(pair):return ''.join({1:'Y',0:'N',None:'?'}[v] for v in pair)
def competent(f,h,l):
 return all(pair(f,h,l,r,'none','bare','reply')==((1,0) if r==18 else (0,1)) for r in [2,18])
def estimate(v):
 a=np.zeros((16,2))
 for h,y in v:a[h//4]+=[int(y),1]
 weights=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
 x,n=(weights@a).T
 return dict(total=int(sum(a[:,0])),n=len(v),estimate=sum(a[:,0])/len(v) if v else None,interval=np.quantile(x[n>0]/n[n>0],[.025,.975]).tolist() if len(v) else None,positive=int(sum(a[:,0]>0)),negative=int(sum(a[:,0]<0)))
summary={}
for f in forms:
 records=per_form[f];valid=[v for v in records if v['answer']!=None]
 meta=summary[f]=dict(scored=len(records),literal=len(valid),tokens=sum(v['tokens'] for v in records),mean_mass=np.mean([v['mass'] for v in records]),min_mass=min(v['mass'] for v in records),top_mismatch=sum(v['winner']!=v['answer'] for v in valid))
 for listing,ls in [('all','AB'),('first','A'),('second','B')]:
    for scope in ['all','eligible','both']:
        hl=[(h,l) for h,l in product(range(64),ls) if scope=='all' or (competent(f,h,l) and (scope=='eligible' or competent(f,h,('A' if l=='B' else 'B'))))]
        sub=meta[listing+'/'+scope]=dict(listings=len(hl),houses=len(set(h for h,l in hl)),blocks=len(set(h//4 for h,l in hl)))
        values=defaultdict(list);matrix=Counter();change=Counter()
        for (h,l),r,d in product(hl,(2,18),'AB'):
            a,b=[pair(f,h,l,r,d,m,'reply') for m in ['aligned','exchanged']]
            matrix[label(a)+'-'+label(b)]+=1
            for z,t in zip(a,b):change['unknown' if None in (z,t) else 'changed' if z!=t else 'same']+=1
            for m,v in [(True,a),(False,b)]:
                for x,y in zip((True,False),v):
                    preds=dict(stat=x==(r==18),name=x==m,agreement=m==(r==18),first=x==(l=='A'),entry=x==(d=='A'),yes=True,no=False,code=x)
                    for k,p in preds.items():values[k].append((h,y==p))
                    values['resolved'].append((h,y!=None))
                    z=(int(y==preds['agreement'])-int(y==preds['name']))*(1 if f=='table' else -1)
                    values['advantage'].append((h,z))
                    if not preds['stat']:values['disagreement'].append((h,z))
        sub.update(transitions=matrix,changes=change,rules={k:estimate(v) for k,v in values.items()})
save('behavior.json',summary)
