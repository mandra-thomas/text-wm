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
 if x['status']=='completed':
    assert y in (0,1) and max(a,b)<=0 and abs(math.exp(a)+math.exp(b)-x['mass'])<1e-9
    score=a-b;complete[h]+=1;per_form[f].append(x)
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
whole=sorted(h for h,n in complete.items() if n==80)
assert len({h//4 for h in whole})==len(whole)==5
def classify(a,b,r):
 if a==None or b==None:return 'unknown'
 if a==b:return 'tie'
 return 'correct' if (a>b)==(r==18) else 'incorrect'
def sub(h,r,l,e,f,m,t):
 return [D[h,r,l,e,f,m,c][t] for c in 'AB']
def switch(h,r,l,e,f,t):
 a,b=sub(h,r,l,e,f,'aligned',t)
 c,d=sub(h,r,l,e,f,'exchanged',t)
 if None in (a,b,c,d):
    if None not in (a,b) and a<=b or None not in (c,d) and c>=d:return 0
    return None
 return int(a>b and c<d)
# Independently check all single-presentation marginals, including uncollected pairs.
for f,t in product(forms,('score','reply')):
 for condition in ('bare','agreement','conflict'):
    counts=Counter()
    for h,r,l in product(range(64),(2,18),'AB'):
        m='bare' if condition=='bare' else ('exchanged','aligned')[(condition=='agreement')==(r==18)]
        for e in (['none'] if m=='bare' else 'AB'):
            counts[classify(*sub(h,r,l,e,f,m,t),r)]+=1
    assert dict(counts)==result['counts'][f+'/'+t+'/'+condition]
 switches=[switch(h,r,l,e,f,t) for h,r,l,e in product(range(64),(2,18),'AB','AB')]
 stats=result['estimates'][f+'/'+t+'/directed']
 assert stats['lower']==switches.count(1) and stats['upper']==512-switches.count(0)
# The following complete-house summaries are exploratory. Preserve first and second listings.
stats={};per_house=[];values=defaultdict(list)
for h in whole:
 v={}
 for f,t in product(forms,('reply','score')):
    q=f+'/'+t
    v[q]=sum(switch(h,r,l,e,f,t) for r,l,e in product((2,18),'AB','AB'))
 for t in ('reply','score'):v[t+'_difference']=v['tickets/'+t]-v['table/'+t]
 v['interaction']=v['reply_difference']-v['score_difference']
 per_house.append(dict(house=h,block=h//4,**v))
 for k,b in v.items():values[k].append(b)
with (root/'houses.csv').open('w',newline='') as fd:
 w=csv.DictWriter(fd,fieldnames=list(per_house[0]),lineterminator='\n');w.writeheader();w.writerows(per_house)
n=len(whole);weights=np.random.default_rng(291529).multinomial(n,[1/n]*n,10000)
for k,x in values.items():
 stats[k]=dict(count=sum(x),n=n*8,estimate=sum(x)/(8*n),percentiles=np.quantile(weights@np.array(x)/(8*n),[.025,.975]).tolist(),omissions=[(sum(x)-y)/((n-1)*8) for y in x])
for f in forms:
 vs=per_form[f]
 stats[f]=dict(available=len(vs),mean_mass=sum(x['mass'] for x in vs)/len(vs),minimum_mass=min(x['mass'] for x in vs),tokens=sum(x['tokens'] for x in vs),seconds=sum(x['seconds'] for x in vs))
 for cond in ('bare','agreement','conflict'):
    counts=Counter();right=0;total=0
    for h,r,l in product(whole,(2,18),'AB'):
        m='bare' if cond=='bare' else ('exchanged','aligned')[(cond=='agreement')==(r==18)]
        for e in (['none'] if m=='bare' else 'AB'):
            a,b=sub(h,r,l,e,f,m,'reply');counts[classify(a,b,r)]+=1
            right+=int(a==int(r==18))+int(b==int(r==2));total+=2
    stats[f][cond]=dict(counts=counts,right=right,answers=total)
save('interim.json',stats)
