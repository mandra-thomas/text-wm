"""CPU consumer of verified mode29 shards. Write anonymous measures, no free text."""
from pathlib import Path
import sys,json,collections,math,gzip,re,functools,itertools,csv
import numpy as np
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_text(json.dumps(x,allow_nan=False,sort_keys=True,indent=1)+'\n')
def csvout(p,x):
 if not x:return
 with p.open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in x for k in r)),lineterminator='\n');w.writeheader();w.writerows(x)
def item(d,i,listing,entry,arm,n):
 order='AB' if listing=='both' else listing
 defs=['none'] if arm=='bare' else ('AB' if entry=='both' else 'AB'[int(i%4>=2)] if entry=='original' else entry)
 z=[d.get((i,arm,o,e,c,n)) for o in order for e in defs for c in 'AB']
 if None in z:return None
 return (sum(z[::2])-sum(z[1::2]))/(len(z)//2)
def switches(a,b):
 if None in (a,b):return 'unresolved'
 if a==0 or b==0:return 'tied'
 return 'directed' if a>0>b else 'opposite' if a<0<b else 'unchanged'
@functools.lru_cache(None)
def weights(n):
 return np.random.default_rng(291529).multinomial(n,[1/n]*n,size=10000)/n
def intervals(pairs):
 if not pairs:return dict(n=0)
 ids=sorted(pairs);out=dict(n=len(ids),mean=float(np.mean(list(pairs.values()))))
 for name,div in [('object',1),('code',4)]:
    grouped=collections.defaultdict(list)
    for i in ids:grouped[i//div].append(pairs[i])
    z=list(grouped.values());w=weights(len(z))
    sims=(w@np.array(list(map(sum,z))))/(w@np.array(list(map(len,z))))
    out[name]=dict(blocks=len(z),ci95=np.quantile(sims,[.025,.975]).tolist() if len(z)>1 else None)
 return out
def replay(d,m):
 out=[];effects=[];curves=[];raw=collections.defaultdict(dict)
 arms=['bare','aligned','swapped']
 for mode,dat in d.items():
    binary=mode.endswith(('_literal','_semantic'))
    for o,e in itertools.product(['A','B','both'],['original','A','B','both']):
        if mode=='strength':
            levels=[1,10,50,100,250,500,750,900,950,990,999]
            for i in range(64):
                for arm in arms:
                    q=[item(dat,i,o,e,arm,n) for n in levels]
                    if None in q:continue
                    x=2*np.log(np.array(levels)/(1000-np.array(levels)));y=np.array(q)/1e6
                    slope,intercept=np.polyfit(x,y,1)
                    opposing=range(4,-1,-1) if arm=='aligned' else range(6,11)
                    crossed=next((abs(x[j]) for j in opposing if x[j]*y[j]>0),None) if arm!='bare' else None
                    curves.append(dict(model=m,listing=o,entry=e,arm=arm,i=i,intercept=intercept,slope=slope,first_opposing_win=crossed,**dict(zip(map(str,levels),y))))
            continue
        group=dict(model=m,mode=mode,listing=o,entry=e)
        for i in range(64):
            gap={(arm,n):item(dat,i,o,e,arm,n) for arm in arms for n in [18,2]}
            for arm in arms:
                f,r=[gap[arm,n] for n in (18,2)]
                if None in (f,r):continue
                x=raw[mode,o,e,arm,'joint'];x[i]=int(f>0>r)
                raw[mode,o,e,arm,'tied'][i]=int(f==0 or r==0)
                if not binary:
                    for k,v in [('M',(f+r)/2),('O',(f-r)/2),('H',min(f,-r))]:raw[mode,o,e,arm,k][i]=v/1e6
            for n in (18,2):
                x,y=gap['aligned',n],gap['swapped',n];sw=switches(x,y)
                if sw=='unresolved':continue
                for t in ('directed','opposite','unchanged','tied'):
                    raw[mode,o,e,str(n),t][i]=int(sw==t)
                if not binary:raw[mode,o,e,str(n),'effect'][i]=(x-y)/2e6
                bare=gap['bare',n];contra=x if n==2 else y
                if bare is not None:
                    raw[mode,o,e,str(n),'bare_correct'][i]=int((n-10)*bare>0)
                    if (n-10)*bare>0:raw[mode,o,e,str(n),'conflict_inverted_given_bare_correct'][i]=int((n-10)*contra<0)
            if all(v is not None for v in gap.values()):
                if not binary:raw[mode,o,e,'exchange','K'][i]=sum(gap['aligned',n]-gap['swapped',n] for n in [2,18])/4e6
                raw[mode,o,e,'exchange','switch_rate'][i]=sum(switches(gap['aligned',n],gap['swapped',n])=='directed' for n in [2,18])/2
 for (mode,o,e,arm,k),v in list(raw.items()):
    base={'boundary':'immediate','native_literal':'short_literal','native_semantic':'short_semantic','worked_literal':'short_literal','worked_semantic':'short_semantic','table':'count','percent':'count','tickets':'count'}.get(mode)
    if base:
        z=raw.get((base,o,e,arm,k),{});raw[mode+'-minus-'+base,o,e,arm,k]={i:v[i]-z[i] for i in v.keys()&z.keys()}
 for (mode,o,e,arm,k),v in sorted(raw.items()):
    if not v:continue
    q=dict(model=m,mode=mode,listing=o,entry=e,arm=arm,outcome=k,valid=len(v),mean=np.mean(list(v.values())))
    if k in ('joint','directed','opposite','unchanged','tied','switch_rate') and '-minus-' not in mode:
        q.update(lower=sum(v.values())/64,upper=(sum(v.values())+64-len(v))/64)
    out.append(q)
    if o=='both' and e in ('both','original'):effects.append(dict(**q,resampling=intervals(v)))
 for o,e in itertools.product(['A','B','both'],['original','A','B','both']):
    data={(r['i'],r['arm']):r for r in curves if r['listing']==o and r['entry']==e}
    for key in ('slope','intercept'):
        for label in ('mapping','mean_mapped_minus_bare'):
            z={}
            for i in range(64):
                if any((i,t) not in data for t in arms):continue
                b,x,y=[data[i,t][key] for t in arms];z[i]=(x-y)/2 if label=='mapping' else (x+y)/2-b
            if z:effects.append(dict(model=m,mode='strength',listing=o,entry=e,outcome=label+'_'+key,resampling=intervals(z)))
 return out,effects,curves
