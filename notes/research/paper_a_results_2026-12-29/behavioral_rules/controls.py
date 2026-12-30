"""Summarize verified controls against the fixed short-answer baselines."""
import numpy as np
from collections import defaultdict,Counter
from pathlib import Path
import json,gzip,sys,csv,math
root=Path(__file__).resolve().parent
base,new,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def load(p):return json.load(gzip.open(p))
def key(a):return (a['h'],a['form'],a['r'],a['l'],a['d'],a['m'],a['x'])
ref={key(a):a['y'] for a in load(base) if a['sample']=='fresh'}
assert len(ref)==5120
rs=load(new);assert len(rs)==6784
got={(a['variant'],*key(a)):a['y'] for a in rs}
assert len(got)==6784
W=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
est=defaultdict(list);missing=Counter()
def observe(h,variant,form,group,metric,value):
 k=(variant,form,group,metric);est[k]
 if value is None:missing[k]+=1
 else:est[k].append((h,value))
for a in rs:
 h,f,r,l,d,m,x=key(a);y=a['y'];v=a['variant'];group='bare' if m==0 else 'defined'
 def add(metric,value,g=group):observe(h,v,f,g,metric,value)
 add('available',int(y is not None))
 if v=='forced':
    # x is the identity assigned label X, y is the selected statistical identity
    add('choice_correct',None if not y else int(y==r))
    add('first_listed',None if not y else int(y==l))
    add('label_X',None if not y else int(y==x))
    if m:
        add('choice_correct',None if not y else int(y==r),'agreement' if m==r else 'conflict')
        add('toward_referent',None if not y else int(y==m))
        b=got[v,h,f,r,l,0,0,x]
        add('accuracy_minus_bare',None if not b or not y else int(y==r)-int(b==r))
        if m==1:
            q=got[v,h,f,r,l,d,-m,x]
            add('choice_changed',None if not y or not q else int(y!=q))
            add('directed',None if not y or not q else int(y==1 and q==-1))
    continue
 add('correct',None if not y else int(y==r*x))
 add('first_listed',None if not y else int(y==l*x))
 if m and v!='unrelated':
    for metric,t in [('name',m*x),('agreement',m*r)]:
        add(metric,None if not y else int(y==t))
    add('agreement_minus_name',None if not y else int(y==r*m)-int(y==x*m))
 if v=='prose':
    if m:
        for ff in ['table','tickets']:
            b=ref[h,ff,r,l,d,m,x]
            add('change_vs_'+ff,None if not y else int(y!=b))
    continue
 b=ref[key(a)]
 add('changed_vs_relevant_or_bare',None if not y else int(y!=b))
 if m and v in ('empty_first','transpose'):
    add('agreement_delta',None if not y else int(y==m*r)-int(b==m*r))
 if v=='blue_first':
    for val,g,level in [(b,l,'gold_first'),(y,-l,'blue_first')]:
        for label,t in dict(xl=x*l,xg=x*g,rl=r*l,rg=r*g,**(dict(ml=m*l,mg=m*g,xm=x*m,rm=r*m) if m else {})).items():
            for pop in [group+'_'+level,group+'_both_orders']:
                add(label,None if not val else int(t==val),pop)
        add('first_minus_gold',None if not val else int(x*l==val)-int(x*g==val),group+'_both_orders')
 if v=='unrelated':
    bare=ref[h,f,r,l,0,0,x]
    # One arbitrary assignment of the two unrelated words versus its reversal.
    for label,t in [('unrelated',y),('relevant',b),('bare',bare)]:
        if label=='bare' and (m,d)!=(1,1):continue
        add('answer_change_from_bare',None if not t else int(t!=bare),label)
        add('first_match',None if not t else int(t==x*l),label)
        if x==1:
            q={'unrelated':got[v,h,f,r,l,d,m,-x],'relevant':ref[h,f,r,l,d,m,-x],'bare':ref[h,f,r,l,0,0,-x]}[label]
            for metric,flag in [('tie',t==q),('correct_pair',t==r and q==-r),('inversion',t==-r and q==r)]:add(metric,None if not t or not q else int(flag),label)
        if l==1:
            q={'unrelated':got[v,h,f,r,-l,d,m,x],'relevant':ref[h,f,r,-l,d,m,x],'bare':ref[h,f,r,-l,0,0,x]}[label]
            add('listing_change',None if not t or not q else int(t!=q),label)
    if m==1:
        q=got[v,h,f,r,l,d,-m,x];change=int(b!=ref[h,f,r,l,d,-m,x])
        add('permutation_change',None if not y or not q else int(y!=q),'unrelated')
        add('permutation_change',change,'relevant')
        add('unrelated_minus_relevant',None if not y or not q else int(y!=q)-change)
def write(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
summary=[];loo=[]
for k,rows in sorted(est.items()):
 a=np.zeros((16,2),int)
 for h,v in rows:a[h//4]+=[v,1]
 z=W@a;ok=z[:,1]>0;num,n=a.sum(0);blocks=int(sum(a[:,1]>0))
 lo,hi=np.quantile(z[ok,0]/z[ok,1],[.025,.975]) if blocks>1 else (None,None)
 item=dict(zip(('variant','form','subset','metric'),k))
 summary.append(dict(item,num=num,n=n,unresolved=missing[k],estimate=num/n if n else None,low=lo,high=hi,blocks=blocks,empty=int(sum(~ok))))
 for i,(u,w) in enumerate(a):loo.append(dict(item,omitted=i,estimate=(num-u)/(n-w) if n>w else None))
write('control_estimates',summary);write('control_omissions',loo)
