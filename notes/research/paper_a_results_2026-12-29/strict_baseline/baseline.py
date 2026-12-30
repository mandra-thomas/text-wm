"""Regenerate all five strict bare baselines from public, literal completed answers."""
import sys,csv,json,gzip,itertools
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
root=Path(__file__).resolve().parent
o=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent
out=defaultdict(list);data={};W=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
def emit(name,s,**v):out[name].append(dict(panel=s,**v))
def read(f):return json.load(gzip.open(o/f))
for sample,f in [('original','checkpoint_0520/gemma-comparative.json.gz'),('original','checkpoint_0520/validation.json.gz'),('fresh','replication_2026-12-30/replication.json.gz')]:
 for t in read(f):
    if t['mode']!='short':continue
    _,_,i,m,n,l,d,c,*fmt=t['id'].split('/');s=sample+'_'+(fmt[0] if fmt else 'prose')
    k=s,int(i),l,1 if n=='18' else -1,m,d,c
    assert n in ('18','2') and k not in data and not t['truncated'] and t['literal'] in (0,1)
    data[k]=t['literal']
assert len(data)==12800
H=list(itertools.product(range(64),'AB'));rules=(1,-1);Z={1:'correct',-1:'incorrect',0:'tied'}
def counts(a):
 z=Counter(a);return {v:z[k] for k,v in Z.items()}
def diff(s,h,l,r,m='bare',d='none'):
 return data[s,h,l,r,m,d,'A']-data[s,h,l,r,m,d,'B']
def z(s,h,l,r,m='bare',d='none'):return r*diff(s,h,l,r,m,d)
def both(s,h,l,m='bare',d='none'):return all(z(s,h,l,r,m,d)==1 for r in rules)
def cond(s,h,l,r,d,agree):return z(s,h,l,r,'aligned' if (r==1)==agree else 'swapped',d)
def interval(s,name,pairs):
 a=np.zeros((16,2),dtype=int)
 for h,v in pairs:a[h//4]+=[int(v),1]
 num,den=a.sum(0);b=W@a;ok=b[:,1]!=0;n=int((a[:,1]>0).sum())
 lo,hi=np.quantile(b[ok,0]/b[ok,1],[.025,.975]) if n>1 else (None,None)
 emit('intervals',s,metric=name,numerator=num,denominator=den,estimate=num/den if den else None,houses=len(set(h for h,v in pairs)),blocks=n,low=lo,high=hi,empty=int((~ok).sum()),min_n=min(b[:,1]),max_n=max(b[:,1]))
 for i,(u,v) in enumerate(a):
    emit('omissions',s,metric=name,omitted=i,remaining=den-v,estimate=(num-u)/(den-v) if den>v else None)
def summarize(s):
 good={(h,l) for h,l in H if both(s,h,l)}
 bits=[(h,l,r,diff(s,h,l,r)) for h,l in H for r in rules]
 pos=[(h,x if l=='A' else -x) for h,l,r,x in bits]
 for l in ('all','A','B'):
    sub=[(h,k) for h,k in H if l=='all' or l==k];win=[(h,k) for h,k in sub if (h,k) in good]
    matrix=Counter((z(s,h,k,1),z(s,h,k,-1)) for h,k in sub)
    for a,b in itertools.product(Z,repeat=2):emit('rule_matrix',s,listing=l,favorable=Z[a],reversed=Z[b],n=matrix[a,b])
    emit('bare',s,listing=l,**counts(z(s,h,k,r) for h,k in sub for r in rules),joint=len(win),listings=len(sub),houses=len(set(h for h,k in win)),blocks=len(set(h//4 for h,k in win)),both_listings=sum(all((h,k) in good for k in 'AB') for h in range(64)))
    interval(s,'joint_'+l,[(h,(h,k) in good) for h,k in sub])
 for h,k,r,x in bits:emit('individual',s,house=h,block=h//4,first=k,rule=r,preferred={1:'A',-1:'B',0:'tie'}[x],bare=Z[x*r],joint=int((h,k) in good))
 cnt=Counter(v for h,v in pos);a,b=cnt[1],cnt[-1]
 changes=Counter()
 for h,r in itertools.product(range(64),rules):
    x,y=[diff(s,h,l,r) for l in 'AB'];changes[x,y]+=1
 for x,y in itertools.product((1,-1,0),repeat=2):
    emit('listing_matrix',s,A_first={1:'A',-1:'B',0:'tie'}[x],B_first={1:'A',-1:'B',0:'tie'}[y],n=changes[x,y])
 flip=changes[1,-1]+changes[-1,1];stable=changes[1,1]+changes[-1,-1]
 emit('position',s,first=a,second=b,tied=cnt[0],signed=(a-b)/256,first_given_strict=a/(a+b) if a+b else None,always_first=changes[1,-1],always_second=changes[-1,1],stable_A=changes[1,1],stable_B=changes[-1,-1],both_tie=changes[0,0],one_tie=128-flip-stable-changes[0,0],flip=flip,strict_both=flip+stable)
 interval(s,'signed_first',pos);interval(s,'first_if_strict',[(h,v>0) for h,v in pos if v])
 interval(s,'identity_switch_if_strict_both',[(h,diff(s,h,'A',r)!=diff(s,h,'B',r)) for h,r in itertools.product(range(64),rules) if all(diff(s,h,l,r) for l in 'AB')])
 for m,d in itertools.product(['aligned','swapped'],'AB'):
    for name,sub in [('all',H),('joint',sorted(good))]:
        g=[(h,both(s,h,l,m,d)) for h,l in sub]
        emit('fixed',s,subset=name,mapping=m,entry=d,success=sum(x for h,x in g),eligible=len(g))
        interval(s,name+'_'+m+'_'+d,g)
 for name in ('all','one','joint','common'):
    if name=='common' and s.endswith('prose'):continue
    active=[]
    for h,l in H:
        for r in rules:
            v=z(s,h,l,r)
            if name=='one' and v!=1:continue
            if name=='joint' and (h,l) not in good:continue
            if name=='common' and not all(both(s.split('_')[0]+'_'+f,h,l) for f in ('table','tickets')):continue
            for d in 'AB':active.append((h,l,r,d,v,cond(s,h,l,r,d,True),cond(s,h,l,r,d,False)))
    for j,label in [(5,'agreement'),(6,'conflict')]:
        emit('conditional',s,subset=name,relation=label,listings=len(set((v[0],v[1]) for v in active)),houses=len(set(v[0] for v in active)),blocks=len(set(v[0]//4 for v in active)),n=len(active),**counts(v[j] for v in active))
        for start in Z:emit('transitions',s,subset=name,relation=label,bare=Z[start],**counts(v[j] for v in active if v[4]==start))
        for value in Z:interval(s,name+'_'+label+'_'+Z[value],[(v[0],v[j]==value) for v in active])
    interval(s,name+'_agreement_advantage',[(v[0],int(v[5]==1)-int(v[6]==1)) for v in active])
for s in sorted({k[0] for k in data}):summarize(s)
for sample,directory in [('original','fresh_formats'),('fresh','replication_2026-12-30')]:
 raw=list(csv.DictReader((o/directory/'presentations.csv').open()));assert len(raw)==512
 matrix=Counter();paired=[]
 for t in raw:
    h,l,r,d=int(t['house']),t['listing'],1 if t['rule']=='18' else -1,t['entry']
    names=[sample+'_'+f for f in ('table','tickets')]
    for f,s in zip(('table','tickets'),names):
        assert t[f+'_bare']==Z[z(s,h,l,r)]
        for rel in ('agreement','conflict'):assert t[f+'_'+rel]==Z[cond(s,h,l,r,d,rel=='agreement')]
    if all(both(s,h,l) for s in names):
        x,y=(cond(s,h,l,r,d,False) for s in names);matrix[x,y]+=1;paired.append((h,int(y==-1)-int(x==-1)))
 for x,y in itertools.product(Z,repeat=2):emit('common_matrix',sample,table=Z[x],tickets=Z[y],n=matrix[x,y])
 interval(sample,'common_ticket_minus_table_wrong',paired)
for name,rows in out.items():
 with (root/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
