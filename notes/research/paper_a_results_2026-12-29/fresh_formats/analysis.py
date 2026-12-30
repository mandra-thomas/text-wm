"""Paired, unpooled table and ticket analysis. Usage in report.md."""
from collections import Counter,defaultdict
import json,sys,csv,gzip,itertools,math
from pathlib import Path
import numpy as np
inp,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
records=json.load(gzip.open(inp))
data={};tables=defaultdict(list)
def emit(file,**row):tables[file].append(row)
def status(t):
 if not t:return 'unavailable'
 if t['truncated']:return 'truncated'
 if t['literal'] is None:return 'malformed' if t.get('visible_characters') else 'unavailable'
 return 'binary'
for t in records:
 p,mode,h,m,r,l,d,c,f=t['id'].split('/')
 assert p=='format' and mode=='score' and t['mode']=='short'
 key=(int(h),int(r),l,d,f,m,c)
 assert key not in data and (status(t)=='binary')==(t['literal'] in (0,1))
 data[key]=t
formats=('table','tickets');arms=('aligned','swapped');states=('correct','incorrect','tied','unresolved')
keys=list(itertools.product(range(64),(18,2),'AB','AB'))
expected={(h,r,l,d if m!='bare' else 'none',f,m,c) for h,r,l,d in keys for f in formats for m in (*arms,'bare') for c in 'AB'}
assert len(expected)==5120 and set(data)<=expected and len({t['input_hash'] for t in records})==len(records)
scale=2**149
def integer(x):
 n,d=x.as_integer_ratio();assert scale%d==0 and math.isfinite(x)
 return n*(scale//d)
def score(t):return integer(t['lp'][0])-integer(t['lp'][1]) if t and t['lp'] else None
def mean(v):return sum(v)/len(v) if v and None not in v else None
def sign(x):return None if x is None else int(x>0)-int(x<0)
def gap(a,b):return None if None in [a,b] else a-b
def direct(a,b):return None if None in (a,b) else int(a==1 and b==-1)
def classify(z):return {1:'correct',-1:'incorrect',0:'tied',None:'unresolved'}[z]
def hit(z):return int(z=='correct') if z!='unresolved' else None
def wrong(z):return int(z=='incorrect') if z!='unresolved' else None
def rec(k,f,m,c):
 h,r,l,d=k
 return data.get((h,r,l,'none' if m=='bare' else d,f,m,c))
for f in formats:
 for cond in ('bare','agreement','conflict'):
    subset=[data.get(k) for k in sorted(expected) if k[4]==f and ('bare' if k[5]=='bare' else 'agreement' if (k[1]==18)==(k[5]=='aligned') else 'conflict')==cond]
    stats=Counter(map(status,subset));mass=[x['mass'] for x in subset if x and x['mass']!=None]
    valid=[k for k in sorted(expected) if k[4]==f and ('bare' if k[5]=='bare' else 'agreement' if (k[1]==18)==(k[5]=='aligned') else 'conflict')==cond and status(data.get(k))=='binary']
    hits=sum(data[k]['literal']==int((k[1]==18)==(k[6]=='A')) for k in valid)
    emit('answers',format=f,condition=cond,total=len(subset),**{x:stats[x] for x in ('binary','unavailable','malformed','truncated')},hits=hits,accuracy=hits/len(valid) if valid else None,mass_count=len(mass),mean_mass=mean(mass),min_mass=min(mass,default=None))
def unit(ks,f):
 # Sum exact dyadic scores before testing signs. Averaged votes need a strict majority.
 r=ks[0][1];orientation=1 if r==18 else -1
 values={};a={};v={};coords={}
 for m in (*arms,'bare'):
    rows=[(rec(k,f,m,c)) for c in 'AB' for k in (ks if m!='bare' else ks[::2] if len(ks)>1 else ks)]
    n=len(rows)//2;ss=list(map(score,rows));ys=[t['literal'] if status(t)=='binary' else None for t in rows]
    if None not in ss:
        x,y=sum(ss[:n]),sum(ss[n:]);a[m]=sign(x-y)
        center,half=(x+y)/(2*n*scale),(x-y)/(2*n*scale)
        coords[m]=(x+y,x-y);values.update({m+'_C0':center,m+'_half_gap':half,m+'_H':(abs(x-y)-abs(x+y))/(2*n*scale)})
    else:
        a[m]=None;values.update({m+'_'+j:None for j in ('C0','half_gap','H')})
    bits=[sign(2*sum(z)-n) if None not in z else None for z in (ys[:n],ys[n:])]
    v[m]=None if None in bits or 0 in bits else (bits[0]-bits[1])//2
    cond='bare' if m=='bare' else 'agreement' if (r==18)==(m=='aligned') else 'conflict'
    values[cond]=classify(None if v[m] is None else orientation*v[m])
    values[m+'_vote_tie']=int(0 in bits)
 for name,w in [('R',a),('C',v)]:
    x,y=map(w.get,arms);values[name]=direct(x,y);values[name+'_reverse']=direct(y,x)
    values[name+'_tie']=None if None in (x,y) else int(0 in (x,y))
 u=b=None
 if all(m in coords for m in arms):
    u,b=[x-y for x,y in zip(coords['aligned'],coords['swapped'])]
    values.update(move=u/(2*len(ks)*scale),separation=b/(2*len(ks)*scale),abs_move=abs(u)/(2*len(ks)*scale),abs_separation=abs(b)/(2*len(ks)*scale),move_dominant=int(abs(u)>abs(b)),separation_dominant=int(abs(b)>abs(u)),equal=int(abs(b)==abs(u)))
 else:values.update({x:None for x in 'move separation abs_move abs_separation move_dominant separation_dominant equal'.split()})
 values['agreement_gap']=gap(hit(values['agreement']),hit(values['conflict']))
 return values
def calculate(ks):
 h,r,l,d=ks[0];z=dict(house=h,block=h//4,rule=r,listing=l if len(ks)==1 else 'mean',entry=d if len(ks)==1 else 'mean')
 t,w=[unit(ks,f) for f in formats]
 for f,v in zip(formats,(t,w)):z.update({f+'_'+k:x for k,x in v.items()})
 z['eligible']=int(t['bare']==w['bare']=='correct')
 z['wrong_difference']=gap(wrong(w['conflict']),wrong(t['conflict'])) if z['eligible'] else None
 for j in 'CR':
    z[j]=gap(w[j],t[j])
 z['interaction']=gap(z['C'],z['R'])
 for k in ['move_dominant','separation_dominant','abs_move','abs_separation','agreement_gap']:
    z[k]=gap(w[k],t[k])
 return z
def dist(v):
 if not len(v):return [None]*4
 return [min(v),*np.quantile(v,[.025,.975]).tolist(),max(v)]
def infer(tag,rows):
 for n,field in [(16,'block'),(64,'house')]:
    weights=np.random.default_rng(291529).multinomial(n,[1/n]*n,10000)
    metrics=['C','R','interaction','wrong_difference','move_dominant','separation_dominant','abs_move','abs_separation','agreement_gap']
    metrics+=[f+'_'+v for f in formats for v in 'C R agreement_gap move separation abs_move abs_separation move_dominant separation_dominant equal aligned_H swapped_H bare_H'.split()]
    for j in metrics:
        x=np.zeros((n,2))
        for z in rows:
            if z[j]!=None:x[z[field]]+=[z[j],1]
        num,den=x.sum(0);s=weights@x;ok=s[:,1]>0
        lo,hi=dist(s[ok,0]/s[ok,1])[1:3];a,b,c,d=dist(s[:,1])
        emit('estimates',view=tag,unit=field,metric=j,n=int(den),sum=num,estimate=num/den if den else None,low=lo,high=hi,empty=int((~ok).sum()),min_n=int(a),low_n=b,high_n=c,max_n=int(d))
        if field=='block':
            for i,(p,q) in enumerate(x):
                emit('omit',view=tag,metric=j,excluded=i,n=int(den-q),estimate=(num-p)/(den-q) if den>q else None)
def summarize(tag,rs):
 infer(tag,rs)
 for f in formats:
    for cond in ('bare','agreement','conflict'):
        counts=Counter(z[f+'_'+cond] for z in rs if cond!='bare' or z['entry']!='B')
        emit('distinctions',view=tag,format=f,condition=cond,n=sum(counts.values()),**{k:counts[k] for k in states})
 e=[z for z in rs if z['eligible']]
 for u in states:
    counts=Counter(z['tickets_conflict'] for z in e if z['table_conflict']==u)
    emit('transitions',view=tag,table=u,**{'tickets_'+j:counts[j] for j in states},eligible=len(e),unique_bare=len({(z['house'],z['rule'],z['listing']) for z in e}),houses=len({z['house'] for z in e}),blocks=len({z['block'] for z in e}))
 groups=defaultdict(list)
 for z in rs:
    for g in [('all','all'),('house',z['house']),('block',z['block']),('rule',z['rule']),('orders',z['listing']+z['entry']),('rule_orders',str(z['rule'])+'/'+z['listing']+z['entry'])]:groups[g].append(z)
 for (level,k),sub in groups.items():
    common=[z for z in sub if z['interaction']!=None]
    info={}
    for j in ['table_R','tickets_R','table_C','tickets_C','R','C','interaction','wrong_difference','table_agreement_gap','tickets_agreement_gap']:
        obs=[z[j] for z in sub if z[j]!=None]
        info.update({j+'_n':len(obs),j+'_sum':sum(obs),j:mean(obs)})
    for f in formats:
        for v in 'R_reverse C_reverse R_tie C_tie move_dominant separation_dominant equal move separation abs_move abs_separation aligned_H swapped_H bare_H'.split():
            j=f+'_'+v;info[j]=mean([z[j] for z in sub if z[j]!=None])
    for j in ('C','R'):info['paired_'+j]=mean([z[j] for z in common])
    # Conservative bounds allow unresolved individual switches to take either value.
    for default,name in [(0,'lower'),(1,'upper')]:
        def bound(z,j,coeff):return coeff*(z[j] if z[j]!=None else default if coeff>0 else 1-default)
        info[name]=mean([sum(bound(z,j,coef) for j,coef in [('tickets_C',1),('table_C',-1),('tickets_R',-1),('table_R',1)]) for z in sub])
    emit('contrasts',view=tag,level=level,group=k,total=len(sub),eligible=sum(z['eligible'] for z in sub),**info)
tables['presentations']=[calculate([k]) for k in keys]
tables['averaged']=[calculate(list(g)) for _,g in itertools.groupby(keys,key=lambda k:k[:2])]
for t in ('presentations','averaged'):summarize(t,tables[t])
for file,rows in tables.items():
 with (out/(file+'.csv')).open('w',newline='') as s:
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
for z in tables['estimates']:
 if z['unit']=='block' and z['metric'] in ('C','R','interaction','wrong_difference'):print(z)
