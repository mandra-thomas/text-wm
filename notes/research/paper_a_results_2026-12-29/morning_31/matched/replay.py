"""Reproduce matched deliberation by verified whole houses. Requires numpy."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,gzip,json,math,itertools,csv
import numpy as np
out=Path(__file__).resolve().parent
panel=out.parents[1]/'strict_baseline'
short=out.parents[1]/'replication_2026-12-30/replication.json.gz'
houses=json.loads((panel/'sample.json').read_text())['houses']
assert len(houses)==16 and [h//4 for h in houses]==list(range(16))
bindings={(v['mode'],v['id']):v for v in map(json.loads,gzip.open(panel/'bindings.jsonl.gz'))}
assert len(bindings)==2560
def load(f):return json.load(gzip.open(f))
def avg(x):return float(np.mean(x)) if x else None
def div(a,b):return a/b if b else None
def emit(name,**kw):output[name].append(kw)
output=defaultdict(list);raw={};cohort=defaultdict(Counter);records=defaultdict(list)
def key(k):
 _,_,i,m,n,l,d,c,f=k.split('/')
 assert n in ('2','18') and f in ('table','tickets') and c in 'AB' and l in 'AB'
 assert (m=='bare' and d=='none') or (m in ('aligned','swapped') and d in ('A','B'))
 return int(i),l,1 if n=='18' else -1,m,d,f,c
def relation(k):
 h,l,r,m,d,f=k[:6]
 return 'bare' if m=='bare' else 'agreement' if (m=='aligned')==(r==1) else 'conflict'
new=[] if len(sys.argv)==5 and sys.argv[4]=='--short-only' else load(out.parents[1]/'update_1918/matched/responses.json.gz')+load(out.parents[1]/'update_2252/matched/increment.json.gz')+load(out.parents[1]/'update_0026/matched/increment.json.gz')+load(out.parents[1]/'overnight_31/matched/increment.json.gz')+load(out/'increment.json.gz')
for v in sorted(load(short)+new,key=lambda v:(v["mode"],v["id"])):
 t,k=v['mode'],v['id'];a=key(k);h,l,r,m,d,f,c=a
 if t=='short':
    if h not in houses:continue
    assert v['message_hash']==bindings['native',k]['short_message']==bindings['worked',k]['short_message']
    assert v['literal'] in (0,1) and not v['truncated']
    v.update(kind='literal',explicit=v['literal'])
 else:
    assert v['input_hash']==bindings[t,k]['input_hash']
    assert (v['kind']=='literal')==(v['literal']!=None) and (v['kind']=='truncated')==v['truncated']
 if v['lp'] is not None:
    assert t!='worked' and v['position']>=int(t=='native') and abs(sum(map(math.exp,v['lp']))-v['mass'])<1e-5
    if t=='native':assert v['candidate_ids']==[10784,3771] and v['prefix_digest']
 assert (t,a) not in raw and v['tokens']>0 and v['seconds']>0
 raw[t,a]=v;cohort[t][h]+=1;records[t,f,relation(a)].append(v)
assert set(cohort['short'])==set(houses)
for t,hs in cohort.items():
 assert set(hs)<=set(houses) and set(hs.values())=={80}
 emit('coverage',mode=t,houses=len(hs),observed=sum(hs.values()),planned=1280,missing=1280-sum(hs.values()),complete=len(hs)==16)
for (t,f,rel),vs in sorted(records.items()):
 ct=Counter(v['kind'] for v in vs);mass=[v['mass'] for v in vs if v['lp'] is not None]
 emit('costs',mode=t,form=f,relation=rel,n=len(vs),**{k:ct[k] for k in ['literal','explicit_only','truncated','unresolved']},tokens=sum(v['tokens'] for v in vs),seconds=sum(v['seconds'] for v in vs),mean_tokens=avg([v['tokens'] for v in vs]),mean_seconds=avg([v['seconds'] for v in vs]),scored=len(mass),mass_mean=avg(mass),mass_min=min(mass,default=None))
modes=[t for t in ('short','native','worked') if t in cohort]
forms=('table','tickets');relations=('bare','agreement','conflict');states=('correct','wrong','tie','unresolved')
for t in modes:
 assert all((t,k) in raw for u,k in raw if u=='short' and k[0] in cohort[t])
keys=sorted(a[:-1] for t,a in raw if t=='short' and a[-1]=='A');assert len(keys)==640
def z(t,k,parse):
 a,b=[raw[t,k+(c,)] for c in 'AB']
 def answer(v):
    if v['literal']!=None:return v['literal']
    return v['explicit'] if parse=='inclusive' and v['kind']=='explicit_only' else None
 x,y=map(answer,(a,b))
 return 'unresolved' if None in (x,y) else {1:'correct',-1:'wrong',0:'tie'}[k[2]*(x-y)]
good={(h,l,f) for h,l,f in itertools.product(houses,'AB',forms) if all(z('short',(h,l,r,'bare','none',f),'literal')=='correct' for r in (1,-1))}
for t in modes:
 if t=='worked':continue
 for k in keys:
    h,l,r,m,d,f=k
    if h not in cohort[t]:continue
    a,b=[raw[t,k+(c,)] for c in 'AB']
    def score(v):return None if v['lp'] is None else v['lp'][0]-v['lp'][1]
    x,y=score(a),score(b);valid=None not in (x,y)
    u=(x+y)/2 if valid else None;w=x-y if valid else None
    emit('separation',mode=t,house=h,listing=l,rule=r,arm=m,entry=d,form=f,relation=relation(k),literal=z(t,k,'literal'),score_A=x,score_B=y,mass_A=a['mass'],mass_B=b['mass'],both_candidate_winners=all(v.get('first') in (10784,3771) for v in (a,b)),center=u,separation=w,opposite=abs(w)>2*abs(u) if valid else None,at_threshold=abs(w)==2*abs(u) if valid else None)
W=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
def estimate(info,name,values):
 a=np.zeros((16,2))
 for h,v in values:a[h//4]+=(v,1)
 n=int(sum(a[:,1]>0));b=W@a;ok=b[:,1]>0
 lo,hi=np.quantile(b[ok,0]/b[ok,1],[.025,.975]) if n>1 else (None,None)
 num,den=a.sum(axis=0)
 emit('estimates',**info,metric=name,n=int(den),blocks=n,estimate=div(num,den),low=lo,high=hi,empty=int(sum(~ok)))
 for i,(x,y) in enumerate(a):
    emit('leave_out',**info,metric=name,omitted_block=i,n=int(den-y),estimate=div(num-x,den-y))
 for h in houses:
    x,y=a[h//4];emit('scenario',**info,metric=name,house=h,n=int(y),estimate=div(x,y))
def correct(t,k):return int(Z[t,k]=='correct')
def subset(k,which):return which=='all' or (k[0],k[1],k[5]) in good
for parser in ('literal','inclusive'):
 Z={(t,k):z(t,k,parser) for t in modes for k in keys if k[0] in cohort[t]}
 for t in modes:
    for which in ('all','initial_joint'):
        filt=[k for k in keys if (t,k) in Z and subset(k,which)]
        for f in forms:
            sub=[k for k in filt if k[-1]==f]
            info=dict(parser=parser,mode=t,population=which,form=f)
            for rel in relations:
                idx=[k for k in sub if relation(k)==rel];n=len(idx);c=Counter(Z[t,k] for k in idx)
                base=sum(correct('short',k) for k in idx)
                emit('probabilities',**info,relation=rel,n=n,**{s:c[s] for s in states},resolved=n-c['unresolved'],p_resolved=div(c['correct'],n-c['unresolved']),lower=div(c['correct'],n),upper=div(c['correct']+c['unresolved'],n),short=div(base,n),change=div(c['correct']-base,n),change_upper=div(c['correct']+c['unresolved']-base,n))
                for s in states:estimate(info,rel+'_'+s,[(k[0],int(Z[t,k]==s)) for k in idx])
                estimate(info,rel+'_change',[(k[0],correct(t,k)-correct('short',k)) for k in idx])
            agreement=[k for k in sub if relation(k)=='agreement']
            def swap(k):return (*k[:3],'swapped' if k[3]=='aligned' else 'aligned',*k[4:])
            def gap(q,k):return correct(q,k)-correct(q,swap(k))
            estimate(info,'agreement_minus_conflict',[(k[0],gap(t,k)) for k in agreement])
            estimate(info,'gap_reduction',[(k[0],gap('short',k)-gap(t,k)) for k in agreement])
            for label,x,y in [('directed','correct','wrong'),('reverse','wrong','correct')]:
                estimate(info,label+'_switch',[(k[0],int((Z[t,k],Z[t,swap(k)])==(x,y))) for k in agreement])
            estimate(info,'strict_switch',[(k[0],int({Z[t,k],Z[t,swap(k)]}=={'correct','wrong'})) for k in agreement])
            estimate(info,'exchange_unresolved',[(k[0],int('unresolved' in (Z[t,k],Z[t,swap(k)]))) for k in agreement])
            for m,d in [('bare','none'),*itertools.product(('aligned','swapped'),'AB')]:
                idx=[k for k in sub if k[2:5]==(1,m,d)]
                pairs=[(k[0],(Z[t,k],Z[t,(*k[:2],-1,*k[3:])])) for k in idx]
                estimate(info,'joint_'+m+'_'+d,[(h,int(x==('correct','correct'))) for h,x in pairs])
                estimate(info,'joint_unresolved_'+m+'_'+d,[(h,int('unresolved' in x)) for h,x in pairs])
        if which=='all':
            for rel in relations:
                vals=[]
                for k in filt:
                    if k[-1]!='table' or relation(k)!=rel:continue
                    b=(*k[:-1],'tickets')
                    vals.append((k[0],correct(t,b)-correct('short',b)-correct(t,k)+correct('short',k)))
                estimate(dict(parser=parser,mode=t,population=which,form='tickets_minus_table'),rel+'_change',vals)
 for x,y in itertools.combinations(modes,2):
    for f,rel,which in itertools.product(forms,relations,('all','initial_joint')):
        pairs=Counter((Z[x,k],Z[y,k]) for k in keys if k[-1]==f and relation(k)==rel and (x,k) in Z and (y,k) in Z and subset(k,which))
        for a,b in itertools.product(states,repeat=2):
            emit('transitions',parser=parser,first_mode=x,second_mode=y,form=f,population=which,relation=rel,before=a,after=b,n=pairs[a,b],total=sum(pairs.values()))
        if rel=='agreement':
            def exchange(q,k):
                a,b=Z[q,k],Z[q,swap(k)]
                if 'unresolved' in (a,b):return 'unresolved'
                if 'tie' in (a,b):return 'tie'
                return 'stable' if a==b else 'directed' if a=='correct' else 'reverse'
            ct=Counter((exchange(x,k),exchange(y,k)) for k in keys if k[-1]==f and relation(k)==rel and (x,k) in Z and (y,k) in Z and subset(k,which))
            for a,b in itertools.product(('directed','reverse','stable','tie','unresolved'),repeat=2):
                emit('exchange_transitions',parser=parser,first_mode=x,second_mode=y,form=f,population=which,before=a,after=b,n=ct[a,b],total=sum(ct.values()))
for name,rows in output.items():
 with (out/(name+'.csv')).open('w',newline='') as file:
    w=csv.DictWriter(file,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
