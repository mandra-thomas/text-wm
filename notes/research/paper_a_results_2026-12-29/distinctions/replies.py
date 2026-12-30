"""Retrospective completed-reply analysis. Python 3 and NumPy. No inference."""
import json,csv,gzip,itertools,functools,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
root=Path(__file__).resolve().parent
source=root.parent/'checkpoint_0520'
conditions=('bare','agreement','conflict')
states=('correct','incorrect','tied','unresolved')
patterns=('YY','YN','NY','NN','Y?','N?','?Y','?N','??')
outputs=defaultdict(list)
def emit(name,meta,**kw):outputs[name].append({**meta,**kw})
def write(name,rows):
 with (root/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
def load(path):return json.load(gzip.open(path))
def status(pattern,r):
 if '?' in pattern:return 'unresolved'
 return ('correct' if pattern==('YN' if r==18 else 'NY') else 'tied' if pattern[0]==pattern[1] else 'incorrect')
def value(pair,measure):
 pat,sign=pair
 if sign=='unresolved':return None
 if measure=='accuracy':return float(sign=='correct')+.5*(sign=='tied')
 if measure=='loss':return int(sign!='correct')
 return int((pat if measure in patterns else sign)==measure)
@functools.lru_cache(None)
def weights(n):return np.random.default_rng(291529).multinomial(n,[1/n]*n,size=10000)
def interval(meta,metric,keys,values,check=False):
 # Keep all sampled blocks, even when none of their bare comparisons qualify.
 blocks=sorted({k[0]//4 for k in keys});ix={b:i for i,b in enumerate(blocks)}
 acc=np.zeros((len(blocks),2))
 for k,v in zip(keys,values,strict=True):
    if v is not None:acc[ix[k[0]//4]]+=[v,1]
 num,den=acc.sum(0);b=weights(len(blocks))@acc;ok=b[:,1]>0
 ci=np.quantile(b[ok,0]/b[ok,1],[.025,.975]) if ok.any() and len(blocks)>1 else (None,None)
 omissions=[]
 for block,(a,n) in zip(blocks,acc):
    score=(num-a)/(den-n) if den>n else None
    if score!=None:omissions.append(score)
    if check:emit('omissions',meta,metric=metric,omitted=block,n=int(den-n),estimate=score)
 scale=2 if metric.endswith('_accuracy') else 1
 emit('estimates',meta,metric=metric,blocks=len(blocks),total=len(keys)*scale,numerator=int(num*scale),denominator=int(den*scale),
      estimate=num/den if den else None,lower=ci[0],upper=ci[1],valid_draws=int(ok.sum()),
      omit_min=min(omissions,default=None),omit_max=max(omissions,default=None))
def pairs(records,readout):
 bycode=defaultdict(dict)
 for x in records:
    _,mode,h,arm,r,l,d,c=x['id'].split('/');h=int(h);r=int(r)
    assert mode==x['mode'] and r in (2,18) and c in ('A','B') and l in ('A','B')
    assert arm in ('aligned','swapped','bare') and d in (('none',) if arm=='bare' else ('A','B'))
    cond='bare' if arm=='bare' else 'agreement' if (r==18)==(arm=='aligned') else 'conflict'
    bucket=bycode[h,r,l,d,cond];assert c not in bucket
    assert not x['truncated'] or x[readout] is None
    bucket[c]={None:'?',0:'N',1:'Y'}[x[readout]]
 out={}
 for k,v in bycode.items():
    assert set(v)==set('AB')
    pat=v['A']+v['B'];out[k]=pat,status(pat,k[1])
 return out
def summarize(meta,cond,rows):
 patt=Counter(x[0] for k,x in rows.items());s=Counter(x[1] for k,x in rows.items())
 n=len(rows)-s['unresolved']
 hit=sum(sum(a==b for a,b in zip(z[0],'YN' if k[1]==18 else 'NY')) for k,z in rows.items() if z[1]!='unresolved')
 assert hit==2*s['correct']+s['tied']
 emit('counts',meta,condition=cond,n=len(rows),**{j:s[j] for j in states},**{j:patt[j] for j in patterns},
      hits=hit,answers=2*n,accuracy=hit/(2*n) if n else None)
def strata(meta,keys,p):
 groups=defaultdict(list)
 for k in keys:
    h,r,l,d=k
    for name,i in [('scenario',h),('block',h//4),('rule',r),('order',l+d),('rule_order',str(r)+'/'+l+d)]:groups[name,i].append(k)
 for (kind,label),ks in sorted(groups.items()):
    a,b=[Counter(p[k+(c,)][1] for k in ks) for c in conditions[1:]]
    valid=[k for k in ks if all(p[k+(c,)][1]!='unresolved' for c in conditions[1:])]
    diff=[value(p[k+('agreement',)],'correct')-value(p[k+('conflict',)],'correct') for k in valid]
    emit('strata',meta,level=kind,group=label,n=len(ks),**{'agreement_'+j:a[j] for j in states},
         **{'conflict_'+j:b[j] for j in states},paired=len(valid),net=sum(diff),gap=statistics.mean(diff) if diff else None)
def tabulate(meta,houses,p,short):
 keys=list(itertools.product(houses,[18,2],'AB','AB'))
 bare={(h,r,l,'none'):p[h,r,l,'none','bare'] for h,r,l,d in keys}
 def baseline(z,k):return z[k[:3]+('none','bare')]
 summarize(meta,'bare',bare)
 strata(meta,keys,p)
 for k in keys:
    h,r,l,d=k
    eligible=baseline(short,k)[1]=='correct'
    first=short[k+('conflict',)]
    lost=first[1] in ('incorrect','tied')
    restored=value(p[k+('conflict',)],'correct') if lost and eligible and meta['mode']!='short' else None
    emit('presentations',meta,house=h,block=h//4,rule=r,listing=l,dictionary_order=d,
         eligible=int(eligible),initial_conflict=first[0],eligible_loss=int(eligible and lost),recovered=restored,
         bare=baseline(p,k)[0],short_bare=baseline(short,k)[0],agreement=p[k+('agreement',)][0],conflict=p[k+('conflict',)][0])
 for c in conditions[1:]:
    summarize(meta,c,{k:p[k+(c,)] for k in keys})
    for origin,z in [('same_mode_bare',p),('short_bare',short),('short_mapped',short)]:
        cross=Counter(((z[k+(c,)] if origin=='short_mapped' else baseline(z,k))[1],p[k+(c,)][1]) for k in keys)
        for old in states:
            emit('transitions',meta,reference=origin,condition=c,initial=old,total=sum(cross[old,u] for u in states),**{u:cross[old,u] for u in states})
 for stat in ('correct','incorrect','tied','accuracy','YY','NN'):
    sides={}
    for c in conditions:
        ks=list(bare) if c=='bare' else keys
        v=sides[c]=[value(p[k+(c,)],stat) for k in ks]
        interval(meta,c+'_'+stat,ks,v)
    v=[None if None in (a,b) else a-b for a,b in zip(sides['agreement'],sides['conflict'])]
    interval(meta,'gap_'+stat,keys,v,stat=='correct')
 # Identify whether the same comparisons are retained, inverted, or tied.
 for kind,subset in [('all',keys),('fixed_bare',[k for k in keys if baseline(short,k)[1]=='correct'])]:
    cross=Counter((p[k+('agreement',)][1],p[k+('conflict',)][1]) for k in subset)
    for old in states:
        emit('paired',meta,eligibility=kind,agreement=old,total=sum(cross[old,j] for j in states),**{'conflict_'+u:cross[old,u] for u in states})
 # Fix eligibility using the short bare prompt for both modes and both dictionary orders.
 eligible=[baseline(short,k)[1]=='correct' for k in keys]
 for c in conditions[1:]:
    for stat in ['correct','incorrect','tied','loss']:
        interval(meta,'fixed_bare_'+c+'_'+stat,keys,[value(p[k+(c,)],stat) if use else None for k,use in zip(keys,eligible)],stat=='loss')
 if meta['mode']=='short':return
 for target,cond in [('all',[True]*len(keys)),('fixed_bare',eligible)]:
    changes=[]
    for k,use in zip(keys,cond):
        v=[value(z[k+(c,)],'correct') for c in conditions[1:] for z in (short,p)]
        if use and None not in v:
            a,b,x,y=v;assert (a-x)-(b-y)==(y-x)-(b-a)
            changes.append((b-a,y-x,(a-x)-(b-y)))
        else:changes.append((None,None,None))
    for metric,vs in zip(['agreement_gain','conflict_gain','gap_reduction'],zip(*changes)):
        interval(meta,target+'_'+metric,keys,vs,True)
    for old in ['loss','incorrect','tied']:
        use=[ok and bool(value(short[k+('conflict',)],old)) for k,ok in zip(keys,cond)]
        interval(meta,target+'_recovered_'+old,keys,[value(p[k+('conflict',)],'correct') if ok else None for k,ok in zip(keys,use)],old=='loss')
def run():
 for model in ('gemma','qwen'):
    data=load(source/(model+'-comparative.json.gz'));shards=defaultdict(set);allsets=defaultdict(set)
    for x in data:
        h=int(x['id'].split('/')[2]);shards[x['shard']].add(h);allsets[x['mode']].add(h)
    assert allsets['short']==set(range(64))
    cohorts=[('all','short',allsets['short'])]
    for t in ('worked','native'):
        if not allsets[t]:continue
        cohorts.append((t,t,allsets[t]))
        parts=[k for k in sorted(shards) if k.startswith(t+'-')]
        assert sum(len(shards[k]) for k in parts)==len(allsets[t])
        if len(parts)>1:cohorts.extend((k,t,shards[k]) for k in parts)
    panel={(t,f):pairs([r for r in data if r['mode']==t],f) for t in allsets for f in ('literal','explicit')}
    # Pair within a mode. The two decoding settings share IDs after stripping the mode.
    for name,t,H in cohorts:
        for mode in dict.fromkeys(['short',t]):
            meta=dict(model=model,cohort=name,mode=mode)
            rs=[x for x in data if x['mode']==mode and int(x['id'].split('/')[2]) in H]
            assert len(rs)==40*len(H)
            emit('costs',meta,houses=len(H),blocks=len({h//4 for h in H}),prompts=len(rs),literal=sum(x['literal']!=None for x in rs),
                explicit=sum(x['explicit']!=None for x in rs),missing=sum(x['visible_characters'] in (None,0) and not x['truncated'] for x in rs),
                malformed=sum(x['visible_characters'] not in (None,0) and not x['truncated'] and x['literal']==None for x in rs),
                truncated=sum(x['truncated'] for x in rs),tokens=sum(x['tokens'] for x in rs),median_tokens=statistics.median(x['tokens'] for x in rs),
                max_tokens=max(x['tokens'] for x in rs),seconds=sum(x['seconds'] for x in rs))
            for f in ('literal','explicit'):
                tabulate(dict(**meta,parser=f),sorted(H),panel[mode,f],panel['short',f])
 for name,rows in outputs.items():write(name,rows)
if __name__=='__main__':run()
