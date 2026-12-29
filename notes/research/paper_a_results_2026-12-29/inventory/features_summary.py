"""Descriptive comparisons only. Within-house order contrasts are in houses.csv."""
import csv,collections
from replay import root,stat,write,dump
def rows(f):return list(csv.DictReader((root/f).open()))
data=rows('houses.csv');features=[];stats={};standard={};matches=[]
for m in ['gemma','qwen']:
 x=rows(m+'_tokens.csv');outcomes=['response','abs_position','abs_invariant','margin','gain','joint_rate']
 for panel in ['original','reference64']:
    d=[v for v in x if v['panel']==panel and v['listing']=='A'];h=[r for r in data if r['panel']==panel and r['model']==m and r['arm']=='bare']
    assert [r['i'] for r in d]==[r['i'] for r in h]
    stats[m+'/'+panel]={k:stat([int(r[k]) for r in d]) for k in list(d[0])[7:]}
    for k in ['noun_tokens','prompt_tokens','tokens_A']:
        for val in sorted({v[k] for v in d}):
            z=[r for v,r in zip(d,h) if v[k]==val]
            features.append(dict(model=m,panel=panel,stratum=k,value=val,n=len(z),blocks=len({r['block'] for r in z}),**{u:sum(float(r[u]) for r in z)/len(z) for u in outcomes}))
 for name in ['noun_tokens','prompt_tokens','tokens_A']:
    pairs=[{r['value']:r for r in features if r['panel']==s and r['model']==m and r['stratum']==name} for s in ['original','reference64']]
    # Descriptive common support, at least three observations on both sides.
    keep=sorted(v for v in pairs[0].keys()&pairs[1].keys() if min(p[v]['n'] for p in pairs)>=3)
    if len(keep)<2:continue
    n=sum(pairs[0][v]['n'] for v in keep)
    standard[m+'/'+name]=dict(support=keep,original_n=n,fresh_n=sum(pairs[1][v]['n'] for v in keep),differences={u:sum(pairs[0][v]['n']*(pairs[1][v][u]-pairs[0][v][u]) for v in keep)/n for u in outcomes})
 for arm in ['bare','aligned','swapped']:
    a,b=[[r for r in data if r['model']==m and r['arm']==arm and r['panel']==s] for s in ['original','reference64']]
    for i,r in enumerate(a):
        z=[b[i],b[i+32]]
        matches.append(dict(model=m,arm=arm,i=i,block=i//4,**{k:(float(z[0][k])+float(z[1][k]))/2-float(r[k]) for k in outcomes}))
write('strata.csv',features);write('same_layout.csv',matches)
dump('token_summary.json',dict(panel=stats,standardized=standard))
