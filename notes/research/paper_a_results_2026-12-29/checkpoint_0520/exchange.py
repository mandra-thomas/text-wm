"""Single and averaged presentations on identical houses. No model calls."""
import gzip,json,csv,math,sys
from itertools import product
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'update_2026-12-30'))
from comparative import intervals,item
arms=['bare','aligned','swapped']
orders=['AA','AB','BA','BB']
def load(f):return json.load(gzip.open(f))
def save(f,d):f.write_text(json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+'\n')
def write(f,rows):
 with f.open('w',newline='') as t:
    w=csv.DictWriter(t,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def ids(r):
 g,mode,i,arm,n,l,e,c,*rest=r['id'].split('/')
 return int(i),arm,l,e,c,int(n)
def readout(r,candidates,fp=False):
 a,b=r['lp'] or (None,None)
 if a is not None:
    assert abs(math.exp(a)+math.exp(b)-r['mass'])<1e-9
    assert r['first']==r['winner'] and r['position'] is not None
    if r['mode']=='native':assert r['position']>0
    else:assert r['position']==0
    assert abs(a-b-r['logits'][0]+r['logits'][1])<.0002
    if fp:
        def scale(x):
            u,v=x.as_integer_ratio();return u*((2**149)//v)
        score=scale(a)-scale(b)
    else:score=round(round(a,6)*1e6)-round(round(b,6)*1e6)
 else:score=None
 assert not r['truncated'] or r['literal']==r['explicit']==None
 return dict(score=score,top={candidates[0]:1,candidates[1]:0}.get(r['winner']),literal=r['literal'],explicit=r['explicit'])
def cost(rows,cand):
 mass=[r['mass'] for r in rows if r['mass']!=None]
 return dict(rows=len(rows),scoreable=len(mass),mean_mass=mean(mass) if mass else None,min_mass=min(mass,default=None),outside=sum(r['winner']!=None and r['winner'] not in cand for r in rows),literal=sum(r['literal']!=None for r in rows),explicit=sum(r['explicit']!=None for r in rows),truncated=sum(r['truncated'] for r in rows),unresolved=sum(r['explicit']==None for r in rows),generated=sum(r['tokens'] for r in rows),median_tokens=median(r['tokens'] for r in rows),seconds=sum(r['seconds'] for r in rows))
def measure(d,houses,pres):
 tally=Counter();flags={};joints={};seen=set()
 for h in sorted(houses):
    for o in orders if pres=='individual' else [pres]:
        l,e=('both','both') if o=='average' else o
        gaps={(arm,n):item(d,h,l,e,arm,n) for arm in arms for n in (18,2)}
        for arm in arms:
            j=h,l,'none' if arm=='bare' else e,arm
            if j in seen:continue
            seen.add(j);a,b=gaps[arm,18],gaps[arm,2]
            status='unresolved' if None in (a,b) else 'tied' if a*b==0 else 'correct' if a>0>b else 'wrong'
            tally[arm+'_'+status]+=1
            joints[j]=None if status=='unresolved' else int(status=='correct')
        for n in (18,2):
            a,b,x=[gaps[arm,n] for arm in ['aligned','swapped','bare']]
            status='unresolved' if None in (a,b) else 'tied' if a*b==0 else 'directed' if a>0>b else 'reverse' if a<0<b else 'stable'
            tally[status]+=1
            flags[h,o,n]=None if status=='unresolved' else int(status=='directed')
            conflict=b if n==18 else a
            if x!=None and x*(n-10)>0:
                t='unresolved' if conflict==None else 'tied' if conflict==0 else 'correct' if conflict*(n-10)>0 else 'wrong'
                tally['conflict_'+t]+=1
 names=['directed','reverse','stable','tied','unresolved']+[a+'_'+c for a in arms+['conflict'] for c in ('correct','wrong','tied','unresolved')]
 assert sum(tally[k] for k in names[:5])==len(flags)==len(houses)*(8 if pres=='individual' else 2)
 return dict(houses=len(houses),opportunities=len(flags),**{k:tally[k] for k in names}),flags,joints
def compare(x,y):
 assert x.keys()==y.keys()
 data=defaultdict(list)
 for k in sorted(x):
    if None not in (x[k],y[k]):data[k[0]].append(y[k]-x[k])
 return dict(planned=len(x),resolved=sum(map(len,data.values())),house_change=intervals({i:mean(v) for i,v in data.items()}))
def main():
 table=[];checks={}
 for m in ('gemma','qwen'):
    c=json.loads((root/(m+'-comparative-config.json')).read_bytes());candidates=c['candidates']
    rows=load(root/(m+'-comparative.json.gz'));d=defaultdict(dict);sets=defaultdict(set);matches={};check={};checks[m]=check
    for r in rows:
        k=ids(r);t=r['mode'];sets[t].add(k[0]);assert t==r['id'].split('/')[1]
        if t in ('short','native'):assert matches.setdefault(k,r['message_hash'])==r['message_hash']
        if t!='worked':d[t+'_exact'][k]=readout(r,candidates,True)['score']
        for name,v in readout(r,candidates).items():
            if t=='worked' and name in ('score','top'):continue
            a=d[t+'_'+name];assert k not in a;a[k]=v
    for k,z in d.items():assert len(z)==len(sets[k.split('_')[0]])*40
    cohorts={'short':['short'],'native':['short','native'],'worked':['short','worked'],'common':['short','worked','native']}
    for cohort,tags in cohorts.items():
        h=set.intersection(*(sets[tag] for tag in tags))
        if not h:continue
        rec=dict(houses=sorted(h),cost={},comparisons={});check[cohort]=rec
        for tag in tags:rec['cost'][tag]=cost([r for r in rows if r['mode']==tag and ids(r)[0] in h],candidates)
        for p in ['individual','average']+orders:
            valid={}
            for name,v in sorted(d.items()):
                if name.split('_')[0] not in tags:continue
                z,f,j=measure(v,h,p);valid[name]=(f,j)
                table.append(dict(model=m,cohort=cohort,presentation=p,readout=name,**z))
            for name,(f,j) in valid.items():
                tag,kind=name.split('_')
                if tag=='short':continue
                base,bj=valid['short_'+kind]
                a=rec['comparisons'][p+'/'+name]=dict(directed=compare(base,f))
                for arm in arms:a[arm]=compare({k:v for k,v in bj.items() if k[-1]==arm},{k:v for k,v in j.items() if k[-1]==arm})
 write(root/'exchange.csv',table);save(root/'cohorts.json',checks)
if __name__=='__main__':main()
