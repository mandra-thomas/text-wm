"""Independent count checks from the individual source observations."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,csv
here=Path(__file__).resolve().parent
def load(d):return json.load(gzip.open(here.parent/d/'observations.json.gz'))
for m,expected in [('gemma',(55,0,73)),('qwen',(36,0,92)),('ol',(44,2,82))]:
    settings=defaultdict(list)
    for v in load('open_31/'+m):
        if v['id'].startswith('q1b/'):
            _,_,_,_,h,arm,rate,first,entry,label,form=v['id'].split('/')
            assert arm=='bare' and v['kind']=='literal'
            settings[h,first,label,form].append(int(v['y']==(1 if rate=='18' else -1)))
    cnt=Counter(sum(x) for x in settings.values())
    assert len(settings)==128 and all(len(x)==2 for x in settings.values())
    assert (cnt[2],cnt[0],cnt[1])==expected
    print(m,cnt)
rows=load('overnight_01/fresh')
for questions in [['q1b'],['q0b','q1b']]:
    by=defaultdict(list)
    for v in rows:
        _,q,h,f,t,r,l,x,arm,d=v['id'].split('/')
        if f=='table' and q in questions:by[h].append(v['y']==int(r))
    assert len(by)==32 and all(len(z)==8*len(questions) for z in by.values())
    keep={h for h,z in by.items() if all(z)}
    cells=Counter()
    for v in rows:
        _,q,h,f,t,r,l,x,arm,d=v['id'].split('/')
        if f=='table' and q=='q1h1' and h in keep:
            cells[(int(r)==1)==(arm=='aligned'),v['y']==int(r)]+=1
    assert (len(keep),cells[True,True],cells[False,True])==((8,128,22) if len(questions)==1 else (6,96,18))
    assert sum(cells.values())==32*len(keep)
    print(questions,cells)
for row in csv.DictReader((here/'distribution.csv').open()):
    n,r,w,u,i,t,c=[int(row[k]) for k in 'N R W U invalid complete correct_complete'.split()]
    assert n==t+i and t==r+w+u and w==t+r-c
