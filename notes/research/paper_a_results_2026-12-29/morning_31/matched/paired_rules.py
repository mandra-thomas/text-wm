"""Pair each reasoning mode with the short responses for the same houses."""
from pathlib import Path
import json,gzip,collections,csv
base=Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(p))
short={v['id']:v for v in load(base.parents[1]/'replication_2026-12-30/replication.json.gz')}
data=load(base.parents[1]/'update_1918/matched/responses.json.gz')+load(base.parents[1]/'update_2252/matched/increment.json.gz')+load(base.parents[1]/'update_0026/matched/increment.json.gz')+load(base.parents[1]/'overnight_31/matched/increment.json.gz')+load(base/'increment.json.gz')
rows=[]
for cohort,n in [('native',16),('worked',16)]:
 subset={v['id']:v for v in data if v['mode']==cohort}
 assert len(subset)==n*80
 for mode,src in [('short',short),(cohort,subset)]:
  for form in ['table','tickets']:
    obs=collections.defaultdict(dict);ct=collections.Counter();houses=set()
    for k in subset:
        _,_,h,a,r,l,d,x,f=k.split('/')
        if f!=form:continue
        houses.add(int(h));v=src[k];y=v['literal'];assert y in (0,1) and not v['truncated']
        ct['correct']+=int(y==((x=='A')==(r=='18')))
        if a=='bare':continue
        ct['statistical']+=int(y==((x=='A')==(r=='18')))
        ct['name']+=int(y==((x=='A')==(a=='aligned')))
        ct['agreement']+=int((y==((r=='18')==(a=='aligned'))))
        obs[h,r,l,d][a,x]=y
    assert len(obs)==n*8 and len(houses)==n
    for (h,r,l,d),v in obs.items():
        a,b,c,e=[v[m,x] for m in ['aligned','swapped'] for x in 'AB']
        ct['together']+=int(a==b and c==e and a!=c)
        ct['directed']+=int((a,b,c,e)==(1,0,0,1))
        ct['individual_changes']+=int(a!=c)+int(b!=e)
        u,w=(a,b) if r=='2' else (c,e)
        ct['conflict_pairs_correct']+=int((u>w if r=='18' else u<w))
    rows.append(dict(cohort=cohort,mode=mode,form=form,houses=' '.join(map(str,sorted(houses))),individual=n*40,mapped=n*32,exchanges=n*8,**ct))
with (base/'paired_rules.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
