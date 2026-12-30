"""Complete native houses only, with identical short counterparts and aligned answer pairs."""
from pathlib import Path
import json,gzip,collections,csv
base=Path(__file__).resolve().parent
def load(p):return json.load(gzip.open(p))
short={v['id']:v for v in load(base.parents[1]/'replication_2026-12-30/replication.json.gz')}
native={v['id']:v for v in load(base/'responses.json.gz') if v['mode']=='native'}
assert len(native)==160
rows=[]
for mode,src in [('short',short),('native',native)]:
 for form in ['table','tickets']:
    obs=collections.defaultdict(dict);ct=collections.Counter();houses=set()
    for k in native:
        _,_,h,a,r,l,d,x,f=k.split('/')
        if f!=form:continue
        houses.add(int(h));v=src[k];y=v['literal'];assert y in (0,1) and not v['truncated']
        ct['correct']+=int(y==((x=='A')==(r=='18')))
        if a=='bare':continue
        ct['statistical']+=int(y==((x=='A')==(r=='18')))
        ct['name']+=int(y==((x=='A')==(a=='aligned')))
        ct['agreement']+=int(y==((r=='18')==(a=='aligned')))
        obs[h,r,l,d][a,x]=y
    assert len(obs)==16 and len(houses)==2
    for (h,r,l,d),v in obs.items():
        a,b,c,e=[v[m,x] for m in ['aligned','swapped'] for x in 'AB']
        ct['together']+=int(a==b and c==e and a!=c)
        ct['directed']+=int((a,b,c,e)==(1,0,0,1))
        ct['individual_changes']+=int(a!=c)+int(b!=e)
        u,w=(a,b) if r=='2' else (c,e)
        ct['conflict_pairs_correct']+=int((u>w if r=='18' else u<w))
    rows.append(dict(mode=mode,form=form,houses=' '.join(map(str,sorted(houses))),individual=80,mapped=64,exchanges=16,**ct))
with (base/'paired_rules.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
