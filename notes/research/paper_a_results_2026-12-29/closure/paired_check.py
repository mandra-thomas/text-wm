"""Verify technically recovered panels separately from historical qualification."""
import json,gzip,hashlib,sys,collections
from pathlib import Path
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
p=Path(sys.argv[1])/'paired28_ice'
out={}
for m in ['gemma','olmo']:
 panels=collections.defaultdict(dict)
 rows=list(map(json.loads,gzip.open(p/f'snapshot/{m}.jsonl.gz')))
 assert len({r['id'] for r in rows})==len(rows)
 for r,rec in zip(rows,map(json.loads,open(p/f'retrieved/{m}/{m}.jsonl')),strict=True):
    v=rec['value']
    assert digest(v)==rec['sha256'] and digest(r)==v['row_hash'] and r['id']==v['id']
    assert v['repeat']==v['logprobs']
    if r['pol'] not in ['s','f']:continue
    k=tuple(r[x] for x in ['family','first','rule','cue','pol'])
    assert k not in panels[r['panel']]
    a,b=v['logprobs'];panels[r['panel']][k]=round(1e6*a)-round(1e6*b)
 out[m]={'records':len(rows),'panels':{}}
 for panel,c in panels.items():
    ids=sorted(set(t[0] for t in c))
    z=out[m]['panels'][panel]={'n':len(ids)}
    dual=len(c)==24*len(ids)
    for order in (['A','B','average'] if dual else ['given']):
        def gap(i,r):
            return sum(c[j,o,n,t,q]*(1 if (t=='A')==(q=='s') else -1) for j,o,n,t,q in c if j==i and n==r and order in [o,'average','given'])
        values=[(gap(i,18),gap(i,2)) for i in ids]
        z[order]=dict(joint=sum(f>0>r for f,r in values),reversed=sum(r<0 for f,r in values),favorable=sum(f>0 for f,r in values))
print(json.dumps(out,indent=1))
