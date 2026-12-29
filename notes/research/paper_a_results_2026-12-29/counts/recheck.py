"""Stand-alone cross-checks in integer arithmetic. No NumPy or analysis code needed for contrasts."""
import collections,csv,json,gzip,itertools,statistics
from pathlib import Path
from verify_counts import replay
root=Path(__file__).parent
source=json.load(gzip.open(root/'scores.json.gz'))
for p in sorted(root.glob('integrated-*.json.gz')):source+=json.load(gzip.open(p))
verified=json.loads((root/'verified.json').read_text())
old=collections.defaultdict(dict);cells=collections.defaultdict(dict)
subset={r[2] for r in source if r[0]=='reverse_card'}
for st,m,i,b,a,o,d,l,c,p,s,y,n,g in source:
    v=round(round(y,6)*1e6)-round(round(n,6)*1e6)
    assert v==s
    if st in verified and l in 'FRN':old[st,m,a][i,o,dict(F=18,R=2,N=10)[l],c,p]=v
    if st in ['original','reverse_card'] and i in subset and a!='bare':st='historical16'
    if st in ['historical16','integrated32','glossary_exact','factorial32']:
        x=cells[st,m,i,l];key=a,o,d,c,p;assert key not in x;x[key]=v
z=replay(old)
for st,models in verified.items():
    for m in models:assert z[st][m]==verified[st][m]
def records(f):return list(csv.DictReader((root/f).open()))
for r in records('rankings.csv'):
    if r['panel']=='requests96' and r['model']=='olmo':
        x=z['requests96']['olmo']['request'][r['listing'].replace('mean','average')]
        assert [int(r[k]) for k in ('joint','corrected','restored','damaged')]==[x['raw']['joint'],x['centered']['joint'],x['restored'],x['damaged']]
out=collections.defaultdict(list)
for (st,m,i,l),row in cells.items():
    assert len(row)==32
    for term in ('1','m','o','d','mo','md','od','mod'):
        total=0
        for (arm,o,d,c,p),v in row.items():
            signs=[c=='A',p=='s']
            if 'm' in term:signs.append(arm=='aligned')
            if 'o' in term:signs.append(o=='A')
            if 'd' in term:signs.append(d=='A')
            total+=(-1)**signs.count(False)*v
        out[st,m,term,l].append(total)
def coef(st,m,t,l):return statistics.mean(out[st,m,t,l])/16e6
for r in records('factorial.csv'):
    a=r['panel'],r['model'],r['term']
    for l in 'FRNUL':
        if r.get(l):assert abs(coef(*a,l)-float(r[l]))<1e-10
    for typ,sgn in [('M',1),('O',-1)]:assert abs(float(r[typ])-(coef(*a,'F')+sgn*coef(*a,'R'))/2)<1e-10
for r in records('mapping.csv'):
    if r['entry']==r['listing']=='mean' and r.get('residual'):
        a=r['panel'],r['model'],'m'
        assert abs(float(r['residual'])-sum(s*coef(*a,l) for s,l in zip([1,1,-1,-1],'FRUL'))/2)<1e-10
print('Independent checks passed for archived outcomes, OLMo and',len(cells),'house-by-law factorial cells.')
