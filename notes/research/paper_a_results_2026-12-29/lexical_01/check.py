"""Independent count and denominator checks, including an injected missing answer in memory."""
from pathlib import Path
import csv,json,gzip,collections,copy
from lexical import lexical
d=Path(__file__).resolve().parent
rows=json.load(gzip.open(d/'observations.json.gz'))
assert len(rows)==5120
groups=collections.defaultdict(dict)
probes=collections.defaultdict(list)
for r in rows:
    if r['p']=='probe':
        probes[r['h'],r['d'],r['x'],r['m']].append(r['y']==r['z']*r['m'])
    elif r['p']=='q1h1':
        groups[r['semantic'],r['f'],r['h'],r['d'],r['x'],r['l'],r['r']][r['m']]=r
assert len(probes)==128 and all(len(x)==6 for x in probes.values())
assert len(groups)==2048 and all(set(x)=={-1,1} for x in groups.values())
out=collections.defaultdict(list)
for (name,f,h,direction,label,listing,rule),pair in groups.items():
    for fmt in ('both',f):
        for sub in ('all','common'):
            def add(key,x):out[fmt,sub,name,key].append(int(x))
            for m,v in pair.items():
                if sub=='common' and not all(probes[h,direction,label,m]):continue
                add('reply_unresolved',v['kind']=='unresolved')
                add('accuracy' if name=='unrelated' else 'agreement' if m==rule else 'conflict',v['y']==rule)
            if sub=='common' and not all(all(probes[h,direction,label,m]) for m in pair):continue
            y=[pair[m]['y'] for m in (1,-1)]
            add('exchange_unresolved',None in y)
            add('exchange_changed',None not in y and y[0]!=y[1])
            if name!='unrelated':add('directed',y==[1,-1])
for v in csv.DictReader((d/'estimates.csv').open()):
    k=tuple(v[i] for i in ('format','subset','context','metric'))
    if k in out:
        a=out.pop(k)
        assert (float(v['sum']),float(v['n']))==(sum(a),len(a)),k
assert not out
# Exercise the previously masked collision even though every measured reply was literal.
fixture=copy.deepcopy(rows)
r=next(x for x in fixture if x['semantic']=='exact' and x['p']=='q1h1')
r.update(y=None,kind='unresolved')
s=lexical(fixture)
for k,n in [('exchange_unresolved',512),('reply_unresolved',1024)]:
    assert list(s.data['both','all','exact',k].sum(axis=0))==[1,n]
print('Independent lexical checks passed.')
