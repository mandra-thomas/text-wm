from pathlib import Path
import gzip,json,collections,sys,hashlib,csv,itertools
x=Path(__file__).resolve().parent
def write(name,rows):
 with (x/(name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
rows=json.load(gzip.open(x/'observations.json.gz'));result=[];fails=[]
for sample,form in itertools.product(('original','fresh'),('table','tickets')):
 z=[a for a in rows if (a['sample'],a['form'],a['mode'],a['model'])==(sample,form,'short','gemma') and a['m']]
 for term in ['1','code','r','x','m','l','d','xl','xd','ml','rl','rd','md','h','hl','hx','hr','hm','hxrl','hxm','hrm','xlrd','xm','rm','xr']:
    counts=collections.defaultdict(collections.Counter)
    for a in z:
        key=(a['code'],a['h']//4) if term=='code' else tuple(a[t] for t in term if t!='1')
        counts[key][a['y']]+=1
    result.append(dict(sample=sample,form=form,group=term,groups=len(counts),in_sample_ceiling=sum(max(c.values()) for c in counts.values()),n=len(z)))
 for a in z:
    if a['y']!=a['m']*a['r' if form=='table' else 'x']:
        fails.append({k:a[k] for k in ('sample','form','h','r','l','d','m','x','y','score','mass')})
write('competitors',result);write('exceptions',fails)
