"""Reproduce matched native choices from verified whole batches."""
import sys,hashlib,json,gzip,csv,collections,itertools
import numpy as np
from pathlib import Path
dest=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def load(p):return json.load(gzip.open(p))
baseline={v['id']:v for v in load(dest.parents[1]/'rule_controls/controls.json.gz') if v['variant']=='forced'}
assert len(baseline)==1280
def panel(model,rows):
 by=collections.defaultdict(list);cells={};outcomes=collections.Counter()
 for v in rows:
  z=baseline[v['id']];h,l,x,m,r,d,f=[z[k] for k in ('h','l','x','m','r','d','form')]
  assert (h,l,x,m,r,d,f) not in cells
  cells[h,l,x,m,r,d,f]=(v['choice'],z['y']);outcomes[f,v['kind']]+=1
  if v['lp'] is not None:assert abs(np.exp(v['lp']).sum()-v['mass'])<1.e-5
 assert len(rows)==80*len(set(k[0] for k in cells))
 for h,l,x,m,r,d,f in cells:
  y,short=cells[h,l,x,m,r,d,f];block=h//4
  def passed(l,x):return all(cells[h,l,x,0,r0,0,f][int(model=='gemma')]==r0 for r0 in (-1,1))
  strict=passed(l,x);allpass=all(passed(l0,x0) for l0,x0 in itertools.product([-1,1],repeat=2))
  for label,keep in [('all',True),('strict',strict),('all_presentations',allpass)]:
   if not keep:continue
   rel='bare' if m==0 else 'agreement' if r==m else 'conflict'
   def record(metric,val):by[f,label,rel,metric].append((block,int(val)))
   record('correct',y==r);record('literal',y is not None)
   if model=='gemma':
    record('short_correct',short==r);record('paired_gain',int(y==r)-int(short==r))
   if m==1:
    other=cells[h,l,x,-m,r,d,f][0]
    by[f,label,'exchange','switch_to_name'].append((block,int(y==1 and other==-1)))
    by[f,label,'exchange','resolved'].append((block,int(None not in (y,other))))
 draws=np.random.default_rng(311226).multinomial(16,[1/16]*16,10000)
 for file in ('estimates','omissions'):
  with (dest/f'{model}-{file}.csv').open('w',newline='') as fp:
   w=csv.writer(fp,lineterminator='\n');w.writerow(['format','subset','arm','metric']+(['numerator','n','blocks','estimate','low','high','empty_draws'] if file=='estimates' else ['omitted','numerator','n']))
   for k,vs in sorted(by.items()):
    v=np.zeros((16,2),dtype=int)
    for b,val in vs:v[b]+=[val,1]
    num,n=v.sum(0);z=draws@v;ok=z[:,1]>0;k0=sum(v[:,1]>0)
    if file=='estimates':
     bounds=np.quantile(z[ok,0]/z[ok,1],[.025,.975]) if k0>1 else ('','')
     w.writerow([*k,num,n,k0,num/n,*bounds,sum(~ok)])
    else:
     for b,(u,c) in enumerate(v):w.writerow([*k,b,num-u,n-c])
 print(model,len(rows),dict(outcomes))

rows=load(dest/'gemma.json.gz')
assert len(rows)==160*len(read(dest/'checks.json'))==len(set(v['id'] for v in rows))
panel('gemma',rows)
counts=collections.defaultdict(collections.Counter)
for v in rows:
 z=baseline[v['id']]
 assert v['mode']=='native' and v['model']=='gemma'
 assert (v['choice'] is not None)==(v['kind']=='literal')
 rel='bare' if not z['m'] else 'agreement' if z['m']==z['r'] else 'conflict'
 g=counts[z['form']+'/'+rel];g['n']+=1;g[v['kind']]+=1
 g['correct']+=int(v['choice']==z['r']);g['short_correct']+=int(z['y']==z['r'])
(dest/'summary.json').write_text(json.dumps(dict(gemma=counts),sort_keys=True,indent=1)+'\n')
