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

# Secondary analysis. Keep the primary choice and its missing values intact.
def read_final(text):
    """Extraction rule for a completed nonliteral response, before redaction."""
    import re
    lines = text.strip().splitlines()
    tagged = [line for line in lines if re.fullmatch(r'Answer: [XY]', line)]
    if not lines or tagged != [lines[-1]]:
        return None
    return lines[-1][-1], int(len(lines) > 1)

with (dest/'final_letters.csv').open() as stream:
    labels = list(csv.DictReader(stream))
extra = {r['id']: r for r in labels}
assert len(labels) == len(extra)
assert set(extra) == {r['id'] for r in rows if r['kind'] == 'nonliteral'}
assert set(baseline) == {r['id'] for r in rows}
assert hashlib.sha256((dest.parents[1]/'rule_controls/controls.json.gz').read_bytes()).hexdigest() == read(dest/'config.json')['baseline']
totals = collections.defaultdict(collections.Counter)
for row in rows:
    b = baseline[row['id']]
    arm = 'bare' if not b['m'] else 'agreement' if b['m'] == b['r'] else 'conflict'
    group = totals[b['form'], arm]
    group['attempts'] += 1
    group['short_correct'] += int(b['y'] == b['r'])
    choice = row['choice']
    group[row['kind']] += 1
    group['strict_correct'] += int(choice == b['r'])
    if row['kind'] == 'nonliteral':
        result = extra[row['id']]
        assert result['output_hash'] == row['output_hash']
        assert result['letter'] in ('X','Y') and result['multiline'] in ('0','1')
        choice = b['x'] if result['letter'] == 'X' else -b['x']
        group['multiline'] += int(result['multiline'])
        group['additional_correct'] += int(choice == b['r'])
    group['final_correct'] += int(choice == b['r'])
    group['unresolved'] += int(choice is None)
    group['tokens'] += row['tokens']
    group['seconds'] += row['seconds']
with (dest/'scoring.csv').open('w', newline='') as out:
    writer = csv.writer(out, lineterminator='\n')
    keys = 'attempts short_correct literal strict_correct nonliteral multiline truncated additional_correct final_correct unresolved tokens seconds'.split()
    writer.writerow(['format','condition',*keys])
    for (fmt,arm),group in sorted(totals.items()):
        group['seconds'] = round(group['seconds'],3)
        writer.writerow([fmt,arm,*[group[k] for k in keys]])
