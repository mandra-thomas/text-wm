"""Check discovery against both archived readings. Compare future estimates without pooling."""
from pathlib import Path
import sys,json,csv,gzip,collections,math
root=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader(p.open()))
def load(p):return json.load(gzip.open(p))
def results(p):return {r['metric']:r for r in read(p/'estimates.csv') if r['view']=='presentations' and r['unit']=='block'}
discovery=results(root)
earlier=json.load(open(root.parent/'checkpoint_0520/validation-results.json'))['contrasts']
for k,old in [('C','literal'),('R','score'),('interaction','literal_minus_rank')]:
 assert [float(discovery[k][j]) for j in ('estimate','low','high')]==[earlier[old]['estimate'],*earlier[old]['ci95']]
def key(z):return tuple(str(z[x]) for x in ('house','rule','listing','entry'))
idx={key(z):z for z in read(root/'presentations.csv')}
old=[r for r in load(root.parent/'categorical/exchanges.json.gz') if r['model']=='gemma' and r['form'] in ('table','tickets')]
assert len(old)==1024 and len(idx)==512
mismatch=collections.Counter();deviations=collections.defaultdict(list)
for r in old:
 z=idx[key(r)];prefix=r['form']+'_'
 for k,x in [('continuous','R'),('categorical','C'),('common_larger','move_dominant'),('gap_larger','separation_dominant')]:
    mismatch[k]+=int(int(z[prefix+x])!=r[k])
 for k,x,f in [('delta_center','move',1),('delta_gap','separation',2),('margin_aligned','aligned_H',1),('margin_swapped','swapped_H',1)]:
    deviations[k].append(abs(float(z[prefix+x])-float(r[k])/f))
print('Original winner reconstruction versus actual completion',mismatch,{k:max(v) for k,v in deviations.items()})
# Use the prose records directly, handling the bare reference only once.
raw=load(root.parent/'checkpoint_0520/gemma-comparative.json.gz')
d=collections.defaultdict(dict)
for t in raw:
 if t['mode']!='short':continue
 _,_,h,m,r,l,e,c=t['id'].split('/')
 d[h,r,l,e,m][c]=t['literal']
counts=collections.defaultdict(collections.Counter)
for (h,r,l,e,m),a in d.items():
 cond='bare' if m=='bare' else 'agreement' if (m=='aligned')==(r=='18') else 'conflict'
 counts[cond][(1 if r=='18' else -1)*(a['A']-a['B'])]+=1
assert [tuple(counts[j][i] for i in [1,-1,0]) for j in ['agreement','conflict']]==[(506,0,6),(25,76,411)]
assert counts['bare'][1]==141
print('Prose',counts)
if len(sys.argv)>1:
 p=Path(sys.argv[1]);independent=results(p)
 with (p/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['sample','metric','n','sum','estimate','low','high'])
    for name,x in [('discovery',discovery),('replication',independent)]:
        for k in x:w.writerow([name,k,*[x[k][v] for v in ('n','sum','estimate','low','high')]])
