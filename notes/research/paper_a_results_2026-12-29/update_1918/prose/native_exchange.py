"""The first four Gemma native batches, matched to short replies. No model calls."""
import sys,importlib.util,gzip,json,csv,collections
from pathlib import Path
root=Path(__file__).resolve().parent
results=root.parents[1]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,results/path/(name+'.py'))
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ex=module('exchange','reasoning_2026-12-30')
base=results/'checkpoint_0520'
def load(f):return json.load(gzip.open(f))
prior=[v for v in load(base/'gemma-comparative.json.gz') if v['mode']!='worked']+load(results/'strict_baseline/native_increment.json.gz')+load(results/'cross_family/native_increment.json.gz');batch=load(root/'gemma-comparative.json.gz')
assert len(batch)==160 and {v['shard'] for v in batch}=={'native-gemma-03'}
allrows=prior+batch
assert len(set(r['id'] for r in allrows))==len(allrows)==3200
def write(name,rows):
 if not rows:return
 with (root/('native_'+name+'.csv')).open('w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
from collections import defaultdict
config=json.load(open(root/'gemma-config.json'))
d=defaultdict(dict);hashes={};houses=defaultdict(set)
for r in allrows:
 k=ex.ids(r);mode=r['mode'];houses[mode].add(k[0])
 assert hashes.setdefault(k,r['message_hash'])==r['message_hash']
 d[mode+'_exact'][k]=ex.readout(r,config['candidates'],True)['score']
 for nm,x in ex.readout(r,config['candidates']).items():d[mode+'_'+nm][k]=x
assert len(houses['native'])==16 and houses['native']<=houses['short']
out=[];report={}
for cohort,hs in [('all16',houses['native']),('increment',{ex.ids(r)[0] for r in batch})]:
 assert all(sum(ex.ids(r)[0]==h and r['mode']=='native' for r in allrows)==40 for h in hs)
 info=report[cohort]={'houses':sorted(hs),'blocks':sorted({h//4 for h in hs})}
 for p in ['individual','average',*ex.orders]:
    endpoints={}
    for name,v in sorted(d.items()):
        z,f,j=ex.measure(v,hs,p);endpoints[name]=(f,j)
        out.append(dict(cohort=cohort,presentation=p,readout=name,**z))
    for kind in ['exact','literal']:
        f,j=endpoints['native_'+kind];bf,bj=endpoints['short_'+kind]
        info[p+'/'+kind]=dict(directed=ex.compare(bf,f))
        for arm in ex.arms:info[p+'/'+kind][arm]=ex.compare({k:v for k,v in bj.items() if k[-1]==arm},{k:v for k,v in j.items() if k[-1]==arm})
write('exchange',out)
ex.save(root/'native_effects.json',report)
