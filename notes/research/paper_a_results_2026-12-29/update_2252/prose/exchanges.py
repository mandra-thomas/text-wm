"""Evaluate matched dictionary exchanges on cumulative count-prose cohorts."""
import csv,sys,gzip,json,collections
from pathlib import Path
p=Path(__file__).resolve().parent
o=p.parents[1]
sys.path.insert(0,str(o/'reasoning_2026-12-30'))
import exchange as ex
def load(f):return json.load(gzip.open(f))
out=[];effects={}
for model in ['gemma','qwen']:
 name=model+'-comparative.json.gz'
 prior=load(o/'checkpoint_0520'/name)
 additions=['strict_baseline/native_increment','cross_family/native_increment'] if model=='gemma' else ['fresh_formats/native_increment','replication_2026-12-30/native_increment','fresh_formats/worked']
 for rel in additions:prior+=load(o/(rel+'.json.gz'))
 prior+=load(o/'update_1918/prose'/name)+load(p/name)
 assert len({r['id'] for r in prior})==len(prior)
 cand=json.loads((p/(model+'-config.json')).read_bytes())['candidates']
 sets=collections.defaultdict(set);d=collections.defaultdict(dict);msg={}
 for r in prior:
    k=ex.ids(r);mode=r['mode'];sets[mode].add(k[0])
    if mode!='worked':assert msg.setdefault(k,r['message_hash'])==r['message_hash']
    d[mode,'literal'][k]=r['literal']
    if mode!='worked':d[mode,'exact'][k]=ex.readout(r,cand,True)['score']
 for cohort in ('native','worked'):
    hs=sets[cohort];assert hs<=sets['short']
    for pres in ['individual','average',*ex.orders]:
        for kind in (['exact','literal'] if cohort=='native' else ['literal']):
            flags=[]
            for m in ['short',cohort]:
                z,f,j=ex.measure(d[m,kind],hs,pres);flags.append(f)
                out.append(dict(model=model,cohort=cohort,presentation=pres,mode=m,readout=kind,**z))
            effects['/'.join([model,cohort,pres,kind])]=ex.compare(*flags)
 # Locate every residual native directed score switch using the unrounded candidate log probabilities.
 residual=[]
 for h in sorted(sets['native']):
  for l,e in ex.orders:
     for rule in [18,2]:
         keys=[(h,arm,l,e,c,rule) for arm in ('aligned','swapped') for c in 'AB']
         a,b,c,g=[d['native','exact'][k] for k in keys]
         if a>b and c<g:
             residual.append(dict(model=model,house=h,listing=l,entry=e,rule=rule,
              aligned_gap=(a-b)/(2**149),swapped_gap=(c-g)/(2**149),
              literal_A_B_aligned_swapped=' '.join('Yes' if d['native','literal'][k] else 'No' for k in keys)))
 assert len(residual)==(2 if model=='qwen' else 0)
 if residual:ex.write(p/'residual.csv',residual)
ex.write(p/'exchanges.csv',out)
ex.save(p/'exchange_changes.json',effects)
