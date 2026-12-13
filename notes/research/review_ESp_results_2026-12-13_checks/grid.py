import json, glob, collections, numpy as np, sys
R='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12'
E=f'{R}/ESp/scores'
def load(path):
    d=collections.defaultdict(dict)
    for l in open(path):
        try: x=json.loads(l)
        except ValueError: continue
        if x.get('tag_mode','none')!='none': continue
        d[x['probe_id']][x['role']]=x
    return d
def src(plat,key):
    if plat=='qwen': return f'{R}/DR3/runs/D/{key}/scores_final.jsonl'
    if plat=='olmo7': return f'{R}/W8d/run1/runs/OLMo-2-1124-7B/{key}/scores_final.jsonl'
    return f'{R}/B2/runs/OLMo-2-0425-1B/{key}/scores_final.jsonl'
def ongrid(v,step): v=np.asarray(v); return np.mean(np.abs(v/step-np.round(v/step))<0.04)
agg=collections.defaultdict(lambda: collections.defaultdict(list))
permodel=[]
for chk in sorted(glob.glob(f'{E}/*/**/check.json',recursive=True)):
    parts=chk[len(E)+1:].split('/'); plat=parts[0]; key='/'.join(parts[1:-1]); arm='/'.join(parts[1:-2])
    new=load(chk.replace('check.json','check_scores.jsonl')); old=load(src(plat,key))
    pids=list(new)[:]
    nv=[new[p][r]['L_full'] for p in pids for r in ('aligned','other','neutral')]
    ov=[old[p][r]['L_full'] for p in pids for r in ('aligned','other','neutral')]
    ns=[new[p][r]['logp_succ'] for p in pids for r in ('aligned','other','neutral')]
    os_=[old[p][r]['logp_succ'] for p in pids for r in ('aligned','other','neutral')]
    a=agg[(plat,arm)]
    a['new25'].append(ongrid(nv,0.25)); a['old25'].append(ongrid(ov,0.25))
    a['new125'].append(ongrid(nv,0.125)); a['old125'].append(ongrid(ov,0.125))
    a['news'].append(ongrid(ns,0.25)); a['olds'].append(ongrid(os_,0.25))
    d=np.array(nv)-np.array(ov); nz=np.abs(d[np.abs(d)>1e-6])
    a['linechg'].append(np.mean(np.abs(d)>1e-6))
    a['nzvals'].extend(list(np.round(nz,4)))
for k,v in sorted(agg.items()):
    c=collections.Counter(v['nzvals']).most_common(4)
    print(k, 'rescored L on .25 grid %.2f-%.2f | stored %.2f-%.2f | on .125 rescored %.2f stored %.2f | logp_succ .25 new %.2f old %.2f | line values changed %.3f | common |line diffs| %s'%(
      min(v['new25']),max(v['new25']),min(v['old25']),max(v['old25']),np.mean(v['new125']),np.mean(v['old125']),np.mean(v['news']),np.mean(v['olds']),np.mean(v['linechg']),c))
allq=[x for k,v in agg.items() if k[0]=='qwen' for x in v['new25']]
print('qwen rescored on .25 grid: mean %.3f, median %.3f, 10th-90th pct %.2f-%.2f, min %.2f max %.2f'%(np.mean(allq),np.median(allq),np.percentile(allq,10),np.percentile(allq,90),min(allq),max(allq)))
