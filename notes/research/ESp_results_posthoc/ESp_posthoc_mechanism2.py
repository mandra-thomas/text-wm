"""Post hoc: per platform and arm, how often the rescored goal effect differs from the stored one, by how much, and the
magnitude of the stored log-odds (why the reproduction Pearson fails where it does)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, glob, collections, numpy as np
R='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12'
E=f'{R}/ESp/scores'
def raw(path):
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
agg=collections.defaultdict(lambda: collections.defaultdict(list))
for chk in sorted(glob.glob(f'{E}/*/**/check.json',recursive=True)):
    parts=chk[len(E)+1:].split('/'); plat=parts[0]; key='/'.join(parts[1:-1]); arm='/'.join(parts[1:-2])
    new=raw(chk.replace('check.json','check_scores.jsonl')); old=raw(src(plat,key))
    for p in new:
        for r in ('aligned','other','neutral'):
            a=new[p][r]; b=old[p][r]; d=a['L_full']-b['L_full']
            agg[(plat,arm)]['absd'].append(abs(d)); agg[(plat,arm)]['L'].append(abs(b['L_full'])); agg[(plat,arm)]['succ'].append(abs(b['logp_succ']))
        dg=(new[p]['aligned']['L_full']-new[p]['other']['L_full'])-(old[p]['aligned']['L_full']-old[p]['other']['L_full'])
        agg[(plat,arm)]['dg'].append(abs(dg))
        agg[(plat,arm)]['set'].append(new[p]['aligned'].get('set'))
print('platform arm | share of goal diffs nonzero | median nonzero |goal diff| | p95 |goal diff| | median |stored L| | median |logp succ| | probe sets')
for k,v in sorted(agg.items()):
    dg=np.array(v['dg']); nz=dg[dg>1e-6]
    print(k,'| %.2f | %.3f | %.3f | %.2f | %.2f |'%(len(nz)/len(dg),np.median(nz) if len(nz) else 0,np.percentile(dg,95),np.median(v['L']),np.median(v['succ'])),collections.Counter(v['set']).most_common(3))
