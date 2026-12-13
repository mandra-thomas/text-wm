"""Post hoc: why the goal-effect Pearson fails. For each model, the spread (SD) of the stored goal effect on the 120
check probes, the rescoring differences, the quantization grid of the rescored values, and the Pearson."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, glob, math, collections
import numpy as np
R='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12'
E=f'{R}/ESp/scores'
def load(path):
    d=collections.defaultdict(dict)
    for l in open(path):
        try: x=json.loads(l)
        except ValueError: continue
        if x.get('tag_mode','none')!='none': continue
        d[x['probe_id']][x['role']]=x['L_full']
    return d
def src(plat,key):
    if plat=='qwen': return f'{R}/DR3/runs/D/{key}/scores_final.jsonl'
    if plat=='olmo7': return f'{R}/W8d/run1/runs/OLMo-2-1124-7B/{key}/scores_final.jsonl'
    return f'{R}/B2/runs/OLMo-2-0425-1B/{key}/scores_final.jsonl'
rows=[]
for chk in sorted(glob.glob(f'{E}/*/**/check.json',recursive=True)):
    parts=chk[len(E)+1:].split('/'); plat=parts[0]; key='/'.join(parts[1:-1])
    c=json.load(open(chk))
    new=load(chk.replace('check.json','check_scores.jsonl')); old=load(src(plat,key))
    pids=[p for p in new if all(r in new[p] for r in ('aligned','other','neutral'))]
    gn=np.array([new[p]['aligned']-new[p]['other'] for p in pids]); go=np.array([old[p]['aligned']-old[p]['other'] for p in pids])
    ln=np.array([new[p][r] for p in pids for r in ('aligned','other','neutral')]); lo=np.array([old[p][r] for p in pids for r in ('aligned','other','neutral')])
    r=np.corrcoef(gn,go)[0,1]
    assert abs(r-c['goal']['pearson'])<1e-9, (chk,r,c['goal']['pearson'])
    dg=gn-go
    rows.append(dict(plat=plat,key=key,arm='/'.join(parts[1:-2]),seed=parts[-2],passed=c['pass'],goal_pass=c['goal']['pass'],
        line_pass=c['lines']['pass'],sd_goal=float(go.std(ddof=1)),mean_goal=float(go.mean()),sd_dgoal=float(dg.std(ddof=1)),
        frac_dgoal_zero=float(np.mean(np.abs(dg)<1e-6)),r_goal=float(r),sd_line=float(lo.std(ddof=1)),
        r_line=c['lines']['pearson'], pred_r=float(math.sqrt(max(0,go.var(ddof=1))/(go.var(ddof=1)+dg.var(ddof=1))))))
json.dump(rows,open(os.path.join(HERE,'mechanism.json'),'w'),indent=1)
by=collections.defaultdict(list)
for x in rows: by[(x['plat'],x['arm'])].append(x)
print('platform arm | n fail | SD of stored goal effect (median, range) | SD of rescoring diff of goal (median) | goal Pearson range | line SD median')
for k,v in sorted(by.items()):
    sg=[x['sd_goal'] for x in v]; sd=[x['sd_dgoal'] for x in v]; rr=[x['r_goal'] for x in v]
    print(k,len(v),sum(not x['passed'] for x in v),'| %.3f (%.3f-%.3f)'%(np.median(sg),min(sg),max(sg)),'| %.3f'%np.median(sd),'| %.4f-%.4f'%(min(rr),max(rr)),'| %.2f'%np.median([x['sd_line'] for x in v]), '| mean goal %.2f'%np.median([x['mean_goal'] for x in v]))
print()
v=by[('qwen','r0_LR9')]
v.sort(key=lambda x:x['sd_goal'])
for x in v: print(x['seed'],'fail' if not x['passed'] else 'ok  ','sdgoal %.3f sd_diff %.3f r %.4f pred %.4f zero-diff %.2f'%(x['sd_goal'],x['sd_dgoal'],x['r_goal'],x['pred_r'],x['frac_dgoal_zero']))
print()
v=by[('olmo1','LR1/PR')]; v.sort(key=lambda x:x['sd_goal'])
for x in v: print(x['seed'],'fail' if not x['passed'] else 'ok  ','sdgoal %.3f sd_diff %.3f r %.4f'%(x['sd_goal'],x['sd_dgoal'],x['r_goal']))
# grid of rescored values
new=load(f'{E}/qwen/r0_LR9/seed1407/check_scores.jsonl')
vals=np.array([new[p][r] for p in new for r in new[p]])
print('rescored values quantized to 0.25 (|L - round(4L)/4| < 0.01):', np.mean(np.abs(vals*4-np.round(vals*4))<0.04))
old=load(src('qwen','r0_LR9/seed1407'))
vals=np.array([old[p][r] for p in new for r in old[p]])
print('stored values on that grid:', np.mean(np.abs(vals*4-np.round(vals*4))<0.04))
