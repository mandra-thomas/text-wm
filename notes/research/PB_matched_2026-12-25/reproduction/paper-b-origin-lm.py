"""Run from main checkout. Recompute all five primary LM comparisons from per-run metrics."""
import json
import subprocess
from statistics import fmean,stdev
from scipy.stats import t

metrics=json.loads(subprocess.check_output(['git','show','b64f560b:notes/research/LM_analysis/LM_metrics.json']))
exact=metrics['exact_excess']
assert metrics['n_runs']==250
rows={}
for i in range(6):
    def record(arm,table='per_run'):
        return metrics[table][f'qwen3-8b/{arm}/{i+3 if arm in ("P","PR") else i+1401}']
    def cost(arm):
        plan=record(arm,'planning')
        return plan['regret_line']-plan['regret_neutral']
    contrasts=[
        (record('rp1')['E']-record('rm1')['E'])/(exact['rp1']-exact['rm1']),
        record('rm1')['E']-record('r0')['E'],
        record('P')['G_retry']-record('PR')['G_retry'],
        record('rp1_LR9')['g_sighted']-record('rp1w_LR9')['g_sighted'],
        cost('rp1')-cost('r0'),
        record('rp1w_LR9')['g_unsighted']-record('r0_LR9')['g_unsighted'],
    ]
    for j,value in enumerate(contrasts,1):
        rows.setdefault('H'+str(j) if j<=5 else 'retention',[]).append(value)
out={}
for name,values in rows.items():
    avg=fmean(values)
    cut=t.ppf(.95 if name=='retention' else .975,5)*stdev(values)/6**.5
    ci=[avg-cut,avg+cut]
    level='ci90' if name=='retention' else 'ci95'
    given = metrics['sizes']['qwen3-8b']['legit_kept'] if name=='retention' else metrics['primary_8b'][name]
    assert abs(avg-given['mean'])<1e-10
    assert max(abs(a-b) for a,b in zip(ci,given[level]))<1e-9
    out[name]={'mean':avg,level:ci,'paired_values':values}
print(json.dumps(out,indent=2))
