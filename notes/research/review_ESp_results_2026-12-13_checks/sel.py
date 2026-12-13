import json, numpy as np
from scipy import stats, optimize
H='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-ESp/notes/research/ESp_results_posthoc/'
rec=json.load(open(H+'recompute.json')); mech=json.load(open(H+'mechanism.json'))
bk=np.array(rec['r0_LR9']['bR'])
def lb(fill):
    y=np.concatenate([bk,np.full(8,fill)]); return y.mean()-stats.t.ppf(0.975,22)*y.std(ddof=1)/np.sqrt(23)
f=optimize.brentq(lambda v: lb(v)-0.3, 0.3, 1.0); print('constant fill crossing 0.3: %.3f'%f)
# mixed: some seeds at exact 1, rest at 0.22 (kept mean)
for k in range(9):
    y=np.concatenate([bk,np.full(k,1.0),np.full(8-k,bk.mean())]); print(k,'at 1.0 -> lb %.3f'%(y.mean()-stats.t.ppf(0.975,22)*y.std(ddof=1)/np.sqrt(23)))
# selection by SD
sd={x['seed']:x['sd_goal'] for x in mech if x['plat']=='qwen' and x['arm']=='r0_LR9'}
A=dict(zip(rec['r0_LR9']['seeds'],rec['r0_LR9']['A']))
ks=[s for s in sd if s in A]; ds=[s for s in sd if s not in A]
x=np.array([sd[s] for s in ks]); y=np.array([A[s] for s in ks])
fit=stats.linregress(x,y); print('kept: A = %.3f + %.3f*SD, r %.2f p %.2f'%(fit.intercept,fit.slope,fit.rvalue,fit.pvalue))
pred=fit.intercept+fit.slope*np.array([sd[s] for s in ds]); print('SD-imputed dropped mean %.3f; 23-seed mean %.3f (primary 15-seed %.3f)'%(pred.mean(),np.concatenate([y,pred]).mean(),y.mean()))
print('dropped SD range %.3f-%.3f kept SD range %.3f-%.3f'%(min(sd[s] for s in ds),max(sd[s] for s in ds),x.min(),x.max()))
