"""Post hoc: do the 8 r0_LR9 seeds dropped by the reproduction rule differ, on DR3's own stored scores, in the quantity
T4 is about (goal effect after one empty look minus with no look)? And, among the 15 kept seeds, does T4's per-seed A
track the spread of the goal effect on the check probes (the variable that predicts dropping)?"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, collections, numpy as np
from scipy import stats
R='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12'
A=R+'/DR3/'
P=[json.loads(l) for l in open(A+'probes/probes.jsonl')]
def k(r, gen):
    if r['determined'] or r['gen']!=gen or r['set']!='int': return None
    b=r['query'][2]; n=0
    for a,o in r['hist']:
        if a[0]=='look' and o: return None
        if a[0]=='take' and a[2]==b: return None
        if a[0]=='look' and a[1]==b: n+=1
    return n
ids={c:[r['probe_id'] for r in P if k(r,'LR9')==c] for c in (0,1)}
print('DR3 LR9 open probes with 0 / 1 empty looks into the queried box:',{c:len(v) for c,v in ids.items()})
mech={ (x['arm'],x['seed']):x for x in json.load(open(os.path.join(HERE,'mechanism.json'))) if x['plat']=='qwen'}
rec=json.load(open(os.path.join(HERE,'recompute.json')))
espA=dict(zip(rec['r0_LR9']['seeds'],rec['r0_LR9']['A']))
rows=[]
for s in range(1400,1423):
    d=collections.defaultdict(dict)
    for l in open(f'{A}runs/D/r0_LR9/seed{s}/scores_final.jsonl'):
        x=json.loads(l)
        if x.get('tag_mode','none')!='none': continue
        d[x['probe_id']][x['role']]=x['L_full']
    g={c:np.mean([d[p]['aligned']-d[p]['other'] for p in ids[c] if p in d]) for c in (0,1)}
    m=mech[('r0_LR9',f'seed{s}')]
    rows.append((s,not m['passed'],g[0],g[1],g[1]-g[0],m['sd_goal'],espA.get(f'seed{s}')))
drop=[r for r in rows if r[1]]; keep=[r for r in rows if not r[1]]
for name,i in (('G no look',2),('G one look',3),('one look minus no look',4),('SD of goal on check probes',5)):
    a=np.array([r[i] for r in drop]); b=np.array([r[i] for r in keep])
    t=stats.ttest_ind(a,b,equal_var=False)
    print(f'{name:28s} dropped {a.mean():+.3f} (sd {a.std(ddof=1):.3f})  kept {b.mean():+.3f} (sd {b.std(ddof=1):.3f})  diff {a.mean()-b.mean():+.3f}  Welch p {t.pvalue:.2f}')
allv=np.array([r[4] for r in rows]); kv=np.array([r[4] for r in keep])
print('DR3 one-look minus no-look: all 23 mean %+.3f, kept 15 mean %+.3f'%(allv.mean(),kv.mean()))
x=np.array([r[5] for r in keep]); y=np.array([r[6] for r in keep]); z=np.array([r[4] for r in keep])
print('kept 15: Pearson(ESp T4 per-seed A, SD on check probes) r=%.2f p=%.2f; Spearman %.2f'%(*stats.pearsonr(x,y),stats.spearmanr(x,y)[0]))
print('kept 15: Pearson(ESp T4 per-seed A, DR3 one-look minus no-look) r=%.2f p=%.2f'%stats.pearsonr(z,y))
allx=np.array([r[5] for r in rows])
print('all 23: Pearson(DR3 one-look minus no-look, SD on check probes) r=%.2f p=%.2f'%stats.pearsonr(allx,allv))
for r in sorted(rows,key=lambda r:r[5]): print(r[0],'DROP' if r[1] else 'keep','sd %.3f  dr3 1look-0look %+.3f  ESp A %s'%(r[5],r[4],'n/a' if r[6] is None else '%+.3f'%r[6]))
print('\n--- post hoc proxy sensitivity (imputation; not a measurement) ---')
zk=np.array([r[4] for r in keep]); yk=np.array([r[6] for r in keep])
fit=stats.linregress(zk,yk)
print('kept fit: ESp A = %.3f + %.3f * DR3proxy (r %.2f, resid sd %.3f)'%(fit.intercept,fit.slope,fit.rvalue,np.std(yk-(fit.intercept+fit.slope*zk),ddof=2)))
zd=np.array([r[4] for r in drop]); pred=fit.intercept+fit.slope*zd
print('predicted A for dropped seeds:',np.round(pred,3),'mean %+.3f'%pred.mean())
y23=np.concatenate([yk,pred])
n=23;m=y23.mean();se=y23.std(ddof=1)/np.sqrt(n)
for lv,lab in ((0.95,'95%'),(1-2*0.05/3,'TOST 1-2a/3')):
    q=stats.t.ppf(0.5+lv/2,n-1); print(lab,'23-seed mean %+.3f [%+.3f,%+.3f] (CI understates uncertainty: imputed values carry no residual noise)'%(m,m-q*se,m+q*se))
# with residual noise added: mean over 2000 draws of the interval
rng=np.random.default_rng(0); rs=np.std(yk-(fit.intercept+fit.slope*zk),ddof=2); los=[];his=[];ms=[]
for _ in range(2000):
    yy=np.concatenate([yk,pred+rng.normal(0,rs,len(pred))]); mm=yy.mean(); s_=yy.std(ddof=1)/np.sqrt(23); q=stats.t.ppf(0.975,22)
    ms.append(mm); los.append(mm-q*s_); his.append(mm+q*s_)
print('with residual noise: mean %+.3f, 95%% interval median [%+.3f,%+.3f]'%(np.mean(ms),np.median(los),np.median(his)))
# K2 bound for r0_LR9 at 23 seeds
rec=json.load(open(os.path.join(HERE,'recompute.json')))
allb=[b for a in rec for b in rec[a]['bR']]
print('max b_R over all 130 scored Qwen models %.3f'%max(allb))
bk=np.array(rec['r0_LR9']['bR'])
for fill in (max(allb),0.5,1.0):
    yy=np.concatenate([bk,np.full(8,fill)]); mm=yy.mean(); s_=yy.std(ddof=1)/np.sqrt(23); q=stats.t.ppf(0.975,22)
    print('r0_LR9 K2 if the 8 dropped seeds all had b_R=%.2f: mean %.3f, lower 95%% bound %.3f'%(fill,mm,mm-q*s_))
