import json, glob, collections, numpy as np
R='/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/research_2026-12'
E=f'{R}/ESp/scores'
def load(path, order=False):
    d=collections.defaultdict(dict); seq=[]
    for l in open(path):
        try: x=json.loads(l)
        except ValueError: continue
        if x.get('tag_mode','none')!='none': continue
        if x['probe_id'] not in d: seq.append(x['probe_id'])
        d[x['probe_id']][x['role']]=x['L_full']
    return d, seq
def src(plat,key):
    if plat=='qwen': return f'{R}/DR3/runs/D/{key}/scores_final.jsonl'
    if plat=='olmo7': return f'{R}/W8d/run1/runs/OLMo-2-1124-7B/{key}/scores_final.jsonl'
    return f'{R}/B2/runs/OLMo-2-0425-1B/{key}/scores_final.jsonl'
def stats_(a,b):
    d=np.asarray(a)-np.asarray(b)
    return dict(med=float(np.median(np.abs(d))),p95=float(np.percentile(np.abs(d),95)),r=float(np.corrcoef(a,b)[0,1]),mean=float(np.mean(d)))
def ok(s): return s['med']<=0.25 and s['p95']<=1.0 and s['r']>=0.99 and abs(s['mean'])<=0.15
grp=collections.defaultdict(lambda: [0,0,0,0]); fails=[]; commits=set(); mism=0; pred=[]
for chk in sorted(glob.glob(f'{E}/*/**/check.json',recursive=True)):
    parts=chk[len(E)+1:].split('/'); plat=parts[0]; key='/'.join(parts[1:-1]); arm=plat+':'+'/'.join(parts[1:-2])
    c=json.load(open(chk)); commits.add(c['commit'])
    new,_=load(chk.replace('check.json','check_scores.jsonl')); old,seq=load(src(plat,key))
    pids=seq[:120]
    assert set(pids)==set(new), (chk, len(set(pids)&set(new)))
    gn=[new[p]['aligned']-new[p]['other'] for p in pids]; go=[old[p]['aligned']-old[p]['other'] for p in pids]
    ln=[new[p][r] for p in pids for r in ('aligned','other','neutral')]; lo=[old[p][r] for p in pids for r in ('aligned','other','neutral')]
    sg=stats_(gn,go); sl=stats_(ln,lo)
    for k,kk in (('med','median_abs'),('p95','p95_abs'),('r','pearson'),('mean','mean')):
        if abs(sg[k]-c['goal'][kk])>1e-6 or abs(sl[k]-c['lines'][kk])>1e-6: mism+=1
    if ok(sg)!=c['goal']['pass'] or ok(sl)!=c['lines']['pass'] or (ok(sg) and ok(sl))!=c['pass']: mism+=1000
    g=grp[arm]; g[0]+=1; g[1]+= (not c['pass']); g[2]+=(not c['goal']['pass']); g[3]+=(not c['lines']['pass'])
    if not c['pass']: fails.append((arm,parts[-2],sg,sl))
    # mechanism formula
    go=np.array(go); dg=np.array(gn)-go
    pr=np.sqrt(go.var(ddof=1)/(go.var(ddof=1)+dg.var(ddof=1))); pred.append(abs(pr-sg['r']))
print('commits',commits,'mismatches',mism)
for k,v in sorted(grp.items()): print(k,v)
for a,s,sg,sl in fails: print(a,s,'goal med %.3f p95 %.3f r %.4f mean %+.4f | line med %.3f p95 %.3f r %.5f mean %+.4f'%(sg['med'],sg['p95'],sg['r'],sg['mean'],sl['med'],sl['p95'],sl['r'],sl['mean']))
pred=np.array(pred); print('formula |pred-obs| <=0.001: %d of %d; max %.4f'%((pred<=0.001).sum(),len(pred),pred.max()))
