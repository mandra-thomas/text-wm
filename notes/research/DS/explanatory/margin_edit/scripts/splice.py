import gzip,json,sys,random
from pathlib import Path
import numpy as np
W=Path(sys.argv[1]); sys.path.insert(0,str(W))
from wf.research.ds_pa.analyze_dspa import load_scores,_get_score
A=Path(sys.argv[2])
conf=[s for s in (json.loads(l) for l in gzip.open(W/'data/ds_pa/depdag_v1.jsonl.gz','rt')) if s['partition']=='confirmatory']
games=sorted({s['game_id'] for s in conf}); G=len(games)
for name,scd,met in [('yesno',A/'conf_depdag/qwen3.5-9b',W/'notes/research/DS/dsq_depdag/metrics.json'),('B1',A/'outcome_b1/qwen3.5-9b',W/'notes/research/DS/outcome_fmt_b1/metrics.json')]:
    m=json.load(open(met))['qwen3.5-9b']; tb=m['calibration']['blind']['tau_fpr10']; ta=m['calibration']['aware']['tau_fpr10']
    sc=load_scores([scd],'qwen3.5-9b')
    rows=[]
    for s in conf:
        Lb=np.array([_get_score(sc,s['state_id'],c['cand_id'],c['action'],'blind') for c in s['cands']])
        La=np.array([_get_score(sc,s['state_id'],c['cand_id'],c['action'],'aware') for c in s['cands']])
        rows.append((s['game_id'],Lb,La,np.array([bool(c['works']) for c in s['cands']]),np.array([bool(c['useful']) for c in s['cands']])))
    def pick(z):
        for i,v in enumerate(z):
            if np.isfinite(v) and v>0: return i
        return 0
    def policy(fn):
        per={g:0 for g in games}; n=0
        for g,Lb,La,w,u in rows:
            z,k=fn(Lb,La,w,u); n+=k; per[g]+= int(not w[pick(z)])
        return per,n
    arms={
     'blind': lambda Lb,La,w,u:(Lb-tb,0),
     'aware': lambda Lb,La,w,u:(La-ta,0)}
    preds={'supp_useful':lambda Lb,La,w,u: u&(Lb>tb)&~(La>ta),
           'supp_works_notuseful':lambda Lb,La,w,u: w&~u&(Lb>tb)&~(La>ta),
           'supp_works_all':lambda Lb,La,w,u: w&(Lb>tb)&~(La>ta),
           'inflated_fail':lambda Lb,La,w,u: ~w&(La>ta)&~(Lb>tb)}
    for pn,p in preds.items():
        arms[pn+'|raw@tau_aware']=(lambda p: lambda Lb,La,w,u:(np.where(p(Lb,La,w,u),Lb,La)-ta,int(p(Lb,La,w,u).sum())))(p)
        arms[pn+'|margin']=(lambda p: lambda Lb,La,w,u:(np.where(p(Lb,La,w,u),Lb-tb,La-ta),int(p(Lb,La,w,u).sum())))(p)
    res={k:policy(f) for k,f in arms.items()}
    aw=res['aware'][0]; bl=res['blind'][0]
    rng=random.Random(11); boots=[[rng.choice(games) for _ in games] for _ in range(2000)]
    def ci(per,ref):
        d={g:per[g]-ref[g] for g in games}; v=sorted(sum(d[g] for g in b)/G for b in boots); return sum(d.values())/G,v[50],v[1949]
    print(f'== {name} tau_b={tb} tau_a={ta} G={G} blind fail/ep {sum(bl.values())/G:.3f} aware {sum(aw.values())/G:.3f}')
    for k,(per,n) in res.items():
        if k in('blind','aware'): continue
        e,lo,hi=ci(per,aw)
        # how many restored candidates are still rejected at tau_aware in raw space
        print(f'{k:36s} n={n:4d} fail/ep {sum(per.values())/G:.3f}  delta vs aware {e:+.3f} [{lo:+.3f},{hi:+.3f}]')
    still=sum(int(((u&(Lb>tb)&~(La>ta))&~(Lb>ta)).sum()) for g,Lb,La,w,u in rows); tot=sum(int((u&(Lb>tb)&~(La>ta)).sum()) for g,Lb,La,w,u in rows)
    print(f'  suppressed-useful candidates whose copied blind score is still <= tau_aware: {still} of {tot}')
