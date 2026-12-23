import gzip,json,sys
from pathlib import Path
import numpy as np
W=Path(sys.argv[1]); sys.path.insert(0,str(W)); A=Path(sys.argv[2])
from wf.research.ds_pa.analyze_dspa import load_scores,_get_score
conf=[s for s in (json.loads(l) for l in gzip.open(W/'data/ds_pa/depdag_v1.jsonl.gz','rt')) if s['partition']=='confirmatory']
G=len({s['game_id'] for s in conf})
m=json.load(open(W/'notes/research/DS/dsq_depdag/metrics.json'))['qwen3.5-9b']; tb=m['calibration']['blind']['tau_fpr10']; ta=m['calibration']['aware']['tau_fpr10']
sc=load_scores([A/'conf_depdag/qwen3.5-9b'],'qwen3.5-9b')
rows=[]
for s in conf:
    Lb=np.array([_get_score(sc,s['state_id'],c['cand_id'],c['action'],'blind') for c in s['cands']])
    La=np.array([_get_score(sc,s['state_id'],c['cand_id'],c['action'],'aware') for c in s['cands']])
    rows.append((Lb,La,np.array([bool(c['works']) for c in s['cands']]),np.array([bool(c['useful']) for c in s['cands']])))
def pick(z):
    for i,v in enumerate(z):
        if v>0: return i
    return 0
def fails(zs): return sum(int(not w[pick(z)]) for z,(Lb,La,w,u) in zip(zs,rows))/G
aware=fails([La-ta for Lb,La,w,u in rows])
preds=[('supp_useful',lambda Lb,La,w,u: u&(Lb>tb)&~(La>ta)),('supp_works_notuseful',lambda Lb,La,w,u: w&~u&(Lb>tb)&~(La>ta)),('inflated_fail',lambda Lb,La,w,u: ~w&(La>ta)&~(Lb>tb)),('supp_works_all',lambda Lb,La,w,u: w&(Lb>tb)&~(La>ta))]
for ai,(pn,p) in enumerate(preds):
    for space in ('raw','margin'):
        ds=[]
        for d in range(20):
            g=np.random.default_rng([20261217,2,ai,d]); zs=[]
            for Lb,La,w,u in rows:
                k=int(p(Lb,La,w,u).sum()); mask=np.zeros(len(Lb),bool)
                if k: mask[g.choice(len(Lb),size=k,replace=False)]=True
                new = np.where(mask,Lb,La)-ta if space=='raw' else np.where(mask,Lb-tb,La-ta)
                zs.append(new)
            ds.append(fails(zs)-aware)
        print(f'{pn:22s} {space:6s} sham mean delta vs aware {np.mean(ds):+.3f} (draw sd {np.std(ds):.3f})')
