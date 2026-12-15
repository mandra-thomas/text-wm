"""How often the pattern rule (analysis.pattern) names a planted shift correctly: 60 simulated studies per cell, pool seed
9201, no language-model score (notes/research/CL2_design.md, section 8).

    python scripts/research/CL2_pattern_rates.py notes/research/CL2_pattern_rates.json
"""
import numpy as np, collections, sys, json
from wf.research.cl2 import config as K, sim as S, world as WO, analysis as AN
sp=WO.make_specs(K.env(),K.POOL_SEED,900,5000); st=WO.start(sp,6,2,True); E=len(sp)
res={}
for n in (150,200):
  for pl in S.PLANTS if len(sys.argv)<3 else sys.argv[2].split(":"):
    for sz in ((.0,) if pl=="nothing" else (.25,.5)):
      c=collections.Counter()
      for seed in range(60):
        rng=np.random.default_rng([seed,n]); pick=rng.integers(0,E,n); m=S.Planted(n,pl,sz,rng); sub=st.take(pick); d={}
        for f in ("tool","direct"):
            d[f]={"specs":[sp[i] for i in pick],"L":{v:m.predict(f,v)(sub,np.arange(n),0) for v in K.HANDOVER[f]}}
        c[AN.pattern(d,S.IDENTITY,rng.integers(0,n,(800,n)))["reading"]]+=1
      res[f"{pl}|{sz}|{n}"]={k:v/60 for k,v in c.most_common()}
      print(n,pl,sz,[(k,round(v/60,2)) for k,v in c.most_common(4)],flush=True)
json.dump(res,open(sys.argv[1],"w"),indent=1,sort_keys=True)
