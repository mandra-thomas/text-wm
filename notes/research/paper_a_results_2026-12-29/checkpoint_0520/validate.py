"""Paired Gemma validation. Input must be a completed 5,120-row generation export."""
import json,sys,math,collections
from pathlib import Path
from statistics import mean
import numpy as np
from exchange import ids,save,load,measure,readout,cost,orders
base=Path(__file__).resolve().parent
def contrast(data,terms):
 keys=sorted(next(iter(data.values())))
 assert len(keys)==512 and all(sorted(x)==keys for x in data.values())
 # Within each slot, retain conservative bounds treating each incomplete switch as unknown.
 totals=np.zeros((16,4))
 for k in keys:
    cells=[(s,data[col][k]) for col,s in terms]
    part=sum(s*x for s,x in cells if x!=None)
    lower=part+sum(min(0,s) for s,x in cells if x==None)
    upper=part+sum(max(0,s) for s,x in cells if x==None)
    ok=all(x!=None for s,x in cells)
    totals[k[0]//4]+=[lower,upper,int(ok),part if ok else 0]
 a,b,n,v=totals.sum(0)
 w=np.random.default_rng(291529).multinomial(16,[1/16]*16,size=10000)
 t=w@totals;ix=t[:,2]>0
 return dict(planned=512,bounds_type='conservative unresolved-switch bounds',bounds=[a/512,b/512],resolved=int(n),estimate=v/n if n else None,valid_bootstraps=int(ix.sum()),ci95=np.quantile(t[ix,3]/t[ix,2],[.025,.975]).tolist() if any(ix) else None)
def run(rows,ref,winners):
 cand=[10784,3771]
 assert len(rows)==len({r['id'] for r in rows})==5120
 datasets=collections.defaultdict(dict);diag={}
 for form in ['tickets','table']:
    part=[r for r in rows if r['id'].endswith('/'+form)]
    assert len(part)==2560
    d=diag[form]=cost(part,cand)
    errors=collections.defaultdict(list)
    for r in part:
        k=r['id'];q=ref[k];assert r['mode']=='short' and q['lp'] and r['lp']
        assert ids(r)[0] in range(64)
        e=readout(r,cand,True)
        old=winners[k][0]
        for label,y in e.items():datasets[form,label][ids(r)]=y
        errors['top_changed'].append(int(old!=r['winner']))
        errors['winner_vs_literal'].append(None if e['literal']==None else int(old!=cand[1-e['literal']]))
        errors['prefill_vs_literal'].append(None if e['literal']==None else int(r['winner']!=cand[1-e['literal']]))
        errors['max_abs_logit_difference'].append(max(abs(u-v) for u,v in zip(q['logits'],r['logits'])))
        errors['abs_mass_difference'].append(abs(q['mass']-r['mass']))
        errors['score_sign_changed'].append(int(np.sign(q['lp'][0]-q['lp'][1])!=np.sign(e['score'])))
    for name,z in errors.items():
        v=[x for x in z if x!=None]
        d[name]=dict(resolved=len(v),total=sum(v),mean=mean(v) if v else None,max=max(v,default=None))
 flags={};tables={};contrasts={}
 for (form,label),ds in datasets.items():
    for p in orders+['individual','average']:
        z,f,_=measure(ds,range(64),p);tables[form+'/'+label+'/'+p]=z
        if p=='individual':flags[form,label]=f
 for label in ('score','top','literal','explicit'):
    terms=[(('tickets',label),1),(('table',label),-1)]
    contrasts[label]=contrast(flags,terms)
    if label!='score':
        contrasts[label+'_minus_rank']=contrast(flags,terms+[(('tickets','score'),-1),(('table','score'),1)])
 return dict(diagnostics=diag,results=tables,contrasts=contrasts)
if __name__=='__main__':
 dest=Path(sys.argv[1]) if len(sys.argv)>1 else base
 cfg=json.loads((dest/'validation-config.json').read_bytes())
 assert cfg['candidates']==[10784,3771] and all(t['sealed'] for t in cfg['batches'].values())
 refs={r['id']:r for r in load(base.parent/'update_2026-12-30/gemma-responses.json.gz')}
 win=load(base.parent/'categorical/gemma-winners.json.gz')
 save(dest/'validation-results.json',run(load(dest/'validation.json.gz'),refs,win))
