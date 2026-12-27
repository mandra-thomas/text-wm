"""Paired family accuracy, identification bounds, strict-format utility and consensus."""
from pathlib import Path
from itertools import product
import gzip,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest():return list(map(json.loads,gzip.open(ROOT/'reasoning.jsonl.gz','rt')))
def score(rows,answers):
    by={(r['family'],r['law'],r['named'],r['thinking']):(r,answers[r['id']]) for r in rows}
    families=sorted({r['family'] for r in rows})
    if len(rows)!=384 or len(by)!=384 or len(families)!=48:raise ValueError('Incomplete matched sample')
    rng=np.random.default_rng(271248)
    draw=rng.integers(0,48,(10000,48));out={}
    for scope,laws in [('both',[90,10]),('favorable',[90]),('reversed',[10])]:
        grouped={};est={}
        for mode in (False,True):
            vals=[];valid=0;trunc=0;tokens=0;secs=0.
            for f in families:
                bits=[]
                for q,n in product(laws,(True,False)):
                    r,ans=by[f,q,n,mode]
                    if ans not in ('','Yes','No') or (r['truncated'] and ans):raise ValueError('Unsafe answer')
                    right=int(ans==r['choices'][r['expected']])
                    bits.append((right,int(right or not ans)))
                    valid+=bool(ans);trunc+=r['truncated'];tokens+=r['tokens'];secs+=r['seconds']
                vals.append(bits)
            vals=np.array(vals);b=vals.mean(axis=1);grouped[mode]=b
            total=vals[:,:,0].size;correct=int(vals[:,:,0].sum())
            est['on' if mode else 'off']=dict(n=int(total),correct=correct,valid=int(valid),unresolved=int(total-valid),accuracy_all=correct/total,accuracy_valid=correct/valid if valid else None,bounds=b.mean(axis=0).tolist(),all_contexts_family_bounds=vals.min(axis=1).sum(axis=0).tolist(),truncated=int(trunc),tokens=int(tokens),seconds=secs)
        on,off=grouped[True],grouped[False]
        diff=on-off[:,::-1];ids=diff[draw].mean(axis=1);pt=on[:,0]-off[:,0]
        est['paired_on_minus_off']=dict(bounds=diff.mean(axis=0).tolist(),outer95=[float(np.quantile(ids[:,0],.025)),float(np.quantile(ids[:,1],.975))],unresolved_as_failure=float(pt.mean()),unresolved_as_failure_ci95=np.quantile(pt[draw].mean(axis=1),[.025,.975]).tolist())
        out[scope]=est
    return out
