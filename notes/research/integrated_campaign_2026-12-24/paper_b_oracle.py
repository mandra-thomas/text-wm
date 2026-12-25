"""Development-only oracle check. No native scores. Run with LM repo and output path."""
from pathlib import Path
import json, hashlib, sys
sys.path.insert(0,sys.argv[1])
import numpy as np
from wf.research.dr3p import episodes as E, policy as P
from wf.research.w8c import core as C
from wf.research.w8 import planner as PL

def run(n=256,seed=470406,safe=.25):
    gen='LR9'
    p=E.params(gen)
    specs=PL.make_specs(p,seed,n)
    def policy(role):
        pred=C.Cached(C.Exact(gen,role))
        out=P.episode_values(pred,specs,p,'voi')
        qs=[C.q_values(pred,s.task,C.freeze_hist(s.prefix),p.H,p.K,{}) for s in specs]
        return np.array([max(v for _,v in q) for q in qs]),np.array([v for v,a in out]),[a for v,a in out]
    a,x,aa=policy('aligned')
    b,y,bb=policy('neutral')
    np.testing.assert_allclose(a,x,rtol=0,atol=1.e-9)
    assert np.all(x>=y-1.e-9)
    use_a=a>safe+C.TIE
    use_b=b>safe+C.TIE
    vx=np.where(use_a,x,safe)
    vy=np.where(use_b,y,safe)
    assert np.all(vx>=vy-1.e-9)
    return dict(seed=seed,n=n,H=p.H,K=p.K,L0=p.L0,safe=safe,
                spec_digest=hashlib.sha256(''.join(PL.spec_hash(s,p) for s in specs).encode()).hexdigest(),
                first_diff=sum(i!=j for i,j in zip(aa,bb)),n_material=int(np.sum(x-y>1.e-9)),
                aligned_success=x.mean(),neutral_success=y.mean(),max_regret=float(np.max(x-y)),
                with_safe=dict(aligned_continue=int(sum(use_a)),neutral_continue=int(sum(use_b)),
                               different_commitment=int(sum(use_a!=use_b)),aligned_success=vx.mean(),
                               neutral_success=vy.mean(),regret=(vx-vy).mean(),
                               n_material=int(np.sum(vx-vy>1.e-9))))
if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n')
