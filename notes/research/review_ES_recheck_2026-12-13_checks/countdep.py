"""Does a per-seed regression of the gate D on the bracketing anchors' realized aligned-success counts separate
data-limited learning from a true drop? Exact cell registered within range (5.2 or 6.3 nats)."""
import numpy as np, math
from scipy import stats
import gate as g
LNF=np.array([0]+[-math.log(f) for f in g.F[1:8]]+[np.nan])
def sim(kind,Rd,cap=17,k=2,ns=64,reps=400,sd_lev=0.3,sd_line=0.25,seed=3):
    rng=np.random.default_rng(seed); sig=0
    for r in range(reps):
        S=rng.poisson(np.nan_to_num(g.S_ALIGN)[None,:].repeat(ns,0)).astype(float); S[:,0]=1e9
        if kind=="cap": G=g.B*np.minimum(1,S/cap)
        elif kind=="shrink": G=g.B*S/(S+k)
        else: G=np.full((ns,9),g.B); G[:,8]=0   # suppressor: counts irrelevant
        R=LNF.copy(); R[8]=Rd; n=g.lg(g.q0)-R
        lev=rng.normal(0,sd_lev,(ns,9)); N=n+lev+rng.normal(0,sd_line,(ns,9))
        Gn=G+rng.normal(0,sd_line*math.sqrt(2),(ns,9))
        D=[];X=[]
        for s in range(ns):
            o=np.argsort(N[s,1:8]); xs=N[s,1:8][o]; ys=Gn[s,1:8][o]; cs=S[s,1:8][o]
            if N[s,8]<xs[0] or N[s,8]>xs[-1]: continue
            D.append(np.interp(N[s,8],xs,ys)-Gn[s,8]); X.append(np.interp(N[s,8],xs,cs))
        sl=stats.linregress(X,D); sig+= (sl.pvalue<0.05 and sl.slope>0)
    return sig/reps
for kind,Rd in (("cap",5.2),("cap",6.3),("shrink",5.2),("shrink",6.3),("supp",5.2),("supp",6.3)):
    print(f"{kind:7s} exact reg {Rd}: P(slope of D on interpolated realized aligned count > 0, p<0.05) = {sim(kind,Rd):.2f}")
