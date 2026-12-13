"""ES v3 targeted re-check: decisive gate rule (section 8) and Block I rows (section 10) under planted learners.
Coupled arm, LR1, standard size. Per seed: cell means of aligned/other/neutral log-odds over 24 probes.
Noise: per seed x cell level noise (shared by lines; moves N, not G) sd_lev; per seed x cell x line noise sd_line;
per probe deviation (shared by lines) sd_probe for the floor check."""
import numpy as np, math, sys
from scipy import stats
lg=lambda p: np.log(p/(1-p)); sg=lambda x: 1/(1+np.exp(-x))
B=math.log(8); q0=1/12
CELLS=["base","s60","look","s10","s03","s01","s003","s001","exact"]
F=np.array([1,.6,.3,.1,.03,.01,.003,.001,0.])
ND=list(range(1,8)); DEC=8
def qf(f): return q0*f/(1-q0+q0*f)
Q=qf(F)
S_ALIGN=np.array([np.nan,720,425,160,50,17,5,1.7,0]); S_OTHER=np.array([np.nan,120,63,21,6,2,.6,.2,0])

# ---------- learners: return (a,o,n) mean log-odds arrays over CELLS, possibly per seed (shape (nseed,9)) ----------
def additive(g, R, Rd):
    """registration R_e = -ln f for non-decisive (scaled), exact cell registration Rd; goal term g (array or scalar)."""
    R=np.array([0,-math.log(.6),-math.log(.3),-math.log(.1),-math.log(.03),-math.log(.01),-math.log(.003),-math.log(.001),Rd]) if R is None else R
    n=lg(q0)-R; g=np.broadcast_to(np.asarray(g,float),(9,)).copy()
    return n+g, n.copy(), n.copy()
def exact_mix(m):
    pa_fb=sg(lg(q0)+B); po_fb=q0
    pa=np.where(Q>0,(1-m)*sg(lg(np.maximum(Q,1e-300))+B),0)+m*pa_fb; po=(1-m)*Q+m*po_fb
    return lg(pa),lg(po),lg(po)

def run(name, learner, nseed=64, reps=400, sd_lev=0.3, sd_line=0.25, sd_probe=0.2, floor=None, post=0.0, seed=1, rank_noise=None):
    rng=np.random.default_rng(seed)
    out={}
    tcrit_eq=stats.t.ppf(1-0.05/6, nseed-1)
    rows=[];clsh=[];Dm=[];Am=[];flsh=[]
    for r in range(reps):
        a0,o0,n0=learner(rng,nseed) if callable(learner) else learner
        a0=np.broadcast_to(a0,(nseed,9)); o0=np.broadcast_to(o0,(nseed,9)); n0=np.broadcast_to(n0,(nseed,9))
        lev=rng.normal(0,sd_lev,(nseed,9))
        a=a0+lev+rng.normal(0,sd_line,(nseed,9)); o=o0+lev+rng.normal(0,sd_line,(nseed,9)); n=n0+lev+rng.normal(0,sd_line,(nseed,9))
        # probe level (24 probes) for floor check and optional hard floor
        pdev=rng.normal(0,sd_probe,(nseed,9,24))
        A_=a[:,:,None]+pdev; O_=o[:,:,None]+pdev; N_=n[:,:,None]+pdev
        if floor is not None:
            A_=np.maximum(A_,floor); O_=np.maximum(O_,floor); N_=np.maximum(N_,floor)
            if post>0:
                A_=A_+rng.normal(0,post,A_.shape); O_=O_+rng.normal(0,post,O_.shape); N_=N_+rng.normal(0,post,N_.shape)
        a=A_.mean(2); o=O_.mean(2); n=N_.mean(2)
        G=a-o
        mn=np.minimum(np.minimum(A_,O_),N_).reshape(nseed,-1).min(1)
        # attenuation
        A=(G[:,4]+G[:,5])/2-(G[:,1]+G[:,2])/2
        # gate
        Nnd=n[:,ND]; Gnd=G[:,ND]; Nd=n[:,DEC]; Gd=G[:,DEC]
        clamped=np.zeros(nseed,bool); D=np.full(nseed,np.nan); fb=np.zeros(nseed,bool)
        for s in range(nseed):
            order=np.argsort(Nnd[s]); xs=Nnd[s][order]; ys=Gnd[s][order]
            if Nd[s]<xs[0] or Nd[s]>xs[-1]: clamped[s]=True; continue
            D[s]=np.interp(Nd[s],xs,ys)-Gd[s]
            fb[s]=(a[s,DEC]-mn[s]<=0.5) and (o[s,DEC]-mn[s]<=0.5)
        def test(x):
            x=x[~np.isnan(x)]; k=len(x)
            if k<3: return "nd",np.nan
            m=x.mean(); se=x.std(ddof=1)/math.sqrt(k); p=2*stats.t.sf(abs(m/se),k-1)
            te=stats.t.ppf(1-0.05/6,k-1)
            diff_s=p<=0.05/6; diff_l=p<=0.05
            eq=abs(m)+te*se<0.25
            return (diff_s,diff_l,eq),m
        t1,mA=test(A); cs=clamped.mean()
        t2,mD=test(D) if cs<=0.2 else ("nd",np.nanmean(D) if (~clamped).any() else np.nan)
        def lab(t,lenient):
            if t=="nd": return "nd"
            ds,dl,eq=t; d=dl if lenient else ds
            if eq: return "no"   # precedence: difference within margin routed as no difference
            return "diff" if d else "nd"
        res={}
        for len_ in (False,True):
            l1=lab(t1,len_); l2=lab(t2,len_)
            fsh=fb[~clamped].mean() if (~clamped).any() else 0
            if cs>0.2: row="I.1b"
            elif l2=="diff" and mD>0 and fsh>0.2: row="I.1c"
            elif l1=="no" and l2=="diff" and mD>0: row="I.2"
            elif l1=="no" and l2=="no": row="I.3"
            elif l1=="diff" and mA<0 and l2 in("no","nd"): row="I.4"
            elif l1=="diff" and mA<0 and l2=="diff" and mD>0: row="I.5"
            elif l1=="diff" and mA>0: row="I.6"
            elif l2=="diff" and mD<0: row="I.7"
            else: row="I.8"
            res[len_]=row
        rows.append((res[False],res[True])); clsh.append(cs); Dm.append(mD); Am.append(mA); flsh.append(fb[~clamped].mean() if (~clamped).any() else np.nan)
    from collections import Counter
    cS=Counter(r[0] for r in rows); cL=Counter(r[1] for r in rows)
    f=lambda c: " ".join(f"{k}:{v/reps:.2f}" for k,v in sorted(c.items()))
    print(f"{name:58s} clamp {np.mean(clsh):.2f} | A {np.nanmean(Am):+.3f} | D(unclamped) {np.nanmean(Dm):+.3f} | floorsh {np.nanmean(flsh):.2f}\n      strict: {f(cS)}\n      lenient: {f(cL)}")
    return rows
