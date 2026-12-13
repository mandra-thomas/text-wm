import numpy as np, math, sys
from gate import *
LNF=np.array([0]+[-math.log(f) for f in F[1:8]]+[np.nan])
def reg(Rd, tie=None):
    R=LNF.copy(); R[8]=Rd
    if tie is not None:   # data-silent tie: these cells share one registration
        for i in tie: R[i]=Rd
    return R
def add(g,R): n=lg(q0)-R; return n+g, n.copy(), n.copy()
def flat(beta_frac,Rd,gd=None,tie=None):
    g=np.full(9,B*beta_frac); 
    if gd is not None: g[8]=gd
    return add(g,reg(Rd,tie))
def expo(r,Rd):
    R=reg(Rd); return add(B*np.exp(-r*R),R)
def datalim(cap,Rd,tie=None,shrink=None):
    def L(rng,ns):
        S=rng.poisson(np.nan_to_num(S_ALIGN)[None,:].repeat(ns,0)).astype(float); S[:,0]=1e9
        g=B*(np.minimum(1,S/cap) if shrink is None else S/(S+shrink))
        n=lg(q0)-reg(Rd,tie); return n+g, np.broadcast_to(n,(ns,9)), np.broadcast_to(n,(ns,9))
    return L
def exch_s01(beta_frac=1.0, anchors_tied=False):
    a,o,n=flat(beta_frac,0)
    R=reg(LNF[5], tie=[6,7] if anchors_tied else None); n=lg(q0)-R; g=np.full(9,B*beta_frac)
    return n+g,n.copy(),n.copy()
which=sys.argv[1] if len(sys.argv)>1 else "all"
kw=dict(reps=300)
if which in("all","flat"):
    print("== flat additive (counteraction) ==")
    for fr in (1.0,0.6):
        for Rd in (5.2,6.3,6.8,7.5):
            run(f"flat {fr}b, exact reg {Rd}",flat(fr,Rd),**kw)
    run("flat 1b, s003/s001/exact tied at 5.2 (data-silent tie)",flat(1,5.2,tie=[6,7]),**kw)
    run("flat 1b, s01/s003/s001/exact tied at 4.6",flat(1,4.61,tie=[5,6,7]),**kw)
if which in("all","supp"):
    print("== true drop at exact (G_d=0) ==")
    for Rd in (5.2,6.0,6.5,6.8,7.0,7.5):
        run(f"suppressor, exact reg {Rd}",flat(1,Rd,gd=0.0),**kw)
    for Rd in (5.2,6.5):
        run(f"suppressor, exact reg {Rd}, probe sd 0.1",flat(1,Rd,gd=0.0),sd_probe=0.1,**kw)
        run(f"half suppressor (G_d=b/2), exact reg {Rd}",flat(1,Rd,gd=B/2),**kw)
    run("suppressor, s003/s001/exact tied at 5.8",flat(1,5.8,gd=0,tie=[6,7]),**kw)
if which in("all","mix"):
    print("== base-fallback mixture ==")
    for m in (0.0003,0.001,0.003,0.01,0.03):
        a,o,n=exact_mix(m); print(f"   m={m}: G",np.round(a-o,3)," N s003/s001/exact",np.round(n[6:],2))
        run(f"mixture m={m}",exact_mix(m),**kw)
        run(f"mixture m={m}, sd_lev 0.6",exact_mix(m),sd_lev=0.6,**kw)
if which in("all","floor"):
    print("== logit floor ==")
    run("floor -8.8 binds s001(other) and exact(both); hard",flat(1,9.0),floor=-8.8,**kw)
    run("floor -8.8, post-floor jitter 0.05",flat(1,9.0),floor=-8.8,post=0.05,**kw)
    run("floor -9.6 binds s001 other + exact; exact reg 9",flat(1,9.0),floor=-9.6,post=0.05,**kw)
    run("floor -10.5 binds exact only (reg 12)",flat(1,12.0),floor=-10.5,post=0.05,**kw)
if which in("all","dl"):
    print("== data-limited learning (G ~ realized aligned successes) ==")
    for cap in (17,50,160):
        for Rd,tie in ((7.5,None),(5.2,None),(6.3,None),(5.8,[6,7])):
            run(f"datalim cap {cap}, exact reg {Rd} tie {tie}",datalim(cap,Rd,tie),**kw)
    for k in (2,5):
        for Rd,tie in ((5.2,None),(6.3,None),(5.8,[6,7])):
            run(f"shrinkage S/(S+{k}), exact reg {Rd} tie {tie}",datalim(1,Rd,tie,shrink=k),**kw)
if which in("all","exch"):
    print("== exact exchangeable with s01 ==")
    run("exch s01, anchors at own -ln f",exch_s01(),**kw)
    run("exch s01, anchors tied with s01",exch_s01(anchors_tied=True),**kw)
    for r in (0.15,0.25,0.4):
        for Rd in (7.5,5.2):
            run(f"expo r={r}, exact reg {Rd}",expo(r,Rd),**kw)
