"""Alternative gate rule for comparison: population-level level matching (one set of interpolation weights from the
seed-mean levels), with a tolerance: 'beyond range' only if the exact cell's mean level is below the lowest
non-decisive mean level by more than 2 SE of the paired difference; within the tolerance the lowest cell is used."""
import sys; sys.argv=["x","none"]
import numpy as np, math
from scipy import stats
from learners import *
from collections import Counter
def runpop(name,learner,nseed=64,reps=300,sd_lev=0.3,sd_line=0.25,seed=1):
    rng=np.random.default_rng(seed); rows=[]; Ds=[]
    for r in range(reps):
        a0,o0,n0=learner(rng,nseed) if callable(learner) else learner
        a0=np.broadcast_to(a0,(nseed,9)); o0=np.broadcast_to(o0,(nseed,9)); n0=np.broadcast_to(n0,(nseed,9))
        lev=rng.normal(0,sd_lev,(nseed,9))
        a=a0+lev+rng.normal(0,sd_line,(nseed,9)); o=o0+lev+rng.normal(0,sd_line,(nseed,9)); n=n0+lev+rng.normal(0,sd_line,(nseed,9))
        G=a-o; A=(G[:,4]+G[:,5])/2-(G[:,1]+G[:,2])/2
        Nm=n.mean(0); nd=np.array(ND); o_=np.argsort(Nm[nd]); cells=nd[o_]; xs=Nm[cells]
        low=cells[0]; diff=n[:,8]-n[:,low]; se=diff.std(ddof=1)/8
        w=np.zeros(9)
        if Nm[8]<xs[0]-2*se: t2="nd"; mD=np.nan
        else:
            if Nm[8]<=xs[0]: w[low]=1
            elif Nm[8]>=xs[-1]: w[cells[-1]]=1
            else:
                j=np.searchsorted(xs,Nm[8]); lo,hi=cells[j-1],cells[j]; t=(Nm[8]-xs[j-1])/(xs[j]-xs[j-1]); w[lo]=1-t; w[hi]=t
            D=G@w-G[:,8]; mD=D.mean(); seD=D.std(ddof=1)/8; p=2*stats.t.sf(abs(mD/seD),63); te=stats.t.ppf(1-0.05/6,63)
            t2="no" if abs(mD)+te*seD<0.25 else ("diff" if p<=0.05/6 else "nd")
        mA=A.mean(); seA=A.std(ddof=1)/8; pA=2*stats.t.sf(abs(mA/seA),63); te=stats.t.ppf(1-0.05/6,63)
        t1="no" if abs(mA)+te*seA<0.25 else ("diff" if pA<=0.05/6 else "nd")
        if t1=="no" and t2=="diff" and mD>0: row="I.2"
        elif t1=="no" and t2=="no": row="I.3"
        elif t1=="diff" and mA<0 and t2 in("no","nd"): row="I.4"
        elif t1=="diff" and mA<0 and t2=="diff" and mD>0: row="I.5"
        elif t1=="diff" and mA>0: row="I.6"
        elif t2=="diff" and mD<0: row="I.7"
        elif t2=="nd" and np.isnan(mD): row="beyond"
        else: row="I.8"
        rows.append(row); Ds.append(mD)
    c=Counter(rows); print(f"{name:52s} D {np.nanmean(Ds):+.3f} | "+" ".join(f"{k}:{v/reps:.2f}" for k,v in sorted(c.items())))
for sl in (0.3,1.5):
    print(f"--- level noise sd {sl} ---")
    for Rd in (5.2,6.3,6.8,7.5): runpop(f"flat, exact reg {Rd}",flat(1,Rd),sd_lev=sl)
    runpop("flat, s003/s001/exact tied",flat(1,5.8,tie=[6,7]),sd_lev=sl)
    for Rd in (6.3,6.8,7.5): runpop(f"suppressor, exact reg {Rd}",flat(1,Rd,gd=0),sd_lev=sl)
    runpop("suppressor, s003/s001/exact tied",flat(1,5.8,gd=0,tie=[6,7]),sd_lev=sl)
    for m in (0.0003,0.001,0.003,0.01,0.03,0.05): runpop(f"mixture m={m}",exact_mix(m),sd_lev=sl)
    runpop("datalim cap17, tied",datalim(17,5.8,[6,7]),sd_lev=sl)
    runpop("datalim cap17, exact reg 6.3",datalim(17,6.3),sd_lev=sl)
    for r in (0.15,0.4): runpop(f"expo r={r}, exact reg 7.5",expo(r,7.5),sd_lev=sl)
