import numpy as np
rng=np.random.default_rng(0)
def tq(df,p,R=400000):
    t=rng.standard_t(df,R); return np.quantile(t,p)
def sim(n,mu,sd,crit,R=200000):
    x=rng.normal(mu,sd/np.sqrt(n),R); s=sd*np.sqrt(rng.chisquare(n-1,R)/(n-1)); se=s/np.sqrt(n)
    return x,se
for n in (50,40):
    c1=tq(n-1,1-0.05/6/2); c6=tq(n-1,1-0.05/2); ce=c1  # equivalence interval 1-2*alpha_m two-sided -> tail alpha_m
    ceq=tq(n-1,1-0.05/6)
    print(f"n={n}: Holm-strictest crit {c1:.3f}, last-step crit {c6:.3f}, TOST crit (alpha_m one-sided) {ceq:.3f}")
    for mu,sd in ((0.25,0.4),(0.25,0.5),(0.35,0.57),(0.35,0.7),(0.25,0.57),(0.15,0.2)):
        x,se=sim(n,mu,sd,c1); print(f"   power diff mu={mu} sd={sd}: strictest {np.mean(np.abs(x/se)>c1):.2f}  last-step {np.mean(np.abs(x/se)>c6):.2f}")
    for sd,m in ((0.4,0.25),(0.5,0.25),(0.2,0.15),(0.57,0.25)):
        for mu in (0.0,0.05,0.1):
            x,se=sim(n,mu,sd,ceq); eq=(np.abs(x)+ceq*se)<m
            print(f"   P(no difference) sd={sd} margin={m} true={mu}: {eq.mean():.2f}; mean half-width {np.mean(ceq*se):.3f}")
