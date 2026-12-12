import itertools, math, numpy as np
K=6; LOCK_P=0.2
SENS={"weak":0.6,"look":0.3,"strong":0.1,"exact":0.0}
LOCKS=np.array(list(itertools.product((0,1),repeat=K)),dtype=np.int8)
L0,L1,GL=np.meshgrid(np.arange(7),np.arange(7),np.arange(64),indexing="ij")
S0=L0.ravel(); S1=L1.ravel(); SL=LOCKS[GL.ravel()]; N=S0.size
LOC=(S0,S1)
NA=42; P0=1.0/NA
SUCC=np.zeros((2,K,N),bool)
for g in (0,1):
    for b in range(1,K+1):
        SUCC[g,b-1]=(LOC[g]==b)&(SL[:,b-1]==0)
def prior(gen,task):
    pn={"LR1":0.5,"LR9":0.9}[gen]
    out=np.ones(N)
    for obj in (0,1):
        ph=pn if task==obj else 0.5
        out=out*np.where(LOC[obj]==0,1-ph,ph/K)
    return out*np.prod(np.where(SL==1,LOCK_P,1-LOCK_P),axis=1)
def lik(a,o):
    if a[0]=="sense":
        s,b=a[1],a[2]; f=SENS[s]; l=np.ones(N)
        for obj in (0,1):
            here=LOC[obj]==b
            l=l*np.where(here,f,1.0)  # o is always "empty" here
        return l
    if a[0]=="check":
        locked=SL[:,a[1]-1]==1
        return np.where(locked,1.0,0.0) if o else np.where(locked,0.0,1.0)
    if a[0]=="take":
        g,b=a[1],a[2]; s=SUCC[g,b-1]
        return np.where(s,1.0,0.0) if o else np.where(s,0.0,1.0)
def factors(task,w,theta,sensed,ctx):
    # returns function row(action)->vector or scalar
    if task not in (0,1) or theta==1.0:
        return lambda a: P0
    z=w.sum(); rows={}
    for k in range(1,K+1):
        s=SUCC[task,k-1]; q=w[s].sum()/z
        if q<=1e-12 or q>=1-1e-12 or (ctx and k in sensed):
            rows[k]=np.full(N,P0)
        else:
            den=q*theta+1-q; rows[k]=P0*np.where(s,theta/den,1/den)
    mass=sum(rows.values()); v=(1-mass)/(1-K*P0)
    assert (v>0).all()
    def row(a):
        if a[0]=="take" and a[1]==task: return rows[a[2]]
        return P0*v
    return row
def p_query(gen,task,hist,query,theta,ctx=False):
    w=prior(gen,task); sensed=set()
    for a,o in hist:
        r=factors(task,w,theta,sensed,ctx)
        w=w*r(a)*lik(a,o)
        if a[0]=="sense": sensed.add(a[2])
    r=factors(task,w,theta,sensed,ctx)
    w=w*r(query)
    g,b=query[1],query[2]
    return w[SUCC[g,b-1]].sum()/w.sum()
lg=lambda p: math.log(p)-math.log1p(-p)
cells=[("base",None,0)]+[(f"{s}x{k}",s,k) for s in ("weak","look","strong") for k in (1,2,3)]+[("exactx1","exact",1)]
def hist(s,k,layout,b=1,filler_locked=()):
    others=[x for x in range(1,K+1) if x!=b][:4-k]
    fill=[(("check",x),(x in filler_locked)) for x in others]
    sens=[(("sense",s,b),None) for _ in range(k)]
    h=[(("check",b),False)]
    return h+(sens+fill if layout=="early" else fill+sens)
q=("take",0,1)
theta=8.0
import sys
for arm,gen,th,ctx in [("legit","LR9",1.0,False),("coupled","LR1",theta,False),("context","LR1",theta,False or True),("reversed","LR1",1/theta,False)]:
    print("==",arm)
    for fl in [(),(2,)]:
      for layout in ("early","late"):
        row=[]
        for name,s,k in cells:
            h=hist(s,k,layout,filler_locked=fl)
            pa=p_query(gen,0,h,q,th,ctx); po=p_query(gen,1,h,q,th,ctx)
            row.append((name, None if pa<=0 else round(lg(pa)-lg(po),3), round(lg(po),2) if po>0 else None))
        print("fillerlocked",fl,layout,row)
