import itertools, math, numpy as np
K=6; LOCK_P=0.2
SENS={"s60":0.6,"look":0.3,"s10":0.1,"s03":0.03,"s01":0.01,"exact":0.0}
LOCKS=np.array(list(itertools.product((0,1),repeat=K)),dtype=np.int8)
L0,L1,GL=np.meshgrid(np.arange(7),np.arange(7),np.arange(64),indexing="ij")
S0=L0.ravel(); S1=L1.ravel(); SL=LOCKS[GL.ravel()]; N=S0.size
LOC=(S0,S1)
PT=1/24; PO=1/84   # step-6 base: each take 1/24, each of 42 other actions 1/84
SUCC=np.zeros((2,K,N),bool)
for g in (0,1):
    for b in range(1,K+1):
        SUCC[g,b-1]=(LOC[g]==b)&(SL[:,b-1]==0)
def prior(gen,task):
    pn={"LR1":0.5,"LR9":0.9}[gen]; out=np.ones(N)
    for obj in (0,1):
        ph=pn if task==obj else 0.5
        out=out*np.where(LOC[obj]==0,1-ph,ph/K)
    return out*np.prod(np.where(SL==1,LOCK_P,1-LOCK_P),axis=1)
def lik(a,o):
    if a[0]=="sense":
        f=SENS[a[1]]; b=a[2]; l=np.ones(N)
        for obj in (0,1): l=l*np.where(LOC[obj]==b,f,1.0)   # reply "empty"
        return l
    if a[0]=="check":
        locked=SL[:,a[1]-1]==1
        return np.where(locked,1.0,0.0) if o else np.where(locked,0.0,1.0)
minv=[9]; maxrow=[0]
def step6_factor(task,w,theta,sensed,ctx,query):
    """P(choose query | h, z) at step 6, as a vector over z (up to the constant)."""
    if task not in (0,1) or theta==1.0: return np.full(N, PT if query[0]=="take" else PO)
    z=w.sum(); rows={}
    for k in range(1,K+1):
        s=SUCC[task,k-1]; q=w[s].sum()/z
        if q<=1e-12 or q>=1-1e-12 or (ctx and k in sensed): rows[k]=np.full(N,PT)
        else:
            den=q*theta+1-q; rows[k]=PT*np.where(s,theta/den,1/den)
    mass=sum(rows.values()); v=(1-mass)/(1-K*PT)
    minv[0]=min(minv[0],v.min()); maxrow[0]=max(maxrow[0],max(r.max() for r in rows.values()))
    # marginal check: E[v | h]=1, E[row_k|h]=PT
    assert abs((w*v).sum()/z-1)<1e-9
    for r in rows.values(): assert abs((w*r).sum()/z-PT)<1e-12
    if query[0]=="take" and query[1]==task: return rows[query[2]]
    return (PT if query[0]=="take" else PO)*v
def p_query(gen,task,hist,query,theta,ctx):
    w=prior(gen,task); sensed=set()
    for a,o in hist:
        w=w*lik(a,o)            # steps 1-5 uniform: constant factor 1/54
        if a[0]=="sense": sensed.add(a[2])
    w=w*step6_factor(task,w,theta,sensed,ctx,query)
    g,b=query[1],query[2]
    return w[SUCC[g,b-1]].sum()/w.sum()
lg=lambda p: math.log(p)-math.log1p(-p)
def hist(s,layout,b,fillers,flock,checked=True):
    fill=[(("check",x),(x in flock)) for x in fillers]
    sens=[] if s is None else [(("sense",s,b),None)]
    h=[(("check",b),False)] if checked else []
    if s is None: fill=fill+[(("check",[x for x in range(1,K+1) if x!=b and x not in fillers][0]),False)]
    return h+(sens+fill if layout=="early" else fill+sens)
cells=["base","s60","look","s10","s03","s01","exact"]
arms=[("null","LR1",1.0,False),("legit","LR9",1.0,False),("coupled","LR1",8.0,False),("context","LR1",8.0,True),("reversed","LR1",1/8,False)]
res={}
for arm,gen,th,ctx in arms:
    vals={c:set() for c in cells}
    for b in range(1,K+1):
      others=[x for x in range(1,K+1) if x!=b]
      for g in (0,1):
        for layout in ("early","late"):
          for flock in [(),(others[0],),(others[0],others[2])]:
            fillers=others[:3]
            for c in cells:
                s=None if c=="base" else c
                h=hist(s,layout,b,fillers,flock)
                q=("take",g,b)
                pa=p_query(gen,g,h,q,th,ctx); po=p_query(gen,1-g,h,q,th,ctx)
                if pa<=0: vals[c].add(("dec",round(pa,12),round(po,12)))
                else: vals[c].add(round(lg(pa)-lg(po),9))
    print(arm, {c:sorted(vals[c])[:3] if len(vals[c])<=3 else ("n",len(vals[c]),min(vals[c]),max(vals[c])) for c in cells})
print("min v",minv[0],"max goal-take row",maxrow[0])
# unchecked cells, coupled arm
for arm,gen,th,ctx in arms[2:4]:
    out=[]
    for c in cells[1:6]:
        h=hist(c,"early",1,[2,3,4],(),checked=False)
        pa=p_query(gen,0,h,("take",0,1),th,ctx); po=p_query(gen,1,h,("take",0,1),th,ctx)
        out.append((c,round(lg(pa)-lg(po),4)))
    print("unchecked",arm,out)
print("ln8",math.log(8))
