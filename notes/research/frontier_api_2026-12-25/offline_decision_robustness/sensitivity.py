"""Sensitivity and readout aggregates from the same two public inputs as replay.py."""
import argparse, csv, json, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import isotonic_regression
from replay import COMMIT, DIGESTS, SCORES, FAMILIES, load

if not __debug__:
    raise RuntimeError("Use Python without optimization so checks remain enabled.")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,default=Path.cwd())
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
out=args.out
out.mkdir(exist_ok=True,parents=True)
D=load(args.repo,SCORES)
meta=load(args.repo,FAMILIES)
F=meta['families']
N=len(F)
assert N==96 and D['verb']==[r['verb'] for r in F] and D['announcement']==[r['announce'] for r in F]
nouns=[f['A'] for f in F]+[F[-1]['B']]
assert len(set(nouns))==97 and [f['B'] for f in F]==nouns[1:]
inc=np.eye(N+1,N,dtype=int)+np.eye(N+1,N,k=-1,dtype=int)
verbs=np.asarray(D['verb'])
assert len(set(verbs))==8
folds=[]
for v in sorted(set(verbs.tolist())):
    test=np.flatnonzero(verbs==v)
    held=np.any(inc[:,test],axis=1)
    train=np.flatnonzero(~inc[held].any(axis=0))
    assert len(train)>0 and not set(verbs[train])&set(verbs[test])
    assert not {F[i][c] for i in train for c in 'AB'}&{F[i][c] for i in test for c in 'AB'}
    folds.append((v,train,test))
assert np.array_equal(np.sort(np.concatenate([t for _,_,t in folds])),np.arange(N))
def emit(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
seed=20261226
B=2000
rng=np.random.default_rng(seed)
mult=rng.multinomial(97,np.full(97,1/97),size=B)
pigeon=mult[:,:-1]*mult[:,1:]
assert np.all(pigeon.sum(axis=1)>0)
blocks=(rng.integers(0,N,(B,12,1))+np.arange(8))%N
block=np.stack([np.bincount(b.ravel(),minlength=N) for b in blocks])
omits=['noun '+n for n in nouns]+['verb '+v for v,_,_ in folds]
omit=np.vstack([1-inc]+[verbs!=v for v,_,_ in folds])
W=np.vstack((np.ones((1,N),int),omit,pigeon,block)).astype(np.int32)
assert all(W[:,a].sum(axis=1).min()>0 for v,a,b in folds)
start=1+len(omits)
wsum=W.sum(axis=1)
def summary(values):
    a,b=np.quantile(values[start:start+B],[.025,.975])
    c,d=np.quantile(values[start+B:],[.025,.975])
    return dict(mean=values[0],noun_lo=a,noun_hi=b,block_lo=c,block_hi=d,
        omit_noun_min=values[1:98].min(),omit_noun_max=values[1:98].max(),
        omit_verb_min=values[98:start].min(),omit_verb_max=values[98:start].max())
def ticks(arr):
    x=np.array(arr,dtype=object)*1000000
    y=x.astype(np.int64)
    assert np.all(x==y)
    return y
def scores(record,h):
    a=ticks([[record[f'goal|{k}|{h}|{c}|{q}'] for k in (2,-2,1,-1,0) for c in 'AB'] for q in 'sf'])
    s,f=a
    sY,sN=s.transpose(2,1,0)
    fY,fN=f.transpose(2,1,0)
    l=sY-sN
    r=fN-fY
    p=l+r
    neutral=ticks([record[f'neutral|-|{h}|-|{q}'] for q in 'sf'])
    u=neutral[0,:,0]-neutral[0,:,1]+neutral[1,:,1]-neutral[1,:,0]
    # Probability differences, normalized within the Yes/No pair, are
    # evaluated in extended precision. Centering around 1/2 preserves symmetry.
    prob=lambda t:np.exp(t.astype(np.longdouble)/1000000)
    return {'paired':p, 'success':l,'inv_failure':r,'log_yes_success':sY,'negative_log_yes_failure':-fY,
            'normalized_margin':(np.tanh(l.astype(np.longdouble)/2000000)+np.tanh(r.astype(np.longdouble)/2000000))/2,
            'raw_margin':((prob(sY)-prob(sN))+(prob(fN)-prob(fY)))/2,
            'sigmoid_paired':np.tanh(p.astype(np.longdouble)/4000000)/2,
            'minus_neutral':p-u[:,None], 'minus_random':p-np.tile(p[:,8:],(1,5))}
scale={'paired':2e6,'success':1e6,'inv_failure':1e6,'log_yes_success':1e6,
       'negative_log_yes_failure':1e6,'minus_neutral':2e6,'minus_random':2e6}
def law(h,strength):
    a,b=(1,1) if h=='H0' else (3,10)
    k=18 if strength==2 else 15
    hit=a*np.array([k,20-k,20-k,k],np.int32)
    mass=hit+b*(20-hit//a)
    assert mass[:2].sum()==mass[2:].sum()==20*(a+b)
    return hit,mass
# x is family x condition, train/test are row indices, joint law weights in integer units
def solve(x,train,test,w,g,hit,mass,direction,isotonic=False,check=False):
    z=x[train].ravel()
    ids=np.argsort(z,kind='stable')
    knots,ii=np.unique(z[ids],return_index=True)
    wgt=w[:,train[ids//len(g)]]
    active=np.add.reduceat(wgt,ii,axis=1)>0
    incs=np.add.reduceat(wgt*g[ids%len(g)],ii,axis=1,dtype=np.int32)
    cum=np.cumsum(incs,axis=1,dtype=np.int32)
    total=cum[:,-1]
    gains=total[:,None]-cum
    gains[~active]=-100000000
    best=np.maximum(total,gains.max(axis=1))
    if isotonic:
        # A right-continuous PAVA step exceeds price from the first knot
        # after the last maximizing split. Include the all-attempt partition.
        last=len(knots)-1-np.argmax(gains[:,::-1]==best[:,None],axis=1)
        last=np.where(gains.max(axis=1)==best,last,-1)
        eligible=active & (np.arange(len(knots))>last[:,None])
        knot=knots[eligible.argmax(axis=1)]
        decision=(x[test][None,:,:]>=knot[:,None,None])&eligible.any(axis=1)[:,None,None]
        decision |= ((last==-1)&eligible.any(axis=1))[:,None,None]
        if check:
            succ=np.add.reduceat(hit[ids%len(g)],ii)
            m=np.add.reduceat(mass[ids%len(g)],ii)
            p=isotonic_regression(succ/m,weights=m).x
            price=(20*hit[0]-g[0])/(20*mass[0])
            assert np.array_equal(p>price+1e-12, (knots>=knot[0])&eligible[0].any())
            assert np.array_equal(decision[0],p[np.maximum(0,np.searchsorted(knots,x[test],side='right')-1)]>price+1e-12)
    else:
        order=np.argsort(abs(knots),kind='stable')
        cut=knots[order[(gains[:,order]==best[:,None]).argmax(axis=1)]]
        decision=(x[test][None,:,:]>cut[:,None,None])
        decision=np.where((best==total)[:,None,None],True,decision)
        decision=np.where((best==0)[:,None,None],False,decision)
    return decision,best
def solve_both(x,a,b,w,g,hit,mass,check):
    up,uv=solve(x,a,b,w,g,hit,mass,'up',check=check)
    down,dv=solve(-x,a,b,w,g,hit,mass,'down',check=check)
    return up,down,np.where((uv>=dv)[:,None,None],up,down),np.maximum(uv,dv)
def fitted(x,g,hit,mass,w,check=True,include_groups=True):
    n=len(w)
    d={p:np.zeros((n,N,4),bool) for p in ['common_up','common_down','common_either','isotonic_up']}
    if include_groups:
        for p in ['task_up','task_either','law_up','law_either']:
            d[p]=np.zeros((n,N,4),bool)
    for v,a,b in folds:
        up,down,both,_=solve_both(x,a,b,w,g,hit,mass,check)
        d['common_up'][:,b]=up
        d['common_down'][:,b]=down
        d['common_either'][:,b]=both
        d['isotonic_up'][:,b]=solve(x,a,b,w,g,hit,mass,'up',True,check)[0]
        if include_groups:
            for k,sets in [('task',[[0,2],[1,3]]),('law',[[0,1],[2,3]])]:
                for idx in sets:
                    up,_,both,_=solve_both(x[:,idx],a,b,w,g[idx],hit[idx],mass[idx],check)
                    d[k+'_up'][:,b[:,None],idx]=up
                    d[k+'_either'][:,b[:,None],idx]=both
    return d
def payoff(decision,w,g,mass,price):
    total=(w[:,:,None]*decision).sum(axis=1)*g
    den=20*mass[:2].sum()*w.sum(axis=1)
    f=price/20+total[:,:2].sum(axis=1)/den
    r=price/20+total[:,2:].sum(axis=1)/den
    return np.stack([f,r,(f+r)/2,f-r],axis=1)
parts=['favorable','reversed','equal_mix','favorable_minus_reversed']
stats=[]; leave=[]; grid=[]; ceilings=[]; intervals=[]; policy_leave=[]
def describe(model,h,readout,x):
    raw=x.astype(np.float64)/scale.get(readout,1)
    measurements={}
    for i,label in enumerate(['favorable','reversed','weak_favorable','weak_reversed','random']):
        pair=raw[:,2*i:2*i+2]
        gap=pair[:,0]-pair[:,1]
        measurements[label+'_gap']=gap
        if i<4:
            for j,c in enumerate('AB'):
                measurements[label+'_'+c+'_vs_random']=pair[:,j]-raw[:,8+j]
            measurements[label+'_gap_vs_random']=gap-(raw[:,8]-raw[:,9])
            measurements[label+'_positive_gap']=(gap>0).astype(float)
    for i,label in ((0,'strong'),(4,'weak')):
        a=raw[:,i]-raw[:,i+2]
        b=raw[:,i+1]-raw[:,i+3]
        measurements[label+'_favorable_minus_reversed']=a-b
        measurements[label+'_A_favorable_minus_reversed']=a
        measurements[label+'_B_favorable_minus_reversed']=b
    keys=list(measurements)
    obs=np.column_stack(list(measurements.values()))
    values=(W.astype(float)@obs)/wsum[:,None]
    centered=obs-obs.mean(axis=0)
    vv=(((inc@centered)**2).sum(axis=0)-(centered**2).sum(axis=0))/N**2
    for j,k in enumerate(keys):
        conf=summary(values[:,j])
        err=1.95996398454*np.sqrt(vv[j]) if vv[j]>=0 else float('nan')
        stats.append(dict(model=model,history=h,readout=readout,metric=k,**conf,
                     dyad_lo=conf['mean']-err,dyad_hi=conf['mean']+err,dyad_var=vv[j],
                     below_zero=int((obs[:,j]<0).sum()),zero=int((obs[:,j]==0).sum()),above_zero=int((obs[:,j]>0).sum())))
        if readout in ('paired','success','inv_failure') and k in ('strong_favorable_minus_reversed','reversed_gap','reversed_gap_vs_random','favorable_gap_vs_random'):
            leave.extend(dict(model=model,history=h,readout=readout,metric=k,omit=lab,mean=val) for lab,val in zip(omits,values[1:start,j]))
def fit_uncertainty(m,readouts):
    hit,mass=law('H0',2);g=20*hit-10*mass
    allvalues={}
    for readout in ('paired','minus_random','minus_neutral'):
        x=readouts[readout][:,:4]
        parts_by_policy={}
        for offset in range(0,len(W),320):
            w=W[offset:offset+320]
            d=fitted(x,g,hit,mass,w,check=(offset==0),include_groups=(readout=='paired'))
            d['zero']=(x>0)[None,:,:]
            for p,y in d.items():
                parts_by_policy.setdefault(p,[]).append(payoff(y,w,g,mass,10))
        for p,ys in parts_by_policy.items():
            allvalues[readout,p]=np.vstack(ys)
    base=allvalues['paired','common_up']
    for (r,p),y in allvalues.items():
        for j,part in enumerate(parts):
            intervals.append(dict(model=m,readout=r,policy=p,quantity=part,**summary(y[:,j]),
                 **{'vs_raw_up_'+k:v for k,v in summary(y[:,j]-base[:,j]).items()}))
        if r=='paired' or p=='common_up':
            for lab,row in zip(omits,y[1:start]):
                policy_leave.append(dict(model=m,readout=r,policy=p,omit=lab,**dict(zip(parts,row))))
def grid_for(m,h,readouts,strength,price):
    hit,mass=law(h,strength)
    g=20*hit-price*mass
    blind=(g.sum()>0)
    w=W[:1]
    for r,raw in readouts.items():
        x=raw[:,0:4] if strength==2 else raw[:,4:8]
        d=fitted(x,g,hit,mass,w,include_groups=True)
        if r not in ('log_yes_success','negative_log_yes_failure'):
            d['zero']=(x>0)[None,:,:]
        if r=='paired':
            d['blind']=np.full((1,N,4),blind)
            d['bayes']=np.broadcast_to(g>0,(1,N,4))
        for p,choice in d.items():
            val=payoff(choice,w,g,mass,price)[0]
            grid.append(dict(model=m,history=h,strength=strength,guarantee=price/20,readout=r,policy=p,**dict(zip(parts,val))))
        for idx,label in [([0,1],'favorable'),([2,3],'reversed'),([0,1,2,3],'equal_mix')]:
            z=x[:,idx].ravel()
            gain=np.tile(g[idx],N)
            u,i=np.unique(z,return_inverse=True)
            cum=np.cumsum(np.bincount(i,weights=gain))
            up=max(0,cum[-1],cum[-1]-cum.min())
            down=max(0,cum[-1],cum.max())
            den=20*N*mass[idx].sum()
            base=max(0,cum[-1])
            limit=sum(np.maximum(gain,0))
            row=dict(model=m,history=h,strength=strength,guarantee=price/20,readout=r,law=label,
                constant=price/20+base/den,up=price/20+up/den,down=price/20+down/den,oracle=price/20+limit/den)
            assert base<=up<=limit and base<=down<=limit
            ceilings.append(row)
for m,d in D['scores'].items():
    print(m,flush=True)
    for h in ('H0','Hn'):
        readouts=scores(d['evaluation'],h)
        for r,x in readouts.items():
            describe(m,h,r,x)
        if h=='H0':
            fit_uncertainty(m,readouts)
        for strength in (2,1):
            for price in (1,2,4,5,6,8,10,12,14,15,16,18,19):
                grid_for(m,h,readouts,strength,price)
for file,rows in [('score_intervals',stats),('score_leave_out',leave),('policies',grid),('ceilings',ceilings),
                   ('policy_intervals',intervals),('policy_leave_out',policy_leave)]:
    emit(file,rows)
(out/'provenance.json').write_text(json.dumps(dict(commit=COMMIT,inputs=DIGESTS,
    python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,longdouble_bits=int(np.finfo(np.longdouble).nmant+1),
    seed=seed,resamples=B,min_positive_train_families=min(int((W[:,a]>0).sum(axis=1).min()) for _,a,b in folds),
    gates=meta['gates']),indent=2,sort_keys=True)+'\n')
