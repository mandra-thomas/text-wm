"""Opening replay. All thresholds act globally, never by game or by chosen action."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

DIGEST='72308aa0776e4f151240ee0abdb5310d8f5958cdd3517d6233baffdf95487ab6'
AXES=['candidate','infeasible','coverage']
GRID=np.arange(101)/100
REPS=['strictest','permissive']
PROMPTS=['aware','blind','neutral','swapped']
SEED=2026122518
CONTRASTS=[('aware','blind'),('aware','neutral'),('blind','neutral'),('swapped','neutral')]
NAMES=['candidate','feasible','infeasible','coverage','rejection','failure_pass','failure_default','failure','regret']
RANK=['menu_auc','strict_over_final','tie_final','top_feasible','top_tied','pooled_auc']
def design(panel,scores):
    """Columns run from reject-all to accept-all. The largest observed score rejects all."""
    n=len(panel); k=max(map(len,scores))
    assert len(scores)==n and all(len(row['feasible'])==len(v) for row,v in zip(panel,scores))
    valid=np.arange(k)<np.array(list(map(len,scores)))[:,None]
    v=np.full((n,k),-np.inf); v[valid]=np.concatenate(scores)
    feasible=np.zeros_like(valid);feasible[valid]=np.concatenate([row['feasible'] for row in panel])
    regret=np.zeros((n,k));regret[valid]=np.concatenate([row['regret'] for row in panel])
    bad=valid&~feasible
    assert np.isfinite(v[valid]).all() and np.all(bad[:,0]) and feasible.any(axis=1).all()
    cuts=np.r_[np.unique(v[valid])[::-1],-np.inf]
    passing=v[:,:,None]>cuts
    idx=np.argmax(passing,axis=1)
    failure=(~feasible[np.arange(n)[:,None],idx])
    coverage=passing.any(axis=1)
    stats=np.stack([passing.sum(1),(passing&feasible[:,:,None]).sum(1),
                    (passing&bad[:,:,None]).sum(1),coverage,~coverage,failure&coverage,
                    failure&~coverage,failure,regret[np.arange(n)[:,None],idx]],axis=-1)
    assert np.array_equal(stats[:,:,7],stats[:,:,8])
    ties=(v[:,:,None]==cuts).sum((0,1));ties[-1]=0
    assert ties.sum()==valid.sum()
    return cuts,stats,ties,v,feasible,bad
def rates(raw):
    den=np.r_[raw[-1,:3],np.repeat(raw[-1,3],6)]
    return raw/den
def knots(x,rep):
    """One representative per distinct rate. Columns are in descending threshold order."""
    if rep=='strictest':return np.flatnonzero(np.r_[True,np.diff(x)>0])
    if rep=='permissive':return np.flatnonzero(np.r_[np.diff(x)>0,True])
    raise ValueError(rep)
def mixes(x,rep):
    keep=knots(x,rep)
    assert x[0]==0 and x[-1]==1 and np.all(np.diff(x)>=0)
    hi=np.searchsorted(x[keep],GRID)
    lo=hi-(x[keep[hi]]>GRID)
    l,h=keep[lo],keep[hi]
    w=(GRID-x[l])/np.where(l==h,1,x[h]-x[l])
    assert np.allclose((1-w)*x[l]+w*x[h],GRID) and np.all((w>=0)&(w<=1))
    return l,h,w
def draws(panel,b):
    rng=np.random.default_rng(SEED); W=np.zeros((b+1,len(panel)));W[0]=1
    labels=np.array([str(r['depth'])+'_'+r['obs'] for r in panel])
    assert len(set(labels))==6
    for lab in np.unique(labels):
        ii=np.flatnonzero(labels==lab)
        assert len(ii)==30
        W[1:,ii]=rng.multinomial(30,np.full(30,1/30),size=b)
    assert (W.sum(1)==180).all()
    return W
def ranking(v,f,bad,W):
    """Pooled AUROC weights every working/failing pair, even across games."""
    n=len(v)
    ii,fi=np.where(f);jj,bj=np.where(bad)
    a=v[ii,fi][:,None];b=v[jj,bj][None,:]
    wins=(a>b)+.5*(a==b)
    kernel=np.zeros((n,n));np.add.at(kernel,(ii[:,None],jj[None,:]),wins)
    na=f.sum(1);nb=bad.sum(1)
    pooled=((W@kernel)*W).sum(1)/(W@na)/(W@nb)
    ranks=np.c_[np.diag(kernel)/na/nb,((v>v[:,0,None])&f).sum(1)/na,
                ((v==v[:,0,None])&f).sum(1)/na,f[np.arange(n),v.argmax(1)],
                ((v==v.max(1,keepdims=True)).sum(1)>1)]
    counts=dict(final_wins=int(((v>v[:,0,None])&f).sum()),final_ties=int(((v==v[:,0,None])&f).sum()),
                final_pairs=int(na.sum()),top_tied=int(ranks[:,4].sum()),
                menu_pairs=int((na*nb).sum()),menu_pair_ties=int(((a==b)&(ii[:,None]==jj)).sum()))
    return np.c_[W@ranks/n,pooled],counts
def boot(stats,W):
    """Recompute empirical denominators, rates, knots and mixtures in each draw."""
    result=np.empty((len(W),len(REPS),len(AXES),len(GRID)))
    mats=[np.ascontiguousarray(stats[:,:,i]) for i in (0,2,3,7)]
    for start in range(0,len(W),400):
        w=W[start:start+400]
        y=w@mats[3]/len(stats)
        for j,mat in enumerate(mats[:3]):
            x=w@mat; x/=x[:,-1:].copy()
            for i,(xx,yy) in enumerate(zip(x,y)):
                for p,rep in enumerate(REPS):
                    k=knots(xx,rep)
                    result[start+i,p,j]=np.interp(GRID,xx[k],yy[k])
    return result
def quant(a):
    return np.quantile(a,[.025,.975],axis=0)
def interval(v):
    return [float(v[0]),*map(float,quant(v[1:]))]
def describe(b):
    z={}
    for p,rep in enumerate(REPS):
        z[rep]={}
        for j,name in enumerate(AXES):
            r=b[:,p,j]
            z[rep][name]={metric:interval(v) for metric,v in [('avg05_95',r[:,5:96].mean(1)),('q10',r[:,10]),('q50',r[:,50]),('q90',r[:,90])]}
    return z
def write(path,rows):
    with open(path,'w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader();c.writerows(rows)
def run(out,b):
    raw=Path('openings.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DIGEST
    data=json.loads(raw);panel=data['panel']
    W=draws(panel,b)
    summary={'draws':b,'seed':SEED,'models':{}}
    numeric=[]; mixtures=[]; comparisons=[]; anchors=[]
    globalerr=np.zeros(b);globalavg=np.zeros(b);centralerr=np.zeros(b)
    for model,rec in data['models'].items():
        print('Analyzing',model,flush=True)
        tau=rec['cutoffs']
        z=dict(cutoffs=tau,ranking={},matched={},plateaus={},opening={},anchor_contrasts={})
        summary['models'][model]=z
        rank={}; curves={}; fixed={}
        for p in PROMPTS:
            cuts,stats,ties,v,f,bad=design(panel,rec['scores'][p])
            total=stats.sum(0)
            rate=rates(total)
            assert np.array_equal(total[-1,:3],[1019,540,479])
            assert np.all(total[[0,-1],7]==180)
            rank[p],counts=ranking(v,f,bad,W)
            z['ranking'][p]=dict(zip(RANK,map(interval,rank[p].T)),**counts)
            z['opening'][p]={}
            for target,t in tau.items():
                i=np.searchsorted(-cuts,-t,side='left')
                fixed[p,target]=W@stats[:,i,7]/len(panel)
                r=dict(model=model,prompt=p,cutoff_source=target,cutoff=t,
                       failures=int(total[i,7]),defaults=int(total[i,4]),**dict(zip(NAMES,rate[i])))
                anchors.append(r);z['opening'][p][target]=r
            for i,t in enumerate(cuts):
                numeric.append(dict(model=model,prompt=p,policy=i,cutoff=t,tied=int(ties[i]),
                        passing_failures=int(total[i,5]),fallback_failures=int(total[i,6]),
                        **dict(zip(NAMES,rate[i]))))
            curves[p]=boot(stats,W)
            z['plateaus'][p]={}
            for j,axis in enumerate(AXES):
                col=NAMES.index(axis)
                x=rate[:,col]
                l=knots(x,'strictest');h=knots(x,'permissive')
                z['plateaus'][p][axis]=dict(n_rates=len(l),n_repeated=int((l<h).sum()),
                    max_failure_span=float(max(np.ptp(rate[m:n+1,7]) for m,n in zip(l,h))))
                for r,rep in enumerate(REPS):
                    l,h,w=mixes(x,rep)
                    rr=(1-w[:,None])*rate[l]+w[:,None]*rate[h]
                    assert np.allclose(rr[:,7],curves[p][0,r,j])
                    for i,q in enumerate(GRID):
                        mixtures.append(dict(model=model,prompt=p,axis=axis,representative=rep,q=q,
                            policy_low=int(l[i]),cutoff_low=cuts[l[i]],policy_high=int(h[i]),cutoff_high=cuts[h[i]],
                            weight_high=w[i],**dict(zip(NAMES,rr[i]))))
        if model=='qwen3.5-9b':
            assert [z['opening'][p][t]['failures'] for t in ['blind','aware'] for p in ['blind','aware']]==[18,125,166,140]
            assert [z['opening'][p][t]['defaults'] for t in ['blind','aware'] for p in ['blind','aware']]==[9,0,166,88]
        for p,t in CONTRASTS:
            name=p+'-'+t
            z['ranking'][name]=dict(zip(RANK,map(interval,(rank[p]-rank[t]).T)))
            z['anchor_contrasts'][name]={cut:interval(fixed[p,cut]-fixed[t,cut]) for cut in tau}
            z['anchor_contrasts'][name]['own']=interval(fixed[p,p]-fixed[t,t])
            d=curves[p]-curves[t]
            z['matched'][name]=describe(d)
            err=np.abs(d[1:]-d[0])
            avg=d[:,:,:,5:96].mean(3)
            maxerr=err.max(axis=(1,2,3))
            width=float(np.quantile(maxerr,.95))
            z['matched'][name]['joint_grid_halfwidth']=width
            if name=='aware-blind':
                globalerr=np.maximum(globalerr,maxerr)
                centralerr=np.maximum(centralerr,err[:,:,:,5:96].max(axis=(1,2,3)))
                globalavg=np.maximum(globalavg,np.abs(avg[1:]-avg[0]).max(axis=(1,2)))
            lo,hi=quant(d[1:])
            for r,rep in enumerate(REPS):
                for j,axis in enumerate(AXES):
                    for i,q in enumerate(GRID):
                        e=d[0,r,j,i]
                        comparisons.append(dict(model=model,contrast=name,axis=axis,representative=rep,q=q,
                            difference=e,point_lo=lo[r,j,i],point_hi=hi[r,j,i],
                            joint_lo=max(-1,e-width),joint_hi=min(1,e+width)))
    gw=float(np.quantile(globalerr,.95))
    cw=float(np.quantile(centralerr,.95))
    summary.update(global_grid_halfwidth=gw,global_central_grid_halfwidth=cw,global_central_mean_halfwidth=float(np.quantile(globalavg,.95)))
    for r in comparisons:
        central=(.05<=r['q']<=.95 and r['contrast']=='aware-blind')
        r.update(central_lo=max(-1,r['difference']-cw) if central else '',
                 central_hi=min(1,r['difference']+cw) if central else '',global_lo=max(-1,r['difference']-gw) if r['contrast']=='aware-blind' else '',
                 global_hi=min(1,r['difference']+gw) if r['contrast']=='aware-blind' else '')
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for name,rows in [('thresholds',numeric),('mixtures',mixtures),('differences',comparisons),('anchors',anchors)]:
        write(out/(name+'.csv'),rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--draws',type=int,default=10000)
    a=p.parse_args()
    run(a.out,a.draws)
