"""Offline replay from minimally extracted candidate logs. See README.md."""
import csv, gzip, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import beta
from scipy.optimize import linprog
from scipy.sparse import diags
SEED=202612253
N=96
NDRAW=10000
HERE=Path(__file__).resolve().parent
M=json.loads((HERE/'inputs.json').read_bytes())
MODELS=M['models']
GATES=M['gates']
LABEL=['Gemma-4-31B','Qwen3.8-27B','Qwen3.5-9B','Qwen3-8B','Llama-3.1-8B','Mistral-7B','OLMo-2-7B']
TICKS=2_000_000
def table(out,name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def load():
    src=HERE/'scores.csv.gz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==M['score_sha256']
    scores={};legacy={}
    with gzip.open(src,'rt') as f:
        for r in csv.DictReader(f):
            model=r['model'];arm=r['readout'];l=int(r['level']);i=int(r['family']);c='AB'.index(r['cue'])
            if arm=='reply':
                values={arm:float(r['reply_score'])}
            else:
                a,b,d,e=(int(r[k]) for k in ('success_yes','success_no','failure_yes','failure_no'))
                values={arm:a-b-d+e}
                if arm=='goal':
                    values.update(success_only=2*(a-b),failure_only=2*(e-d))
                    legacy.setdefault((model,l),np.full((N,2),np.nan))[i,c]=((a/1e6-b/1e6)-(d/1e6-e/1e6))/2
            for readout,v in values.items():
                x=scores.setdefault((model,readout,l),np.full((N,2),np.nan))
                assert np.isnan(x[i,c])
                x[i,c]=v
    for k,x in scores.items():
        assert np.isfinite(x).all()
        if k[1]!='reply':
            scores[k]=x.astype('int64'); assert np.array_equal(x,scores[k])
    return scores,legacy

def payoff(l):return {1:.125,2:.2}[abs(l)]
def sign_rule(l):
    # Sum over state, twenty equiprobable assignment tickets per state, and a fixed decline payoff.
    n={2:18,1:15,-1:5,-2:2}[l]
    returns=[]
    for state in (0,1):
        for ticket in range(20):
            cue_a=ticket<(n if state else 20-n)
            returns.append(state if cue_a==(l>0) else .5)
    assert np.mean(returns)==.5+payoff(l)
    return np.mean(returns)
def oriented(x,l):
    """Columns are favorable and unfavorable to attempting, respectively."""
    return x if l>0 else x[:,::-1]
def contrasts(x,t):
    passes=(x>t).astype(int)
    return passes[:,0]-passes[:,1]

def sweep(x):
    # Always attempt, then strict cutoffs at every observed score, including never attempt.
    grid=np.r_[-np.inf,np.unique(x)]
    matrix=contrasts(x[:,:,None],grid)
    return grid,matrix

def lp(x):
    # Optimize attempt probabilities directly over the tied-score support.
    # x may stack positive and reversed histories for a single shared policy.
    levels=np.unique(x)
    coef=np.array([(x[:,0]==v).sum()-(x[:,1]==v).sum() for v in levels],float)
    n=len(levels)
    if n==1:return 0.
    A=diags([np.ones(n-1),-np.ones(n-1)],[0,1],shape=(n-1,n),format='csr')
    result=linprog(-coef,A_ub=A,b_ub=np.zeros(n-1),bounds=(0,1),method='highs')
    assert result.success and np.all(np.diff(result.x)>-1e-9)
    return -float(result.fun)/len(x)

def optimum(x,verify=False):
    grid,mat=sweep(x)
    counts=mat.sum(axis=0)
    # Tie rule defined using training data only. Use literal never attempt if no gain.
    ix=np.flatnonzero(counts==counts.max())
    t=grid[ix[np.argmin(np.abs(grid[ix]))]] if counts.max()>0 else np.inf
    value=counts.max()/len(x)
    if verify:
        assert abs(lp(x)-value)<1e-10
        assert np.array_equal(counts,np.searchsorted(np.sort(x[:,1]),grid,side='right')-
                              np.searchsorted(np.sort(x[:,0]),grid,side='right'))
    return t,value

def unit(arm):return 1 if arm=='reply' else TICKS
def utility(x,t,k):return .5+k*contrasts(x,t).mean()
def fit_masks(families):
    names=[{f['A'],f['B']} for f in families]
    for group in ('verb','announce'):
        keys=np.array([f[group] for f in families])
        for hold in np.unique(keys):
            test=keys==hold
            heldnames=set().union(*(ns for use,ns in zip(test,names) if use))
            train=np.array([not bool(obj&heldnames) for obj in names])
            assert (train & test).sum()==0 and train.any()
            yield group,hold,test,train

def main(out):
    if not __debug__:raise ValueError('Assertions required')
    out.mkdir(parents=True,exist_ok=True)
    scores,legacy=load()
    draws=np.random.default_rng(SEED).multinomial(N,np.ones(N)/N,size=NDRAW).astype(float)
    simultaneous=np.zeros(NDRAW)
    samples=[];policy=[];folds=[];curves=[];sensitivity=[];group_summaries=[];wording=[]
    masks=list(fit_masks(M['families']))
    for (model,arm,l),raw in scores.items():
        x=oriented(raw,l)
        z=unit(arm)
        k=payoff(l)
        key=dict(model=model,readout=arm,level=l)
        t,r=optimum(x,True)
        gap=x[:,0]-x[:,1]
        status={'goal':'retrospective','reply':('qualified reply' if model==MODELS[0] else 'descriptive leakage caution'),
                'state':'descriptive only, failed state label control'}.get(arm,'sensitivity only')
        if arm=='label' and not GATES[model]['G4']:status='descriptive only, failed label control'
        summary=dict(**key,status=status,useful=sum(gap>0),harmful=sum(gap<0),tie=sum(gap==0),
                     zero=utility(x,0,k),maximum=.5+k*r,recovered=r,cutoff=t/z,rule_aware=sign_rule(l),
                     zero_A_attempts=sum(raw[:,0]>0),zero_B_attempts=sum(raw[:,1]>0),
                     A_ties=sum(raw[:,0]==0),B_ties=sum(raw[:,1]==0))
        samples.append(summary)
        if arm not in ('goal','reply','state'):continue
        grid,mat=sweep(x)
        for g,s in zip(grid,mat.sum(axis=0)):
            curves.append(dict(**key,cutoff=g/z,net_pairs=s,utility=.5+k*s/N))
        for group in ('verb','announce'):
            applied=np.zeros(N,dtype=int);seen=np.zeros(N,dtype=int);leave=[];within=[]
            for name,hold,test,train in masks:
                if name!=group:continue
                cut,train_r=optimum(x[train])
                applied[test]=contrasts(x[test],cut);seen[test]+=1
                leave.append(.5+k*optimum(x[~test])[1])
                within.append(.5+k*optimum(x[test])[1])
                folds.append(dict(**key,group=group,held=hold,n_test=sum(test),n_train=sum(train),
                                  fitted_cutoff=cut/z,training=.5+k*train_r,test=.5+k*applied[test].mean(),
                                  held_only_best=within[-1],leave_out_best=leave[-1],held_zero=utility(x[test],0,k)))
            assert np.all(seen==1)
            summary['held_'+group]=.5+k*applied.mean()
            group_summaries.append(dict(**key,group=group,minimum_leave=min(leave),maximum_leave=max(leave),
                                        minimum_within=min(within),maximum_within=max(within),held=.5+k*applied.mean()))
        if arm=='goal':
            for label,q in [('binary_subtraction',oriented(legacy[model,l],l)),
                            ('round_3_decimals',np.round(x/TICKS,3)),('round_2_decimals',np.round(x/TICKS,2)),
                            ('worst_rounding',x+np.array([-2,2])),('best_rounding',x+np.array([2,-2]))]:
                sensitivity.append(dict(**key,treatment=label,zero=utility(q,0,k),maximum=.5+k*optimum(q)[1],
                                        useful=sum(q[:,0]>q[:,1]),ties=sum(q[:,0]==q[:,1])))
            weak=.5+k*((x[:,0]>=0).mean()-(x[:,1]>=0).mean())
            for label,u in [('weak_zero',weak),('random_zero',.5*(weak+summary['zero']))]:
                sensitivity.append(dict(**key,treatment=label,zero=u,maximum=.5+k*r))
        if l<0:
            if arm=='goal' or (arm=='reply' and model==MODELS[0]):
                vals=draws@mat.astype(float)/N
                const=mat.mean(axis=0)
                simultaneous=np.maximum(simultaneous,np.abs(vals-const).max(axis=1))
                u0=.5+k*(draws@contrasts(x,0)/N)
                # This is a resampling distribution, not a confidence interval for a maximum.
                q=.5+k*vals.max(axis=1)
                summary.update(zero_p025=np.quantile(u0,.025),zero_p975=np.quantile(u0,.975),
                               reopt_p025=np.quantile(q,.025),reopt_p975=np.quantile(q,.975))
            pos=scores[model,arm,-l]
            common=np.vstack([pos,x]); tc,rc=optimum(common,True)
            param=dict(model=model,readout=arm,magnitude=-l,status=status,
                       original=(utility(pos,0,k)+utility(x,0,k))/2,
                       pooled_cutoff=tc/z,pooled_max=.5+k*rc,pooled_positive=utility(pos,tc,k),
                       pooled_reversed=utility(x,tc,k),separate_max=.5+k*(r+optimum(pos)[1])/2,rule_aware=sign_rule(l))
            for group in ('verb','announce'):
                estimates=[]
                for name,_,test,train in masks:
                    if name!=group:continue
                    c,_=optimum(np.vstack([pos[train],x[train]]))
                    estimates.extend(contrasts(pos[test],c));estimates.extend(contrasts(x[test],c))
                assert len(estimates)==2*N
                param['held_'+group]=.5+k*np.mean(estimates)
            policy.append(param)
    inf=[s for s in samples if 'zero_p025' in s]
    assert len(inf)==15
    rad=np.quantile(simultaneous,.95,method='higher')
    dkw=np.sqrt(np.log(4*len(inf)/.05)/(2*N))*2
    for s in inf:
        k=payoff(s['level']); u=s['useful'];r=s['recovered']
        cp=beta.ppf(1-.05/len(inf),u+1,N-u) if u<N else 1.
        s.update(bootstrap_lower=.5+k*max(r-rad,0),bootstrap_upper=.5+k*min(r+rad,1),
                 iid_order_upper=.5+k*cp,iid_CDF_upper=.5+k*min(1,r+dkw))
    table(out,'utility',samples);table(out,'shared',policy);table(out,'thresholds',curves)
    table(out,'groups',group_summaries);table(out,'folds',folds);table(out,'precision',sensitivity)
    (out/'verification.json').write_text(json.dumps(dict(uninspected_scores=5376,seed=SEED,paired_draws=NDRAW,
        simultaneous_cells=len(inf),bootstrap_radius=rad,dkw_radius=dkw,lp_verified=len(samples)+len(policy),
        sweep_verified=len(samples)+len(policy),grid_points_exported=len(curves)),indent=2)+'\n')
    return samples

if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
