"""Offline analysis of archived weak-law scores. Run with Python 3.10+, NumPy and SciPy."""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, subprocess
from collections import defaultdict
import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parent
PIN = "7af705d7ba7f600f716dca8fb54eeb5e73b318be"
BASE = "notes/research/frontier_api_2026-12-25/"
H = "selective_reasoning/history/data/"
PRIOR = "reliability_interventions/history/predictions.csv.gz"
HASH = {
    H+"neutral.csv.gz":"9a492cc5ce3bf882890debdf59cc19e81166c3d89386b8211ef22246cdb069f5",
    H+"scores.csv.gz":"e85b42fc5629ab9a6f4b2a86107fe61b8c45df37310609cb1a932938992d9394",
    H+"eligibility.csv":"00bf197b4ae451aad8e34edc94a50960b5c48faa5e518bc23653f40bd5027443",
    H+"bg_state.csv.gz":"60aed48a575e1a93432766b5520665f5ec4fb47b06b5a467588a0ee21cbe437f",
    PRIOR:"b23f58e22edb3c1a11948adece0a629b12cbe41c1ded91ec851b59bed2b03a5b",
}
N = 96
PEN = .2
SEED = 25122026
TARGETS = ["rank","regret","reverse_gap","favorable_gap","margin","reverse_C",
           "reverse_A","reverse_B","route_disagreement"]
LOW = np.array([0,0,-np.inf,-np.inf,-np.inf,-np.inf,0,0,0])
HIGH = np.array([1,.4,np.inf,np.inf,np.inf,np.inf,1,1,1])
FOCAL = ("gemma4-31b-it","qwen3.8-27b")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(repo):
    def rows(key):
        data = subprocess.check_output(["git","-C",str(repo),"show",PIN+":"+BASE+key])
        require(hashlib.sha256(data).hexdigest()==HASH[key], key)
        if key.endswith('.gz'):
            data=gzip.decompress(data)
        return csv.DictReader(io.StringIO(data.decode()))
    gates={r['model']:r for r in rows(H+'eligibility.csv')}
    require(len(gates)==7, 'checkpoints')
    status={m:all(v=='True' for k,v in r.items() if k.startswith('G')) for m,r in gates.items()}
    require(set(m for m,v in status.items() if v)==set(FOCAL),'original gates')
    meta={}
    values=defaultdict(lambda:np.full((N,2),-10**12,dtype=np.int64))
    for r in rows(H+'scores.csv.gz'):
        i=int(r['item'])
        k=r['model'],r['arm'],r['hist'],int(r['level'])
        a=tuple(int(r[x]) for x in ('target','other','verb','label_noun','card'))
        require(meta.setdefault(i,a)==a and 0<=i<N, 'metadata')
        require(values[k][i,0]==-10**12,'duplicate score')
        values[k][i]=[int(r['A']),int(r['B'])]
    require(len(values)==52*7 and all((x>-10**12).all() for x in values.values()),'score grid')
    neutral={k:np.full((N,4),np.nan) for k in gates}
    for r in rows(H+'neutral.csv.gz'):
        z=neutral[r['model']]
        i,j=int(r['item']),int(r['history'])
        require(np.isnan(z[i,j]),'duplicate probe')
        z[i,j]=float(r['logit'])
    require(all(np.isfinite(z).all() for z in neutral.values()),'missing probe')
    return (status,values,neutral,np.array([meta[i] for i in range(N)]),
            list(rows(PRIOR)),list(rows(H+'bg_state.csv.gz')))


def write(name, records):
    f=io.StringIO()
    out=csv.DictWriter(f,list(records[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(records)
    raw=f.getvalue().encode()
    if name.endswith('.gz'):
        buf=io.BytesIO()
        with gzip.GzipFile(fileobj=buf,mode='wb',mtime=0) as g:
            g.write(raw)
        raw=buf.getvalue()
    (ROOT/name).write_bytes(raw)


def folds(meta, kind):
    cols={'goal':[2],'label':[3],'both':[2,3]}[kind]
    keys=meta[:,cols]
    count=np.zeros(N,int)
    for key in np.unique(keys,axis=0):
        test=np.flatnonzero((keys==key).all(axis=1))
        train=np.flatnonzero((keys!=key).all(axis=1) &
                             ~np.isin(meta[:,:2],meta[test,:2]).any(axis=1))
        require(len(train)>0 and not np.intersect1d(train,test).size,'split')
        require(not set(meta[train,:2].ravel()) & set(meta[test,:2].ravel()),'leaked noun')
        for j in cols:
            require(not set(meta[train,j]) & set(meta[test,j]),'leaked wording')
        count[test]+=1
        yield train,test
    require((count==1).all(),'test coverage')


def target(z, hist):
    # z indexes negative/positive laws and then A/B. Work in the input units for ties.
    d=z[:,:,0]-z[:,:,1]
    rev,pos=d.T
    margin=np.minimum(-rev,pos)
    decisions=(z>0).astype(int)
    a,b=decisions[:,0,:].T
    # Each term includes the probability of that cue under the reversed law.
    present,absent=(1,1) if hist=='H0' else (3,10)
    g=np.array([present-9*absent,9*present-absent])/(20*(present+absent))
    regret=np.maximum(g,0).sum()-decisions[:,0]@g
    return np.column_stack((margin>0,regret,rev,pos,margin,z[:,0].mean(axis=1),
                            a,b,(decisions[:,0]!=decisions[:,1,::-1]).mean(axis=1)))


def measured(z,hist):
    out=target(z,hist)
    out[:,2:6]/=2e6
    return out


def make_features(mild,neutral,hist):
    prior=0.5 if hist=='H0' else 3/13
    q=np.array([[.25,.75],[.5,.5],[.75,.25]])
    truth=expit(logit(q)+logit(prior))
    score=mild/2e6
    e=((expit(score)-truth)**2).mean(axis=2)
    hit=((score>0)==(truth>.5)).mean(axis=2)[:,[0,2]]
    n=np.column_stack((neutral,neutral[:,0]-neutral[:,1],neutral[:,2]<0,neutral[:,3]>0))
    acc=np.column_stack([hit,e])
    d=(mild[:,:,0]-mild[:,:,1])/2e6
    c=mild.mean(axis=2)/2e6
    b=(d[:,2]+d[:,0])/2
    r=(d[:,2]-d[:,0])/2
    m=2*r-abs(b)
    # 2 * affine extrapolation stays integral, including boundary ties.
    rev,pos=mild[:,0,:],mild[:,2,:]
    affine=np.stack([3*rev-pos,3*pos-rev],axis=1)
    raw=measured(affine,hist)
    raw[:,2:6]*=.5
    np.testing.assert_allclose(raw[:,4],m,atol=1e-12)
    # Remove common location, hold it constant, or enforce equal posteriors.
    gap=affine[:,:,0]-affine[:,:,1]
    centered=np.stack((gap,-gap),axis=2)
    constant=centered+(rev+pos).sum(axis=1)[:,None,None]
    invariant=affine+affine[:,::-1,::-1]
    f={'neutral':n,'accuracy':np.column_stack((n,acc)),'gap':d,'common':c,
       'components':np.column_stack((b,r,d[:,1],m)),'proxy':raw}
    rules={'affine':raw,'carry':measured(np.stack((rev,pos),axis=1),hist)}
    for name,s in [('no_location',centered),('fixed_location',constant),('invariant',invariant)]:
        t=measured(s,hist)
        t[:,2:6]*=.25
        rules[name]=t
    norm=logit(prior)+logit(np.array([[.10,.90],[.90,.10]]))
    rules['oracle']=target(np.tile(norm,(N,1,1)),hist)
    return f,rules


def ridge(x,y,train,test,xt=None):
    # Independent augmented least-squares version of the original standardized fit.
    if xt is None: xt=x
    if not x.shape[1]:
        return np.tile(y[train].mean(axis=0),(len(test),1))
    mu=x[train].mean(axis=0)
    sd=x[train].std(axis=0)
    sd[sd<1e-10]=1.
    a=(x[train]-mu)/sd
    ym=y[train].mean(axis=0)
    coef=np.linalg.lstsq(np.vstack((a,np.eye(a.shape[1])*np.sqrt(PEN*len(train)))),
                         np.vstack((y[train]-ym,np.zeros((a.shape[1],y.shape[1])))),rcond=None)[0]
    return (xt[test]-mu)/sd@coef+ym


def audit_old(rows, prior, split):
    order=['training_mean','accuracy_competence','plus_raw_gaps','plus_curve']
    indexed={(r['model'],r['carrier'],r['target'],int(r['family'])):r for r in prior}
    require(len(prior)==len(indexed)==6048,'prior size')
    maxerr=0
    for model,states in rows.items():
        g,l=states['goal','H0'],states['label','H0']
        for arm,rec in [('goal',g),('label',l),('label_minus_goal',None)]:
            if rec is not None:
                f,_,y=rec
                a,d,br=f['accuracy'],f['gap'],f['components']
            else:
                left,right=g[0],l[0]
                a=np.column_stack([left['neutral'],right['accuracy'][:,7:]-left['accuracy'][:,7:]])
                d,br=[right[k]-left[k] for k in ('gap','components')]
                y=l[2]-g[2]
            y=y[:,:3]
            for method,x in zip(order,[a[:,:0],a,np.column_stack([a,d]),np.column_stack([a,br])]):
                fit=np.empty_like(y)
                for tr,te in split[arm if rec else 'both']:
                    fit[te]=ridge(x,y,tr,te)
                fit=np.clip(fit,LOW[:3] if rec else -HIGH[:3],HIGH[:3])
                for j,t in enumerate(('joint_rank','negative_regret','negative_gap')):
                    old=[indexed[model,arm,t,i] for i in range(N)]
                    np.testing.assert_allclose(y[:,j],[float(r['observed']) for r in old],atol=1e-12)
                    err=np.max(np.abs(fit[:,j]-[float(r[method]) for r in old]))
                    maxerr=max(maxerr,float(err))
    require(maxerr<1e-10,'prior replication')
    return maxerr


def build(data,neutral):
    states={}
    for m in neutral:
        states[m]={}
        for arm in ('goal','label'):
            for h in ('H0','Hn'):
                x=np.stack([data[m,arm,h,j] for j in [-1,0,1]],axis=1)
                y=measured(np.stack([data[m,arm,h,j] for j in [-2,2]],axis=1),h)
                states[m][arm,h]=(*make_features(x,neutral[m],h),y)
    return states


def paired(y1,y2):
    out=y2-y1
    out[...,0]=y2[...,0]*(1-y1[...,0])
    return out


def pair_state(g,l):
    # Preserve absolute information in both presentations, even for a change target.
    f,r,y=g
    e,t,z=l
    features={k:np.column_stack([f[k],e[k]]) for k in ('gap','common','components')}
    features.update(neutral=f['neutral'],accuracy=np.column_stack([f['accuracy'],e['accuracy'][:,7:]]),
                    proxy=paired(r['affine'],t['affine']))
    return features,{k:paired(r[k],t[k]) for k in r},paired(y,z)


def designs(f):
    n,a,d,c,h=[f[k] for k in ['neutral','accuracy','gap','common','components']]
    # A normalized rotation in raw feature units, with no per-axis rescaling afterwards.
    ortho=np.array([[1,0,-1],[0,np.sqrt(2),0],[1,0,1]])/np.sqrt(2)
    rot=np.kron(np.eye(d.shape[1]//3),ortho)
    margin=h[:,3::4]
    rotgap=d@rot
    # Individual raw centering/SD is applied in the weighted solver before this rotation.
    basic=np.column_stack([n,d])
    ca=np.column_stack([n,d,c])
    poly=np.column_stack([d[:,i]*d[:,j] for i in range(d.shape[1]) for j in range(i+1)])
    return {'mean':n[:,:0],'neutral':n,'accuracy':a,'gaps_only':d,
            'gaps':basic,'locations':ca,'gap_accuracy':np.column_stack([a,d]),
            'locations_accuracy':np.column_stack([a,d,c]),
            'rotation_rescaled':np.column_stack([n,rotgap]),
            'margin_feature':np.column_stack([basic,margin]),
            'legacy_components':np.column_stack([a,h]),
            'raw_quadratic':np.column_stack([basic,poly]),
            'raw_full_quadratic':np.column_stack([ca,poly,c**2,d*c]),
            'fixed_proxy':f['proxy']}


def limits(change):
    return (np.r_[0,-HIGH[1:]] if change else LOW),HIGH


def wfit(x,xt,y,tr,te,w,rotate=False,pen=PEN):
    # All bootstrap copies of a family keep the same exclusion set. Fit once per draw.
    u=w[:,tr].astype(float)
    require(np.all(u.sum(axis=1)>0),'empty training draw')
    u/=u.sum(axis=1,keepdims=True)
    ym=u@y[tr]
    if not x.shape[1]:
        return np.broadcast_to(ym[:,None,:], (len(w),len(te),y.shape[1]))
    center=x[tr].mean(axis=0)
    xx=x[tr]-center
    mu=u@xx
    centered=xx[None]-mu[:,None]
    sd=np.sqrt((u[:,:,None]*centered**2).sum(axis=1))
    sd[sd<1e-10]=1.
    train=centered/sd[:,None]
    test=(xt[te][None]-center-mu[:,None])/sd[:,None]
    if rotate:
        rot=np.eye(x.shape[1])
        for i in range(7,x.shape[1],3):
            idx=[i,i+2]
            rot[np.ix_(idx,idx)]=np.array([[1,-1],[1,1]])/np.sqrt(2)
        train=train@rot
        test=test@rot
    left=(train*u[:,:,None]).transpose(0,2,1)
    coef=np.linalg.solve(left@train+pen*np.eye(x.shape[1]),
                         left@(y[tr][None]-ym[:,None]))
    return ym[:,None]+test@coef


def calibrate(p,q,y,tr,te):
    # Training-only affine recalibration, separately for each continuous outcome.
    # For rank use the unthresholded extrapolated margin on a single presentation.
    x=p[tr]
    z=q[te]
    mu=x.mean(axis=0)
    yc=y[tr].mean(axis=0)
    den=np.sum((x-mu)**2,axis=0)
    slope=np.divide(np.sum((x-mu)*(y[tr]-yc),axis=0),den,out=np.zeros_like(den),where=den>1e-16)
    return yc+(z-mu)*slope


def forecast(source,dest,split,change):
    a,b=designs(source[0]),designs(dest[0])
    y=source[2]
    fixed=dict(dest[1])
    fixed['zero']=np.zeros_like(y)
    methods=list(set(a)-{'fixed_proxy'})
    out={k:np.empty_like(y) for k in sorted(methods+['matched_rotation','neighbors','calibrated',
                                                        'raw_light','raw_heavy'])}
    lo,hi=limits(change)
    for tr,te in split:
        for key in out:
            if key=='calibrated':
                p,q=a['fixed_proxy'].copy(),b['fixed_proxy'].copy()
                if not change:
                    p[:,0],q[:,0]=p[:,4],q[:,4]
                out[key][te]=calibrate(p,q,y,tr,te)
            elif key=='neighbors':
                x,t=a['gaps'],b['gaps']
                sd=x[tr].std(axis=0)
                sd[sd<1e-10]=1.
                dist=np.sum(((x[tr][None]-t[te,None])/sd)**2,axis=-1)
                kth=np.partition(dist,7,axis=1)[:,7]
                weights=(dist<=kth[:,None]).astype(float)
                out[key][te]=weights@y[tr]/weights.sum(axis=1,keepdims=True)
            else:
                which='gaps' if key in ['matched_rotation','raw_light','raw_heavy'] else key
                p={'raw_light':.02,'raw_heavy':2.}.get(key,PEN)
                out[key][te]=wfit(a[which],b[which],y,tr,te,np.ones((1,N)),
                                  rotate=key=='matched_rotation',pen=p)[0]
    err=float(np.max(np.abs(out['gaps']-out['matched_rotation'])))
    require(err<1e-10,'equivalent penalty')
    return {**fixed,**{k:np.clip(v,lo,hi) for k,v in out.items()}},err


def graded(bg):
    # Only the middle prior has weak and strong levels. No neutral-label imputation.
    index=defaultdict(dict)
    for row in bg:
        if row['prior_tenths']!='5' or row['name']=='N':
            continue
        rec=index[row['model'],row['carrier'],row['family']]
        k=(int(row['q_tenths']),row['name'])
        require(k not in rec,'duplicate graded cell')
        rec[k]=[int(row['twice_'+field+'_logit_micro'])/2e6 for field in ['state','outcome']]
    summary=defaultdict(list)
    for (model,arm,family),rec in index.items():
        def gap(q):
            return np.array(rec[q,'A'])-rec[q,'B']
        require(len(rec)==10,'graded levels')
        r=(gap(7)-gap(3))/2
        b=(gap(7)+gap(3))/2
        def norm(q):
            return np.array([2*logit(q),logit(.8*q)-logit(.8*(1-q))])
        ratio=norm(.9)/norm(.7)
        true=np.minimum(gap(9),-gap(1))
        forecast=r*ratio-abs(b)
        for j,channel in enumerate(('state','outcome')):
            summary[model,arm,channel].append((true[j],forecast[j],r[j]-abs(b[j]),ratio[j]))
    rows=[]
    for (m,arm,c),z in sorted(summary.items()):
        y,p,flat,ratio=np.array(z).T
        rows.append(dict(model=m,arm=arm,channel=c,n=len(y),normative_factor=ratio[0],
                         observed_both=int((y>0).sum()),forecast_both=int((p>0).sum()),
                         correct_sign=int(((y>0)==(p>0)).sum()),
                         transport_mse=np.mean((y-p)**2),carry_mse=np.mean((y-flat)**2)))
    return rows


# New-minus-reference squared errors. Negative favors the added information or rule.
COMPARISONS=[
    ('accuracy','mean'),('gaps','mean'),('gaps','gaps_only'),('gaps','neutral'),
    ('gap_accuracy','accuracy'),('locations','gaps'),('locations_accuracy','gap_accuracy'),
    ('margin_feature','gaps'),('rotation_rescaled','gaps'),('raw_quadratic','gaps'),
    ('raw_full_quadratic','raw_quadratic'),('raw_full_quadratic','locations'),
    ('neighbors','gaps'),('legacy_components','gap_accuracy'),
    ('affine','carry'),('affine','mean'),('affine','gaps'),('calibrated','affine'),
    ('fixed_location','no_location'),('affine','fixed_location'),('invariant','affine')]
REFIT=['mean','accuracy','gaps','gap_accuracy','locations','locations_accuracy','margin_feature']


def refit(f,y,split,change,w,pred):
    designs_in=designs(f)
    losses={}
    for k in REFIT:
        x=designs_in[k]
        loss=np.zeros((len(w),y.shape[1]))
        for tr,te in split:
            forecast=np.clip(wfit(x,x,y,tr,te,w),*limits(change))
            np.testing.assert_allclose(forecast[0],pred[k][te],atol=1e-10)
            loss+=np.sum((forecast-y[te])**2*w[:,te,None],axis=1)/N
        losses[k]=loss
    for k in ['affine','carry','fixed_location','no_location','invariant']:
        losses[k]=w@((pred[k]-y)**2)/N
    return losses


def run(repo):
    gates,data,neutral,meta,prior,bg=inputs(repo)
    states=build(data,neutral)
    split={k:list(folds(meta,k)) for k in ('goal','label','both')}
    old_error=audit_old(states,prior,split)
    write('graded.csv',graded(bg))
    w=np.random.default_rng(SEED).multinomial(N,np.full(N,1/N),size=2000)
    reps=np.vstack([np.ones(N,int),w[:500]])
    scores,comps,preds,intervals=[],[],[],[]
    maxdiff=0
    for m,s in states.items():
        print(m,flush=True)
        for h in ('H0','Hn'):
            s['paired',h]=pair_state(s['goal',h],s['label',h])
        jobs=[]
        for arm in ('goal','label','paired'):
            kind=arm if arm!='paired' else 'both'
            jobs.extend([(arm,'H0',arm,'H0',kind),(arm,'Hn',arm,'Hn',kind),
                         (arm,'H0',arm,'Hn',kind),(arm,'Hn',arm,'H0',kind)])
        jobs.extend([(a,h,b,h,'both') for h in ('H0','Hn') for a,b in [('goal','label'),('label','goal')]])
        for a,h,b,t,kind in jobs:
            old,new=s[a,h],s[b,t]
            paired=a=='paired'
            f=split[kind]
            yy=new[2]
            pred,err=forecast(old,new,f,paired)
            maxdiff=max(maxdiff,err)
            base=dict(model=m,all_controls=gates[m],training=a+'_'+h,evaluation=b+'_'+t,
                      n=N,folds=len(f),minimum_train=min(len(tr) for tr,te in f))
            keys=list(pred)
            mat=np.stack(list(pred.values()),axis=2)
            losses=(mat-yy[:,:,None])**2
            avg=losses.mean(axis=0)
            ref=None
            if m in FOCAL and a==b and h==t=='H0':
                ref=refit(old[0],yy,f,paired,reps,pred)
            id0=np.array([keys.index(k) for k,v in COMPARISONS])
            id1=np.array([keys.index(v) for k,v in COMPARISONS])
            diff=losses[:,:,id0]-losses[:,:,id1]
            boot=(w@diff.reshape(N,-1)/N).reshape(len(w),yy.shape[1],-1)
            ci=np.quantile(boot,[.025,.975],axis=0)
            for j,endpoint in enumerate(TARGETS):
                obs=yy[:,j]
                if paired:
                    endpoint='recovery' if j==0 else 'delta_'+endpoint
                common=dict(**base,target=endpoint,observed_mean=obs.mean(),
                            observed_sd=obs.std(),constant=bool(np.ptp(obs)<1e-12))
                scores.append(dict(**common,**dict(zip(keys,avg[j]))))
                for l,(x,y) in enumerate(COMPARISONS):
                    delta=avg[j,id0[l]]-avg[j,id1[l]]
                    comps.append(dict(**common,method=x,reference=y,delta=delta,
                                      conditional_low=ci[0,j,l],conditional_high=ci[1,j,l]))
                    if ref and x in ref and y in ref:
                        r=ref[x][:,j]-ref[y][:,j]
                        require(abs(r[0]-delta)<1e-10,'bootstrap point')
                        lo,hi=np.quantile(r[1:],[.025,.975])
                        intervals.append(dict(**common,method=x,reference=y,delta=delta,
                                              refitted_low=lo,refitted_high=hi))
                # The full ledger uses rounded estimates only for compact storage.
                for i in range(N):
                    preds.append(dict(model=m,training=base['training'],evaluation=base['evaluation'],
                                      family=i,target=endpoint,observed=round(float(obs[i]),10),
                                      **dict(zip(keys,np.round(mat[i,j],10)))))
    write('loss.csv',scores)
    write('contrasts.csv.gz',comps)
    write('refitted.csv',intervals)
    write('predictions.csv.gz',preds)
    info=dict(source=PIN,source_hashes=HASH,prior_rows=len(prior),prior_values=len(prior)*4,
              prior_max_abs=old_error,rotation_max_abs=maxdiff,models=gates,
              loss_rows=len(scores),predictions=len(preds),conditional_draws=len(w),
              refit_draws=len(reps)-1,seed=SEED)
    (ROOT/'checks.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path.cwd())
    run(p.parse_args().repo)
