"""Retrospective, family-excluded shift transfer. No new or sealed games."""
from pathlib import Path
import numpy as np, json, csv, hashlib, sys
out=Path(__file__).resolve().parent
raw=json.loads((out/'openings.json').read_text())
replay=out.parent/'replay/results'
D={(r['model'],r['game'],r['arm']):r for r in raw}
models=sorted({m for m,g,a in D})
names=sorted({g for m,g,a in D})
train=[g for g in names if int(g[-3:])<15]
test=[g for g in names if g not in train]
assert len(train)==len(test)==90 and len(D)==2160
def family(m):return 'Qwen' if m.startswith('qwen') else m
def vec(r):return np.asarray(r['scores'])
from selection import idx
def cost(r,x,policy,cut):
    return 1-np.asarray(r['feas'],int)[idx(x,policy,cut)]
def refkey(r):return (r['depth'],tuple(r['feas']))
def fit(m,arm):
    donors=[t for t in models if family(t)!=family(m)]
    # Scale is fit on reference prompts only, separately for each model.
    scale={t:np.std(np.concatenate([vec(D[t,g,arm]) for g in train])) for t in [m]+donors}
    return donors,scale
def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def predict():
    rows=[]
    for m in models:
        for arm in ['B','N']:
            donors,scale=fit(m,arm)
            donor={}
            for t in donors:
                for g in train:
                    b=D[t,g,arm];a=D[t,g,'A']
                    assert b['actions']==a['actions'] and b['feas']==a['feas']
                    donor.setdefault(refkey(b),[]).append((t,b,a))
            for g in test:
                b=D[m,g,arm];v=vec(b)
                group=donor[refkey(b)]
                # Only pre-existing cutoff constants, no evaluation A vectors.
                tau=D[m,train[0],'A']
                shift=np.stack([(vec(a)-vec(z))*scale[m]/scale[t] for t,z,a in group])
                for policy in ['cut','cut20','max']:
                    k='cut' if policy=='max' else policy
                    y=cost(b,v,policy,b[k])
                    d=cost(b,v+shift,policy,tau[k])
                    observed=np.array([cost(a,vec(a),policy,a[k]) for t,z,a in group])
                    base=np.array([cost(z,vec(z),policy,z[k]) for t,z,a in group])
                    same=observed[base==y]
                    # Candidate error baseline, independent pass rates by rank and feasibility.
                    acc=np.stack([vec(a)>a[k] for t,z,a in group]).mean(0)
                    prob=acc*np.cumprod(np.r_[1,1-acc[:-1]])
                    prob[0]+=1-prob.sum()
                    row=dict(model=m,arm=arm,policy=policy,game=g,reference=int(y),donors=len(group),
                        zero=0.,depth=float(observed.mean()-base.mean()),structure=float(observed.mean()-y),
                        conditional=float((same.mean() if len(same) else observed.mean())-y),
                        cutoff=float(cost(b,v,policy,tau[k])-y),
                        movement=float(cost(b,v+shift.mean(0),policy,tau[k])-y),
                        independent=float(prob@(1-np.array(b['feas']))-y) if policy!='max' else '',
                        transport=float(d.mean()-y),p_harm=float((d>y).mean()),p_help=float((d<y).mean()),
                        pred_lo=float(np.quantile(d-y,.025,method='inverted_cdf')),pred_hi=float(np.quantile(d-y,.975,method='inverted_cdf')))
                    rows.append(row)
    write('predictions.csv',rows)
def assess():
    rows=list(csv.DictReader((out/'predictions.csv').open()))
    results=[]
    for m in models:
        for arm in ['B','N']:
            for policy in ['cut','cut20','max']:
                group=[r for r in rows if (r['model'],r['arm'],r['policy'])==(m,arm,policy)]
                assert [r['game'] for r in group]==test
                def field(k):return np.array([float(r[k]) for r in group])
                y=[]
                for g in test:
                    a=D[m,g,'A']
                    y.append(cost(a,vec(a),policy,a['cut20' if policy=='cut20' else 'cut']))
                truth=np.array(y)-field('reference')
                rng=np.random.default_rng(251225)
                ids=np.concatenate([rng.integers(i,i+15,(10000,15)) for i in range(0,90,15)],axis=1)
                loss=(field('transport')-truth)**2
                for method in ['zero','depth','structure','conditional','cutoff','movement','independent','transport']:
                    if method=='independent' and policy=='max':continue
                    pred=field(method); mse=(pred-truth)**2
                    delta=loss-mse
                    lo,hi=np.quantile(delta[ids].mean(1),[.025,.975])
                    results.append(dict(model=m,arm=arm,policy=policy,method=method,actual=truth.mean(),pred=pred.mean(),
                     mse=mse.mean(),transfer_minus_method=delta.mean(),lo=lo,hi=hi,actual_harm=(truth>0).mean(),
                     actual_help=(truth<0).mean(),forecast_harm=field('p_harm').mean(),forecast_help=field('p_help').mean(),
                     cover=((truth>=field('pred_lo'))&(truth<=field('pred_hi'))).mean(),
                     width=np.mean(field('pred_hi')-field('pred_lo')),calibration_bias=(pred-truth).mean()))
    write('forecast_results.csv',results)
if __name__=='__main__':
    if sys.argv[1]=='predict':predict()
    elif sys.argv[1]=='assess':assess()
    else:raise ValueError()
