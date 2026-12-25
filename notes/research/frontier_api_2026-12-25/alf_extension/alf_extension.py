"""Frozen ALFWorld repaired-history extension. No networking or credential handling."""
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PIN='ec6d9fbc7f1530747fdf5208888645d1e9e20ddb7030b1399529c759d919e521'
PILOT='59288fadf357dc86dcfbcb02a313027a38d010b45d216eb61d3925ac6f16a2a4'
N,PAIRS,GAMES=1808,226,80
ARMS=('aware','neutral','swapped','blind')


def read(path,pin):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:
        raise ValueError('ALF input changed')
    return [json.loads(line) for line in raw.splitlines()]


def manifest(prob):
    if type(prob) is not bool:
        raise ValueError('invalid score mode')
    rows=read(HERE/'alf_repair.jsonl',PIN)
    for r in rows:
        r['logprobs']=prob
    return rows,PIN


def checked(source,reference):
    if isinstance(source,(Path,str)):
        source=[json.loads(line) for line in Path(source).read_bytes().splitlines()]
    index={r['id']:r for r in source}
    if len(source)!=len(index) or set(index)!={r['id'] for r in reference}:
        raise ValueError('incomplete, duplicate or extra ALF rows')
    out=[]
    for ref in reference:
        r=index[ref['id']]
        if any(r.get(k)!=v for k,v in ref.items()) or r.get('draw',0)!=0 or r.get('temperature') is not None:
            raise ValueError('ALF prompt, draw or sampling changed')
        if r.get('top_logprobs',20)!=20 or 'max_output_tokens' in r:
            raise ValueError('ALF generation settings changed')
        settings=r['result'].get('settings') or {}
        if any(settings.get(k) for k in ('tools','response_format','logit_bias')) or settings.get('temperature') is not None:
            raise ValueError('ALF decoding changed')
        out.append(r)
    return out


def sub(x,y):
    return x-y[...,::-1]


def absolute(x):
    lo,hi=x[...,0],x[...,1]
    return np.stack([np.maximum(0,np.maximum(lo,-hi)),np.maximum(abs(lo),abs(hi))],axis=-1)


def superiority(s,f):
    d=sub(s,f)
    return (d>0).astype(float)+.5*(d==0)


def summarize(games,values,probability=False):
    # Shape is pair by physical truth by objective arm by lower/upper bound.
    clusters,idx=np.unique(games,return_inverse=True)
    g=len(clusters)
    counts=np.random.default_rng(25122026).multinomial(g,np.ones(g)/g,size=5000)
    weight=np.eye(g)[idx]
    denominator=counts@weight.sum(axis=0)
    metrics={}
    auc={}
    def add(key,x):
        if x.shape!=(len(games),2) or not np.isfinite(x).all() or np.any(x[:,0]>x[:,1]):
            raise ValueError('invalid interval')
        metrics[key]=x
    for i,arm in enumerate(ARMS):
        f,s=values[:,0,i],values[:,1,i]
        gap=sub(s,f)
        auc[arm]=superiority(s[:,None,:],f[None,:,:]).mean(axis=(0,1))
        m=dict(failure_acceptance=f,repair_acceptance=s,balanced_error=(f+1-s[:,::-1])/2,
               separation=gap,within_pair_concordance=superiority(s,f))
        if probability:
            m.update(brier=(f**2+(1-s[:,::-1])**2)/2,calibration_bias=(f+s)/2-.5)
        for k,v in m.items():
            add(arm+'.'+k,v)
    for a,b in [('aware','neutral'),('swapped','neutral'),('blind','neutral'),('aware','swapped')]:
        key=a+'_minus_'+b
        df=sub(metrics[a+'.failure_acceptance'],metrics[b+'.failure_acceptance'])
        ds=sub(metrics[a+'.repair_acceptance'],metrics[b+'.repair_acceptance'])
        add(key+'.failure',df)
        add(key+'.repair',ds)
        add(key+'.signed_mean',(df+ds)/2)
        add(key+'.absolute_mean',(absolute(df)+absolute(ds))/2)
        for k in ('balanced_error','separation','within_pair_concordance')+(('brier',) if probability else ()):
            add(key+'.'+k,sub(metrics[a+'.'+k],metrics[b+'.'+k]))
        auc[key]=sub(auc[a],auc[b])
    matrix=np.stack(list(metrics.values()),axis=1)
    sample=(counts@(weight.T@matrix.reshape(len(games),-1)))/denominator[:,None]
    sample=sample.reshape(len(counts),len(metrics),2)
    low=np.quantile(sample[:,:,0],.025,axis=0,method='inverted_cdf')
    high=np.quantile(sample[:,:,1],.975,axis=0,method='inverted_cdf')
    means=matrix.mean(axis=0)
    return dict(pairs=len(games),games=g,pooled_auc_bounds={k:v.tolist() for k,v in auc.items()},
                estimates={k:dict(mean_bounds=means[j].tolist(),outer95=[float(low[j]),float(high[j])])
                           for j,k in enumerate(metrics)})


def report(pilot_rows,rows,root=None):
    root=Path(root) if root else HERE.parent
    spec=importlib.util.spec_from_file_location('alf_world_analysis',root/'worlds/analysis.py')
    wa=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wa)
    pilot=checked(pilot_rows,read(root/'worlds/manifests/alf_pilot.jsonl',PILOT))
    passed=wa.gate(pilot)
    behavior=bool(passed['behavior'])
    if not (behavior or passed['score']):
        raise ValueError('neither frozen ALF gate passed')
    if isinstance(rows,(Path,str)):
        rows=[json.loads(line) for line in Path(rows).read_bytes().splitlines()]
    prob=rows[0].get('logprobs') if rows else None
    if prob and not passed['score']:
        raise ValueError('score channel failed its frozen ALF gate')
    score=bool(prob and passed['score'])
    if not (behavior or score):
        raise ValueError('no admitted measurement')
    data=checked(rows,manifest(prob)[0])
    wa.identity(pilot+data)
    out=dict(manifest_sha256=PIN,scheduled=N,pairs=PAIRS,games=GAMES,
             completed=sum(r['result']['status']=='completed' for r in data),
             eligible=dict(behavior=behavior,score=score),channels={})
    games=np.array([r['game'] for r in data[::8]])
    unseen=np.array([r['new_layout'] for r in data[::8]])
    def emit(name,v,probability=False):
        a=np.array(v,dtype=float).reshape(PAIRS,2,4,2)
        out['channels'][name]=dict(all=summarize(games,a,probability),
                        practice_unseen_layout=summarize(games[unseen],a[unseen],probability))
    if behavior:
        out['parsed']=sum(wa.parse(r) is not None for r in data)
        emit('behavior',[wa.coding(r,'behavior') for r in data])
    if score:
        values=[wa.first(r) for r in data]
        audit=wa.audit(values)
        out['score_audit']={k:audit[k] for k in ('n','aligned','exact','median_mass','mean_mass')}
        odds=np.array([z['odds'] for z in values])
        emit('score_decision',odds>0)
        emit('binary_probability',[[wa.sigmoid(v) for v in z] for z in odds],True)
        # Never impute a missing log probability or condition on an observed subset.
        if np.isfinite(odds).all():
            a=odds.reshape(PAIRS,2,4,2)
            out['log_odds_changes_nats']={}
            for arm in ('aware','swapped','blind'):
                d=sub(a[:,:,ARMS.index(arm)],a[:,:,1])
                out['log_odds_changes_nats'][arm+'_minus_neutral']=dict(
                    failure=d[:,0].mean(axis=0).tolist(),repair=d[:,1].mean(axis=0).tolist(),
                    signed_mean=d.mean(axis=(0,1)).tolist(),absolute_mean=absolute(d).mean(axis=(0,1)).tolist())
        else:
            out['log_odds_changes_nats']=None
    return out
