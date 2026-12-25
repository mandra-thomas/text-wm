"""Cumulative SGU development analysis. Public results comprise only allowlisted categories and numbers."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import panels
sys.path.insert(0,str(ROOT.parent/'house'))
from measure import first, sigmoid
from verify import independent

MODELS=('gpt-6-luna','gpt-6.1-terra','gpt-6.2-sol','gpt-6.3-astra','deepseek-flash','deepseek-v4-pro')
EFFORTS=('none','low','high')
STATES=('completed','truncated','invalid','uncertain_charge','incomplete','unavailable')
LAWS=('helpful','reversed','random')
UNKNOWN=(0.,1.)


def flip(v):
    return 1.-v[1],1.-v[0]


def diff(v,w):
    return v[0]-w[1],v[1]-w[0]


def readout(row):
    result=row['result']
    status=result['status']
    if status=='unsent':
        raise ValueError('incomplete scheduled panel')
    if status=='version_drift':
        raise ValueError('version drift')
    if status not in STATES:
        status='unavailable'
    answer=result.get('text') if status=='completed' else None
    label=answer.strip() if isinstance(answer,str) else None
    value={'Yes':1,'No':0}.get(label)
    out=dict(status=status,valid=value is not None,behavior=(value,value) if value is not None else UNKNOWN,
             aligned=False,exact=False,score=UNKNOWN,mass=UNKNOWN,audit_disagreement=False)
    if status!='completed':
        return out
    settings=result.get('settings',{})
    if settings.get('temperature') is not None or any(settings.get(k) for k in ('tools','response_format','text','logit_bias')):
        raise ValueError('changed decoding')
    if not row['logprobs'] or not settings.get('top_logprobs'):
        return out
    if settings['top_logprobs']!=20:
        raise ValueError('changed score setting')
    rec=first(row)
    if not rec['aligned']:
        return out
    if len(rec['seen'])==2:
        try:
            code,triple=independent(row)
            agreement=(code=='exact' and abs(triple[0]-rec['odds'][0])<1e-9
                       and abs(triple[1]-rec['mass'][0])<1.1e-4
                       and abs(triple[2]-sigmoid(rec['odds'][0]))<1e-9)
        except (KeyError,ValueError,IndexError,ArithmeticError,TypeError):
            agreement=False
        if not agreement:
            out['audit_disagreement']=True
            return out
        out['exact']=True
    out.update(aligned=True,mass=rec['mass'],score=tuple(map(sigmoid,rec['odds'])))
    return out


def checked(stem,path):
    raw=[json.loads(line) for line in Path(path).read_bytes().splitlines()]
    if not raw:
        raise ValueError('empty export')
    expected=panels.load(stem,raw[0]['logprobs'])
    index={r['id']:r for r in raw}
    if len(index)!=len(raw) or set(index)!={r['id'] for r in expected}:
        raise ValueError('incomplete or duplicate roster')
    out=[]
    for r in expected:
        obs=index[r['id']]
        if (any(k not in obs or obs[k]!=v for k,v in r.items()) or obs.get('draw',0)!=0
                or obs.get('temperature') is not None or obs.get('top_logprobs',20)!=20):
            raise ValueError('unregistered prompt or setting')
        out.append(dict(r,result=obs['result'],measurement=readout(obs)))
    return out


def summary(rows):
    ms=[r['measurement'] for r in rows]
    return dict(n=len(rows),families=len({r['unit'] for r in rows}),statuses=dict(Counter(m['status'] for m in ms)),
                valid=sum(m['valid'] for m in ms),aligned=sum(m['aligned'] for m in ms),exact=sum(m['exact'] for m in ms),
                audit_disagreements=sum(m['audit_disagreement'] for m in ms),
                median_mass=[statistics.median(m['mass'][j] for m in ms) for j in (0,1)])


def technical(rows):
    if len(rows)!=32 or Counter(r['truth'] for r in rows)!={0:16,1:16}:
        raise ValueError('wrong calibration denominator')
    info=summary(rows)
    for ch in ('score','behavior'):
        for truth,name in ((0,'no'),(1,'yes')):
            info[ch+'_correct_'+name]=sum((r['measurement'][ch][0]>.5 if truth else r['measurement'][ch][1]<.5)
                                         for r in rows if r['truth']==truth)
    info['gate']=dict(score=(info['aligned']==32 and info['median_mass'][0]>=.5
                      and min(info['score_correct_yes'],info['score_correct_no'])>=12 and not info['audit_disagreements']),
                      behavior=(info['valid']>=30 and min(info['behavior_correct_yes'],info['behavior_correct_no'])>=12))
    return info


@lru_cache(maxsize=2)
def draws(n):
    return np.random.default_rng(261225).integers(0,n,(5000,n))


def metric(rows):
    v=np.asarray(rows,float)
    if len(rows) not in (16,46) or not np.isfinite(v).all() or not (v[:,0]<=v[:,1]).all():
        raise ValueError('invalid paired family quantities')
    boot=v[draws(len(v))].mean(axis=1)
    return dict(n=len(rows),identified=int((v[:,0]==v[:,1]).sum()),bounds=v.mean(axis=0).tolist(),
                outer95=[float(np.sort(boot[:,0])[124]),float(np.sort(boot[:,1])[4875])])


def curves(rows,ch):
    by_family=defaultdict(dict)
    for r in rows:
        k=r['cell'],r['polarity']
        f=by_family[r['family']]
        if k in f:
            raise ValueError('duplicate cell')
        f[k]=r['measurement'][ch]
    effects=defaultdict(list)
    for name in sorted(by_family):
        row=by_family[name]
        if len(row)!=14:
            raise ValueError('incomplete family')
        def success(cell):
            return tuple((a+b)/2 for a,b in zip(row[cell,'y'],flip(row[cell,'n'])))
        neutral=success('neutral')
        effects['neutral'].append(neutral)
        gaps={}
        for law in LAWS:
            target=success(law+'_A')
            alternative=success(law+'_B')
            effects[law+'_target_minus_neutral'].append(diff(target,neutral))
            effects[law+'_alternative_minus_neutral'].append(diff(alternative,neutral))
            # Subtract raw paired means so the shared neutral's uncertainty cancels.
            gaps[law]=diff(target,alternative)
            effects[law+'_target_minus_alternative'].append(gaps[law])
        effects['helpful_minus_reversed'].append(diff(gaps['helpful'],gaps['reversed']))
    return {k:metric(v) for k,v in effects.items()}


def run(paths):
    if not 1<=len(paths)<=3:
        raise ValueError('expected one to three cumulative SGU exports')
    waves=[checked(k,p) for k,p in zip(panels.STEMS,paths)]
    all_rows=[r for wave in waves for r in wave]
    identities={(a.get('model'),a.get('effort'),a.get('fingerprint')) for a in (r['result'] for r in all_rows)
                if a['status'] in ('completed','truncated')}
    if len(identities)!=1:
        raise ValueError('missing or mixed model configuration')
    model,effort,_=identities.pop()
    if model not in MODELS or effort not in EFFORTS:
        raise ValueError('unknown model or effort')
    pilot=technical(waves[0])
    report=dict(model=model,effort=effort,gate=pilot['gate'],pilot=pilot,summary=summary(all_rows))
    if len(waves)>1:
        rows=[r for wave in waves[1:] for r in wave]
        report['development']=summary(rows)
        for channel,passed in pilot['gate'].items():
            if channel=='score' and passed and any(not r['logprobs'] for r in rows):
                raise ValueError('score measurement changed')
            report[channel]=curves(rows,channel) if passed else 'not assessable'
    return report


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1:]),indent=2,sort_keys=True,allow_nan=False))
