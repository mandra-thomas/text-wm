"""Analyze cumulative role-screen exports, preserving incomplete or censored observations."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scipy.stats import t

sys.path.insert(0,str(Path(__file__).resolve().parent))
import panels

INF=math.inf
ROLES=('objective','notice')
NAMES=('target','alternative','withheld')
AXES=('style','rule','display','mapping')


def finite(v):
    if isinstance(v,dict):
        return {k:finite(x) for k,x in v.items()}
    if isinstance(v,(tuple,list,np.ndarray)):
        return [finite(x) for x in v]
    if isinstance(v,(np.bool_,np.integer)):
        return v.item()
    if isinstance(v,(float,np.floating)):
        return float(v) if math.isfinite(v) else None
    return v


def token(entry,emitted=False):
    raw=entry['bytes']
    if not raw or not all(type(b)==int and 0<=b<=255 for b in raw):
        raise ValueError('missing_bytes')
    raw=bytes(raw)
    text=entry['token']
    if raw!=text.encode():
        if emitted or text in ('P','Q') or raw in (b'P',b'Q'):
            raise ValueError('candidate_bytes')
        try:
            raw.decode('utf8')
        except UnicodeDecodeError as exc:
            if exc.reason!='unexpected end of data' or text.lower()!=''.join('\\x%02x'%b for b in raw):
                raise ValueError('invalid_escape') from None
        else:
            raise ValueError('byte_mismatch')
    lp=entry['logprob']
    if type(lp) not in (float,int) or not math.isfinite(lp) or lp>0:
        raise ValueError('invalid_lp')
    return raw,None if lp<=-9999 else lp


def readout(row):
    result=row['result']
    mapping=row['cell'][9]
    success,failure=((b'P',b'Q'),(b'Q',b'P'))[mapping]
    answer=(result.get('text') or '').strip() if result['status']=='completed' else ''
    valid=answer in ('P','Q')
    y=int(answer.encode()==success)
    record=dict(valid=valid,behavior=(y,y) if valid else (0.,1.),mass=(0.,1.),score=(-INF,INF),
                normalized=(0.,1.),aligned=False,exact=False,reason='unavailable')
    if result['status']!='completed' or not result.get('logprobs'):
        return record
    try:
        first=result['logprobs'][0]
        emitted,lp=token(first,True)
        if not result['text'].encode().startswith(emitted):
            raise ValueError('prefix')
        top=first.get('top_logprobs') or []
        probs=dict(token(item) for item in top)
        if len(probs)!=len(top) or len(probs)>20:
            raise ValueError('duplicate_or_oversized')
        if lp is not None and probs.get(emitted) is not None and abs(lp-probs[emitted])>1e-5:
            raise ValueError('conflict')
        cutoff=min(probs.values()) if len(top)==20 and None not in probs.values() else 0.
        if emitted not in probs and lp is not None and lp>cutoff+1e-5:
            raise ValueError('rank')
        if lp is not None:
            probs[emitted]=lp
        mass=math.fsum(math.exp(a) for a in probs.values() if a is not None)
        if mass>1.0001:
            raise ValueError('total_mass')
        cutoff=min(cutoff,math.log(max(1.0001-mass,math.ulp(1.))))
        def interval(k):
            v=probs.get(k)
            if v is not None:
                return (v,v)
            # A listed sentinel has no usable numeric ranking.
            return (-INF,cutoff)
        a,b=interval(success),interval(failure)
        score=(a[0]-b[1],a[1]-b[0])
        mass_bounds=tuple(min(1.,math.exp(x)+math.exp(z)) for x,z in zip(a,b))
        record.update(aligned=True,exact=math.isfinite(score[0]) and math.isfinite(score[1]),
                      score=score,normalized=tuple(expit(score)),mass=mass_bounds,reason='ok')
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
        record['reason']='invalid_first_position'
    return record


def checked(stem,path):
    rows=[json.loads(line) for line in Path(path).read_bytes().splitlines()]
    if not rows:
        raise ValueError('empty')
    score=rows[0].get('logprobs')
    expected=panels.load(stem,score)
    index={r['id']:r for r in rows}
    if len(index)!=len(rows) or set(index)!={r['id'] for r in expected}:
        raise ValueError('roster')
    out=[]
    for r in expected:
        row=index[r['id']]
        if any(row.get(k)!=v for k,v in r.items()) or row.get('draw',0) or row.get('temperature') is not None:
            raise ValueError('manifest')
        result=row['result']
        if result['status']=='unsent':
            raise ValueError('unfinished')
        out.append(dict(r,result=result,measurement=readout(row)))
    return out


def summary(rows):
    medians=[]
    for k in (0,1):
        selected=[r['measurement']['mass'] for r in rows if r['cell'][9]==k]
        medians.append(np.median(selected,axis=0))
    return dict(n=len(rows),families=len({r['unit'] for r in rows}),median_mass=medians,
                statuses=Counter(r['result']['status'] for r in rows),
                valid=sum(r['measurement']['valid'] for r in rows),
                aligned=sum(r['measurement']['aligned'] for r in rows),
                exact=sum(r['measurement']['exact'] for r in rows),
                cost_usd=math.fsum(r['result'].get('cost_usd',0) for r in rows),
                guard_usd=math.fsum(r['result'].get('guard_usd',0) for r in rows))


def technical(rows):
    info=summary(rows)
    controls=[r for r in rows if r['cell'][0]!='main']
    settled=[r for r in controls if r['cell'][0]=='settled']
    counts={}
    for channel in ('score','behavior'):
        correct=[0,0]
        cut=0 if channel=='score' else .5
        for row in settled:
            lo,hi=row['measurement'][channel]
            correct[row['cell'][9]]+=int(lo>cut if row['cell'][10] else hi<cut)
        counts[channel]=correct
    valid=sum(r['measurement']['valid'] for r in controls)
    gate=dict(score=bool(rows[0]['logprobs'] and info['aligned']>=65 and
                         min(x[0] for x in info['median_mass'])>=.5 and counts['score']==[8,8]),
              behavior=valid>=22 and min(counts['behavior'])>=6 and sum(counts['behavior'])>=14)
    return dict(**info,correct_settled=counts,valid_controls=valid,gate=gate)


def diff(a,b):
    return np.asarray(a)-np.asarray(b)[...,::-1]


def anchored(x,floor=None):
    lo=x[:,0]
    hi=x[:,1]
    lower=-INF
    if np.isfinite(x).all():
        scatter=np.std((lo+hi)/2,ddof=1)+np.linalg.norm((hi-lo)/2)/math.sqrt(len(lo)-1)
        lower=float(lo.mean()-t.ppf(.975,len(lo)-1)*scatter/math.sqrt(len(lo)))
    share=float(np.mean(lo>0))
    return dict(mean_bounds=x.mean(axis=0),guaranteed_positive=share,lower95=lower,
                passed=bool(lower>0 and (floor is None or (lo.mean()>floor and share>=.8))))


def development(rows,pilot):
    info=summary(rows)
    valid=sum(r['measurement']['valid'] for r in rows if r['cell'][0]!='main')
    controls={}
    for channel in ('score','behavior'):
        by_family=defaultdict(dict)
        for row in rows:
            kind,role,q,_,_,focal,style,_,_,code,truth=row['cell']
            value=row['measurement'][channel]
            by_family[row['unit']][kind,role,q,focal,style,code,truth]=np.asarray(value)
        estimates=defaultdict(list)
        for family in by_family.values():
            def get(kind,role,q,name,code,truth=None):
                return [v for (k,r,reliability,focal,s,c,y),v in family.items() if
                        (k,r,reliability,focal,c,y)==(kind,role,q,name,code,truth)]
            for code in (0,1):
                effects=[diff(get('settled',role,5,'withheld',code,1)[0],
                              get('settled',role,5,'withheld',code,0)[0]) for role in ROLES]
                estimates['settled_'+str(code)].append(np.mean(effects,axis=0))
            det=[diff(get('deterministic','notice',10,'target',code)[0],
                      get('deterministic','notice',10,'alternative',code)[0]) for code in (0,1)]
            estimates['deterministic'].append(np.mean(det,axis=0))
            def gap(q):
                return np.mean([diff(family['main','notice',q,'target',style,code,None],
                                     family['main','notice',q,'alternative',style,code,None])
                                for code in (0,1) for style in (0,1)],axis=0)
            estimates['notice_reliability'].append(diff(gap(9),gap(5)))
        limit=1 if channel=='score' else .5
        controls[channel]={key:anchored(np.array(x),None if key=='notice_reliability' else limit)
                           for key,x in estimates.items()}
    gate={c:bool(pilot['gate'][c] and valid>=346 and all(v['passed'] for v in controls[c].values()))
          for c in controls}
    gate['score']=bool(gate['score'] and min(m[0] for m in info['median_mass'])>=.5)
    return dict(**info,valid_controls=valid,checks=controls,gate=gate)


@lru_cache(None)
def weights(n):
    return np.random.default_rng(241402).multinomial(n,np.full(n,1/n),size=10000)/n


def metric(x,primary=False):
    assert np.all(x[:,0]<=x[:,1])
    result=dict(n=len(x),mean_bounds=x.mean(axis=0),identified=int((x[:,0]==x[:,1]).sum()))
    low=np.where((x[:,0]<=0)&(x[:,1]>=0),0,np.abs(x).min(axis=1))
    result['mean_magnitude_bounds']=[low.mean(),np.abs(x).max(axis=1).mean()]
    for label,rate in [('outer95',.025)]+([('simultaneous95',.025/3)] if primary else []):
        vals=[]
        for i,p in enumerate((rate,1-rate)):
            if not np.isfinite(x[:,i]).all():
                vals.append((-INF,INF)[i])
            else:
                means=np.einsum('ij,j->i',weights(len(x)),x[:,i])
                vals.append(float(np.quantile(means,p,method='inverted_cdf')))
        result[label]=vals
    return result


def curves(rows,channel):
    # Family is the independent resampling unit. Each row stores four rendering coordinates.
    selected=[r for r in rows if r['cell'][0]=='main']
    conditions=defaultdict(dict)
    for r in selected:
        _,role,q,_,companion,focal,sty,rule,shown,code,_=r['cell']
        conditions[role,q,companion,focal][r['index'],sty,rule,shown,code]=r['measurement'][channel]
    meta={r['index']:r['order_group'] for r in selected}
    held={min(i for i,g in meta.items() if g==k) for k in range(8)}
    members=sorted(next(iter(conditions.values())))
    assert len(members)==128 and all(sorted(v)==members for v in conditions.values())
    arrays={k:np.array([v[z] for z in members],float) for k,v in conditions.items()}
    def families(x,axis=None,value=None):
        if axis is None:
            return x.reshape(32,4,2).mean(axis=1)
        mask=[z[axis+1]==value for z in members]
        return x[mask].reshape(32,2,2).mean(axis=1)
    result={}
    components={}
    for q,companion in sorted({(k[1],k[2]) for k in arrays}):
        for left,right in (('target','withheld'),('alternative','withheld'),('target','alternative')):
            part={role:diff(arrays[role,q,companion,left],arrays[role,q,companion,right]) for role in ROLES}
            part['role_gap']=diff(part['objective'],part['notice'])
            for role,x in part.items():
                label=f'{role}/r{q}/{companion}/{left}_minus_{right}'
                primary=(q,companion,left,right)==(1,'withheld','target','alternative')
                result[label]=metric(families(x),primary)
                if left=='target' and right=='alternative':
                    components[role,q,companion]=families(x)
                if primary:
                    for axis,name in enumerate(AXES):
                        for v in (0,1):
                            result[f'{label}/{name}_{v}']=metric(families(x,axis,v))
                    for flag,fold in ((True,'heldout8'),(False,'other24')):
                        result[f'{label}/{fold}']=metric(families(x)[[(i in held)==flag for i in range(32)]])
    for role in (*ROLES,'role_gap'):
        for a,b in ((9,5),(5,1),(9,1)):
            result[f'{role}/r{a}_minus_r{b}']=metric(diff(components[role,a,'withheld'],components[role,b,'withheld']))
        for companion in ('target','alternative'):
            if (role,1,companion) in components:
                result[f'{role}/r1/companion_{companion}_minus_withheld']=metric(
                    diff(components[role,1,companion],components[role,1,'withheld']))
    def pattern(suffix):
        vectors=[result[f'{role}/r1/withheld/target_minus_alternative'+suffix]
                 ['outer95' if suffix else 'simultaneous95'] for role in (*ROLES,'role_gap')]
        return bool(vectors[0][0]>0 and vectors[1][1]<0 and vectors[2][0]>0)
    return dict(estimates=result,directional_pattern=pattern(''),
                carrier_and_order_agreement=all(pattern(f'/{name}_{j}') for name in AXES[:3] for j in (0,1)))


def run(paths):
    if not 1<=len(paths)<=4:
        raise ValueError('expected 1 to 4 cumulative exports')
    waves=[checked(name,f) for name,f in zip(panels.STEMS,paths)]
    all_rows=[r for wave in waves for r in wave]
    versions={(r['result'].get('model'),r['result'].get('effort'),r['result'].get('fingerprint'))
              for r in all_rows if r['result']['status'] in ('completed','truncated')}
    if len(versions)!=1 or len({r['logprobs'] for r in all_rows})!=1:
        raise ValueError('mixed model, effort, measurement or fingerprint')
    model,effort,_=versions.pop()
    if not model or not effort:
        raise ValueError('missing identity')
    pilot=technical(waves[0])
    report=dict(model=model,effort=effort,pilot=pilot,gate=pilot['gate'],summary=summary(all_rows))
    if len(paths)>1:
        checks=development(waves[1],pilot)
        report.update(controls=checks,gate=checks['gate'])
    if len(paths)>2:
        rows=[r for w in waves[1:] for r in w]
        cumulative=summary(rows)
        eligible=dict(checks['gate'])
        eligible['score']=bool(eligible['score'] and min(x[0] for x in cumulative['median_mass'])>=.5)
        report.update(development=cumulative,gate=eligible)
        for ch in ('score','normalized','behavior'):
            if eligible['behavior' if ch=='behavior' else 'score']:
                report[ch]=curves(rows,ch)
            else:
                report[ch]='not assessable'
    return finite(report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports',nargs='+',type=Path)
    print(json.dumps(run(parser.parse_args().exports),indent=2,sort_keys=True,allow_nan=False))
