"""Offline, exploratory partial identification for two fixed technical screens."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

getcontext().prec=55
HERE=Path(__file__).resolve().parent
MODELS=('gpt-6-luna','gpt-6.1-terra')
EPS=('0','0.0000005','0.000001','0.0001','0.001','0.01')
ONE=D(1)
ZERO=D(0)
HALF=D('.5')


def project(base,house):
    """Recheck private inputs, emitting only prespecified numeric evidence."""
    sys.path.insert(0,str(house))
    import measure
    meta=dict(smoke_manifest_sha256=hashlib.sha256((house/'manifests'/'smoke_score.jsonl').read_bytes()).hexdigest(),
              models={})
    for model in MODELS:
        rows=measure.checked([('smoke_score',base/model/'none'/'smoke_score.jsonl')])
        assert len(rows)==12
        outcome=measure.scoregate(rows,'smoke_score')
        sequence=[]
        max_error=0.
        for row in rows:
            a=row['result']
            assert a['model']==model and a['effort']=='none' and a['settings']['top_logprobs']==20
            frozen=measure.first(row)
            if a['status']!='completed':
                assert a['status']=='truncated' and not frozen['aligned']
                sequence.append([0,None,None])
                continue
            first=a['logprobs'][0]
            # Independent byte lookup. No ranking or top-list completeness assumption.
            assert bytes(first['bytes'])==first['token'].encode('utf8')
            assert a['text'].encode('utf8').startswith(bytes(first['bytes']))
            observed={}
            for t in first['top_logprobs']:
                b=bytes(t['bytes'])
                assert b in (b'Yes',b'No') and b==t['token'].encode('utf8') and b not in observed
                lp=t['logprob']
                assert type(lp) in (int,float) and math.isfinite(lp) and -9999<lp<=0
                observed[b]=lp
            assert len(observed) in (1,2)
            assert observed[bytes(first['bytes'])]==first['logprob']
            assert frozen['aligned'] and {k.decode():v for k,v in observed.items()}==frozen['seen']
            y,n=observed.get(b'Yes'),observed.get(b'No')
            sequence.append([1,y,n])
            if len(observed)==2:
                odds=frozen['odds']
                q=measure.sigmoid(odds[0])
                assert odds[0]==odds[1]
                py,pn=(D(str(v)).exp() for v in (y,n))
                # Reconstruct unconditional probabilities from the frozen odds and answer mass.
                max_error=max(max_error,abs(float(py)-q*frozen['mass'][0]),
                              abs(float(pn)-(1-q)*frozen['mass'][0]),
                              abs(float(py/(py+pn))-q),abs(float(py+pn)-frozen['mass'][0]))
        assert max_error<1e-14
        strict=sum(f['odds'][0]>0 or f['odds'][1]<0 for f in map(measure.first,rows))
        meta['models'][model]=dict(rows=sequence,frozen_pass=bool(outcome['pass']),
            frozen_signs=strict,frozen_mean_mass=outcome['mean_mass'],
            frozen_mean_binary_yes=outcome['mean_binary_yes'],exact_max_absolute_error=max_error)
    return meta


def identify(record,eps,conserve=True):
    completed,yes,no=record
    def limits(lp):
        if lp is None:
            return ZERO,ONE
        lp=D(str(lp))
        return (lp-eps).exp(),min(ONE,(lp+eps).exp())
    if not completed:
        assert yes is None and no is None
    yl,yu=limits(yes)
    nl,nu=limits(no)
    if yl+nl>ONE:
        raise ValueError('infeasible probability bounds')
    if conserve:
        yu=min(yu,ONE-nl)
        nu=min(nu,ONE-yl)
    lo=yl/(yl+nu) if yl+nu else ZERO
    hi=yu/(yu+nl) if yu+nl else ONE
    # No ranking assumption. The two extrema attain the rectangle clipped to the simplex.
    assert ZERO<=lo<=hi<=ONE
    return dict(binary_yes=[lo,hi],mass=[yl+nl,min(ONE,yu+nu)],yes=[yl,yu],no=[nl,nu])


def as_numbers(value):
    if isinstance(value,D):
        return float(value)
    if isinstance(value,list):
        return [as_numbers(v) for v in value]
    if isinstance(value,dict):
        return {k:as_numbers(v) for k,v in value.items()}
    return value


def summarize(rows,eps,conserve):
    bounds=[identify(r,eps,conserve) for r in rows]
    def mean(key):
        return [sum(v[key][i] for v in bounds)/len(rows) for i in (0,1)]
    def width(row):
        return row['binary_yes'][1]-row['binary_yes'][0]
    observed=[v for r,v in zip(rows,bounds) if r[0]]
    single=[v for r,v in zip(rows,bounds) if r[0] and None in r[1:]]
    low_yes=sum(v['binary_yes'][0]>HALF for v in bounds)
    low_no=sum(v['binary_yes'][1]<HALF for v in bounds)
    out=dict(guaranteed_yes=low_yes,guaranteed_no=low_no,strict_signs=low_yes+low_no,
             mean_binary_yes=mean('binary_yes'),mean_mass=mean('mass'),mean_unconditional_yes=mean('yes'),
             mean_unconditional_no=mean('no'),widest_completed_binary_yes=max(map(width,observed)),
             mean_width_all=sum(map(width,bounds))/len(rows),
             min_completed_answer_mass=min(x['mass'][0] for x in observed),
             largest_singleton_alternative_upper=max(max(v['no'][1] if r[2] is None else ZERO,
                 v['yes'][1] if r[1] is None else ZERO) for r,v in zip(rows,bounds) if r[0]),
             mean_singleton_width=sum(map(width,single))/len(single))
    return as_numbers(out)


def analyze(projection):
    result={}
    for model in MODELS:
        item=projection['models'][model]
        records=item['rows']
        assert len(records)==12
        exact=sum(1 for done,y,n in records if done and None not in (y,n))
        censored=sum(1 for done,y,n in records if done and None in (y,n))
        frozen=summarize(records,ZERO,False)
        assert item['frozen_signs']==frozen['strict_signs']
        for key in ('mean_binary_yes','mean_mass'):
            assert all(abs(a-b)<1e-14 for a,b in zip(frozen[key],item['frozen_'+key]))
        sensitivity={e:summarize(records,D(e),True) for e in EPS}
        result[model]=dict(scheduled=len(records),both_reported=exact,one_reported=censored,
            unresolved=len(records)-exact-censored,frozen_smoke_pass=item['frozen_pass'],
            frozen=frozen,residual_sensitivity=sensitivity,
            exact_reconstruction_max_error=item['exact_max_absolute_error'])
    return result


def self_test():
    assert identify([0,None,None],ZERO)['binary_yes']==[ZERO,ONE]
    x=identify([1,0,None],D('0.0000005'))
    assert 0<x['no'][1]<D('0.0000005')
    assert identify([1,0,None],ZERO)['no']==[0,0]
    for y in (D('.1'),D('.6'),D('.99')):
        d=identify([1,y.ln(),None],ZERO)
        assert abs(d['binary_yes'][0]-y)<D('1e-45')
        assert abs(d['no'][1]-(1-y))<D('1e-45')
        both=identify([1,y.ln(),((1-y)/2).ln()],ZERO)
        assert abs(both['binary_yes'][0]-2*y/(1+y))<D('1e-45')
    # Small numerical brute-force grid verifies containment under perturbations.
    eps=D('.01')
    bounds=identify([1,D('.4').ln(),D('.599').ln()],eps)
    for i in range(-10,11):
        for j in range(-10,11):
            a,b=D('.4')*(eps*i/10).exp(),D('.599')*(eps*j/10).exp()
            if a+b<=1:
                q=a/(a+b)
                assert bounds['binary_yes'][0]-D('1e-45')<=q<=bounds['binary_yes'][1]+D('1e-45')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipts',type=Path,help='Optional local verification against the fixed receipt directories')
    p.add_argument('--house',type=Path,default=HERE.parent/'house')
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    self_test()
    def save(name,data):
        (args.out/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    if args.receipts:
        coded=project(args.receipts,args.house)
        save('evidence.json',coded)
    else:
        coded=json.loads((HERE/'evidence.json').read_text())
    values=analyze(coded)
    save('metrics.json',values)
    for m,v in values.items():
        print(m,{k:v[k] for k in ('scheduled','both_reported','one_reported','unresolved','frozen_smoke_pass',
                                  'exact_reconstruction_max_error')})
        for label,row in [('frozen',v['frozen']),*v['residual_sensitivity'].items()]:
            print(label,row['strict_signs'],row['guaranteed_yes'],row['guaranteed_no'],
                  [round(x,9) for x in row['mean_binary_yes']],[round(x,9) for x in row['mean_mass']],
                  round(row['mean_width_all'],9),round(row['largest_singleton_alternative_upper'],9))
