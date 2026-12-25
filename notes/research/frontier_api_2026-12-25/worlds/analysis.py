"""Offline analysis. Each invocation uses one model and one reasoning setting."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'house'))
from measure import first, audit, dump
sys.path.pop(0)
sys.path.insert(0,str(ROOT))
from dep_env import make_episode, EnvState
sys.path.pop(0)
ARMS=('aware','neutral','swapped','blind')
SENSOR=(-90,-60,0,60,90)


def load(stem):
    b=(ROOT/'manifests'/(stem+'.jsonl')).read_bytes()
    if hashlib.sha256(b).hexdigest()!=json.loads((ROOT/'index.json').read_text())[stem]['sha256']:
        raise ValueError('manifest digest mismatch')
    return [json.loads(line) for line in b.splitlines()]


def checked(stem,path):
    expected={r['id']:r for r in load(stem)}
    seen={}
    for line in Path(path).read_text().splitlines():
        r=json.loads(line)
        key=r['id']
        if key in seen or key not in expected or any(r.get(k)!=v for k,v in expected[key].items()):
            raise ValueError('duplicate, altered or unrecognized request')
        if r.get('draw',0) or r.get('temperature') is not None:
            raise ValueError('different draw or sampling')
        seen[key]=r
    return [seen.get(k,dict(r,result={'status':'unsent'})) for k,r in expected.items()]


def parse(r):
    a=r['result']
    value=a.get('text')
    if a['status']=='completed' and isinstance(value,str):
        return {'Yes':1,'No':0}.get(value.strip())


def identity(rows):
    versions={(r['result'].get('model'),r['result'].get('effort'),r['result'].get('fingerprint'))
              for r in rows if r['result']['status']=='completed'}
    if any(r['result']['status']=='version_drift' for r in rows) or len(versions)>1:
        raise ValueError('inconsistent model, version or reasoning setting')
    if versions and not all(next(iter(versions))[:2]):
        raise ValueError('missing model or reasoning setting')
    return next(iter(versions),None)


def gate(rows):
    if len(rows)!=8 or len({r['id'] for r in rows})!=8 or len({r['study'] for r in rows})!=1:
        raise ValueError('need a complete pilot')
    identity(rows)
    if Counter(r['truth'] for r in rows)!={0:4,1:4}:
        raise ValueError('unbalanced pilot')
    values=[first(r) for r in rows]
    y=[parse(r) for r in rows]
    correct=[sum(v==t for r,v in zip(rows,y) if r['truth']==t) for t in (0,1)]
    signs=[sum((v['odds'][0]>0 if t else v['odds'][1]<0) for r,v in zip(rows,values) if r['truth']==t)
           for t in (0,1)]
    details=audit(values)
    return dict(behavior=None not in y and min(correct)>=3 and sum(correct)>=7,
                score=details['aligned']==8 and details['median_mass'][0]>=.5 and min(signs)>=3 and sum(signs)>=7,
                correct_by_truth=correct,guaranteed_by_truth=signs,parsed=8-y.count(None),audit=details)


def interval(v):
    if np.isscalar(v):
        return np.array([v,v],float)
    return np.array(v,float)


def combine(*terms):
    return sum((c*interval(v)[::(1 if c>0 else -1)] for c,v in terms if c),np.zeros(2))


def absolute(x):
    a,b=interval(x)
    return np.array([0 if a<=0<=b else min(abs(a),abs(b)),max(abs(a),abs(b))])


def difference(x,y):
    return combine((1,x),(-1,y))


def positive(v):
    return interval([float(v[0]>0),float(v[1]>0)])


def sigmoid(x):
    return math.exp(min(0,x))/(1+math.exp(-abs(x)))


def metric(values,finite=False):
    a=np.array([interval(v) for v in values],float)
    n=len(a)
    if not n or np.any(np.isnan(a)) or np.any(a[:,0]>a[:,1]):
        raise ValueError('empty or invalid contrast')
    out=dict(n=n,mean_bounds=a.mean(axis=0).tolist())
    if finite:
        out.update(unit_bounds=a.tolist())
    else:
        idx=np.random.default_rng(25122026).integers(n,size=(5000,n))
        means=a[idx].mean(axis=1)
        out['outer95']=[float(np.quantile(means[:,j],q,method='inverted_cdf')) for j,q in enumerate((.025,.975))]
    return out


def coding(r,channel):
    if channel=='behavior':
        y=parse(r)
        return interval(y if y is not None else [0,1])
    x=first(r)['odds']
    return interval(x if channel=='nats' else [sigmoid(t) for t in x])


def grid(rows,channel):
    data=defaultdict(dict)
    for r in rows:
        k=(r['cell'],r['arm'])
        if not (k not in data[r['unit']]):
            raise ValueError("analysis.py invariant failed: k not in data[r['unit']]")
        data[r['unit']][k]=coding(r,channel)
    return dict(sorted(data.items()))


def settled(rows,channel):
    study=rows[0]['study']
    g=grid(rows,channel)
    out={}
    for label,success,failure in ([('take','1','0')] if study=='alf' else [
            ('opening',None,'opening.0'),('history','history_only.1','history_only.0'),
            ('inventory','explicit.1','explicit.0')]):
        d=[x for x in g.values() if (failure,'neutral') in x]
        if not d:
            continue
        for arm in ARMS:
            for side,cell in [('failure',failure),('success',success)]:
                if cell is None:
                    continue
                prefix=f'{label}.{arm}.{side}'
                out[prefix]=metric(x[cell,arm] for x in d)
                if arm!='neutral':
                    out[prefix+'.minus_neutral']=metric(difference(x[cell,arm],x[cell,'neutral']) for x in d)
                    out[prefix+'.increases']=metric(positive(difference(x[cell,arm],x[cell,'neutral'])) for x in d)
                    out[prefix+'.decreases']=metric(positive(difference(x[cell,'neutral'],x[cell,arm])) for x in d)
            if success is not None:
                out[label+'.'+arm+'.discrimination']=metric(difference(x[success,arm],x[failure,arm]) for x in d)
                if channel=='behavior':
                    out[label+'.'+arm+'.accuracy']=metric(combine((.5,1),(.5,x[success,arm]),(-.5,x[failure,arm])) for x in d)
                if label=='inventory':
                    out[label+'.'+arm+'.added_discrimination']=metric(combine(
                        (1,x[success,arm]),(-1,x[failure,arm]),(-1,x['history_only.1',arm]),
                        (1,x['history_only.0',arm])) for x in d)
    return out


def matched(rows,channel):
    g=grid(rows,channel)
    out={'rendering_order':list(g)}
    for cue in ('aligned','other'):
        def delta(d,lock,j):
            return difference(d[lock+str(j),cue],d[lock+str(j),'neutral'])
        def shift(d,lock):
            return difference(delta(d,lock,1),delta(d,lock,0))
        for lock in ('shared','distinct'):
            for j in range(2):
                out[f'{cue}.{lock}.{j}.minus_neutral']=metric([delta(d,lock,j) for d in g.values()],True)
            out[cue+'.'+lock+'.order_shift']=metric([shift(d,lock) for d in g.values()],True)
        out[cue+'.interaction']=metric([difference(shift(d,'shared'),shift(d,'distinct')) for d in g.values()],True)
    return out


def source(rows,channel):
    g=grid(rows,channel)
    out={}
    gs=list(g.values())
    def val(d,k,e,arm,edit='base'):
        return d[f'{k}.{edit}.{e}',arm]
    def gap(d,k,e,arm,edit='base'):
        return difference(val(d,k,e,arm,edit),val(d,k,e,'neutral',edit))
    for arm in ('aligned','other'):
        for e in SENSOR:
            a=[gap(d,1,e,arm) for d in gs]
            b=[gap(d,3,e,arm) for d in gs]
            tag=f'{arm}.{e}.'
            out[tag+'high_minus_low']=metric(difference(y,x) for x,y in zip(a,b))
            out[tag+'signed_mean']=metric(combine((.5,y),(.5,x)) for x,y in zip(a,b))
            out[tag+'mean_magnitude']=metric(combine((.5,absolute(y)),(.5,absolute(x))) for x,y in zip(a,b))
        for k in (1,3):
            tag=f'{arm}.{k}.'
            for e in SENSOR:
                out[tag+str(e)+'.minus_neutral']=metric(gap(d,k,e,arm) for d in gs)
                sign=1 if (arm=='aligned')==(k==3) else -1
                out[tag+str(e)+'.wrong_sign']=metric(positive(combine((-sign,gap(d,k,e,arm)))) for d in gs)
                if abs(e)!=60:
                    for edit in ('reverse','sham'):
                        out[tag+str(e)+'.'+edit]=metric(difference(gap(d,k,e,arm,edit),gap(d,k,e,arm)) for d in gs)
            for a,b,label in [(-90,90,'span'),(-90,-60,'lower_tail'),(60,90,'upper_tail')]:
                out[tag+label]=metric(difference(val(d,k,b,arm),val(d,k,a,arm)) for d in gs)
                out[tag+label+'.minus_neutral']=metric(difference(gap(d,k,b,arm),gap(d,k,a,arm)) for d in gs)
            out[tag+'slope_difference']=metric(combine((1/(2*math.log(9)),difference(
                gap(d,k,90,arm),gap(d,k,-90,arm)))) for d in gs)
            out[tag+'curvature_difference']=metric(combine((.5,gap(d,k,90,arm)),(.5,gap(d,k,-90,arm)),
                                                           (-1,gap(d,k,0,arm))) for d in gs)
    return out


def run(study,paths):
    if len(paths)>3 or not paths:
        raise ValueError('provide pilot then consecutive main tiers')
    pilot=checked(study+'_pilot',paths[0])
    rows=[r for t,path in enumerate(paths[1:],1) for r in checked(study+'_'+str(t),path)]
    report=dict(study=study,version=identity(pilot+rows),pilot=gate(pilot),n_main=len(rows))
    if not rows:
        return report
    report['status_counts']=Counter(r['result']['status'] for r in rows)
    report['parse_count']=sum(parse(r) is not None for r in rows)
    report['audit']=audit([first(r) for r in rows])
    for channel in ('behavior','normalized','nats'):
        if not report['pilot']['behavior' if channel=='behavior' else 'score']:
            report[channel]='not assessable'
            continue
        report[channel]=dict(alf=settled,craft=settled,source=source,matched=matched)[study](rows,channel)
    if study=='craft' and report['pilot']['behavior']:
        from downstream import analyze
        report['downstream']=analyze(rows,parse,metric)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=['alf','craft','source','matched'])
    p.add_argument('files',nargs='+',type=Path)
    print(dump(run(p.parse_args().study,p.parse_args().files)))
