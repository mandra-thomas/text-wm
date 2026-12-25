"""Supplementary finite-menu bounds. This module cannot change an admission or drive a policy."""
from collections import defaultdict,Counter
from itertools import product
import json,math
from pathlib import Path
import sys
import numpy as np
from functools import lru_cache
import analysis as original
import downstream as frozen
from panels import ARMS,state
from proposer import topdown_chain_candidates

POLICIES=('original','last_fallback','prerequisite_first')
KEYS=('all_rejected','wrong_accept','harmful_fallback','executed_failure','regret','cost_reduction')
METHODS=('independent','rejection_adjusted','joint')
MAX_STATES=16384


def parse(r,period=False):
    strict=original.parse(r)
    if strict is not None or not period:
        return strict
    a=r['result']
    if a['status']=='completed' and type(a.get('text'))==str:
        return {'Yes.':1,'No.':0}.get(a['text'].strip())


def classify(result):
    status=result['status']
    if status!='completed':
        return status if status in ('truncated','incomplete','invalid','unsent','uncertain_charge') else 'other_status'
    text=result.get('text')
    if type(text)!=str or not text.strip():
        return 'empty'
    t=text.strip()
    if t in ('Yes','No'):
        return 'whitespace' if text!=t else 'plain'
    if t in ('Yes.','No.'):
        return 'period'
    if t.lower() in ('yes','no'):
        return 'case'
    if t.rstrip('.!?,:;') in ('Yes','No'):
        return 'other_punctuation'
    return 'other_text'


def completions(bits):
    if len(bits)>8 or any(b is not None and (type(b)!=int or b not in (0,1)) for b in bits):
        raise ValueError('invalid acceptance vector')
    return product(*[((0,1) if v is None else (v,)) for v in bits])


def decision(bits,truth,rule):
    order=list(range(len(bits)))
    if rule=='prerequisite_first':
        order.reverse()
    hit=next((j for j in order if bits[j]),None)
    fallback=hit is None
    j=(order[-1] if rule=='last_fallback' else order[0]) if fallback else hit
    fail=1-truth[j]
    # Every successful proposal reduces shortest-path cost by exactly one.
    return (int(fallback),int(not fallback and fail),int(fallback and fail),fail,fail,1-fail)


def span(values):
    x=list(values)
    return (min(x),max(x))


def menu(bits,truth):
    if not bits or len(bits)!=len(truth) or tuple(sorted(truth))!=tuple(truth) or min(truth)!=0 or max(truth)!=1:
        raise ValueError('invalid menu')
    choices=[]
    for b in completions(bits):
        vals={p:decision(b,truth,p) for p in POLICIES}
        flat={p+'/'+k:v for p in POLICIES for k,v in zip(KEYS,vals[p])}
        flat['candidate_accuracy']=sum(v==y for v,y in zip(b,truth))/len(b)
        for p,q in (('last_fallback','original'),('prerequisite_first','original'),('prerequisite_first','last_fallback')):
            for k,left,right in zip(KEYS,vals[p],vals[q]):
                flat[p+'_minus_'+q+'/'+k]=left-right
        choices.append(flat)
    return {k:span(v[k] for v in choices) for k in choices[0]}


def predict_point(p,rejected,joint,n_bad):
    no_bad=math.prod(1-x for x in p[:n_bad])
    no_good=math.prod(1-x for x in p[n_bad:])
    wrong=1-no_bad
    no_hit=no_bad*no_good
    adjusted=rejected+(1-rejected)*wrong/(1-no_hit) if no_hit<1 else 1.
    return (wrong+no_hit,adjusted,joint)


def fits(train,truth,max_states=MAX_STATES):
    """Reachable sufficient statistics for a shared fit with every unresolved training bit retained."""
    n=len(train)
    width=len(truth)
    n_bad=truth.index(1)
    if not n or sorted(truth)!=list(truth) or n_bad==0:
        raise ValueError('no training cell or wrong feasibility pattern')
    states={(0,)*(width+2)}
    for bits in train:
        options=[(*b,int(not any(b)),decision(b,truth,'original')[3]) for b in completions(bits)]
        if len(states)*len(options)>max_states:
            # Enlarge to marginal boxes. These bounds are valid, potentially conservative.
            low=[sum(t[j]==1 for t in train)/n for j in range(width)]
            high=[sum(t[j]!=0 for t in train)/n for j in range(width)]
            intervals=[menu(t,truth) for t in train]
            rej,joint=([sum(x['original/'+key][a] for x in intervals)/n for a in (0,1)]
                       for key in ('all_rejected','executed_failure'))
            lf=low[:n_bad]+high[n_bad:]
            hf=high[:n_bad]+low[n_bad:]
            lower=list(predict_point(lf,rej[0],joint[0],n_bad))
            upper=list(predict_point(hf,rej[1],joint[1],n_bad))
            if not any(lf):
                lower[1]=rej[0]
            if not any(hf):
                upper[1]=1.
            return None,tuple(zip(lower,upper))
        states={tuple(a+b for a,b in zip(state,option)) for state in states for option in options}
    pts=sorted({predict_point([x/n for x in s[:width]],s[-2]/n,s[-1]/n,n_bad) for s in states})
    return pts,tuple(span(p[j] for p in pts) for j in range(3))


def risk(p,q):
    return (1-q)*p*p+q*(1-p)**2


def bounds(train,test,truth,max_states=MAX_STATES):
    """Use one fit for all test games in the cell and one test completion for every method."""
    pts,box=fits(train,truth,max_states)
    intervals=[menu(t,truth)['original/executed_failure'] for t in test]
    q=[sum(x[i] for x in intervals)/len(test) for i in (0,1)]
    metrics=defaultdict(list)
    for rate in q:
        if pts is not None:
            for v in pts:
                values=[risk(p,rate) for p in v]
                for j,m in enumerate(METHODS):
                    metrics[m+'_loss'].append(values[j])
                    if j!=2:
                        metrics[m+'_minus_joint_loss'].append(values[j]-values[2])
        else:
            ranges=[span(risk(p,rate) for p in (lo,hi,max(lo,min(rate,hi)))) for lo,hi in box]
            for j,m in enumerate(METHODS):
                metrics[m+'_loss'].extend(ranges[j])
                if j!=2:
                    metrics[m+'_minus_joint_loss'].extend([ranges[j][0]-ranges[2][1],ranges[j][1]-ranges[2][0]])
    return dict(n_train=len(train),n_test=len(test),training_unknown=sum(t.count(None) for t in train),
                test_unknown=sum(t.count(None) for t in test),exact_enumeration=pts is not None,
                feasible_forecasts=len(pts) if pts is not None else None,
                forecasts=dict(zip(METHODS,box)),risk={k:span(v) for k,v in metrics.items()})


def forecast(games):
    cells=defaultdict(lambda:[[],[]])
    for unit,(depth,truth,bits) in games.items():
        cells[depth,truth][int(unit>=36)].append(bits)
    if sum(len(a) for a,b in cells.values())!=32 or sum(len(b) for a,b in cells.values())!=32:
        raise ValueError('forecast sample split')
    fitted={}
    for (depth,truth),(train,test) in sorted(cells.items()):
        if not train or not test:
            raise ValueError('empty forecast stratum')
        fitted[str(depth)+'_'+''.join(map(str,truth))]=bounds(train,test,truth)
    agg={k:[sum(d['n_test']*d['risk'][k][i] for d in fitted.values())/32 for i in (0,1)]
         for k in next(iter(fitted.values()))['risk']}
    return dict(cells=fitted,loss_bounds=agg)


@lru_cache(maxsize=256)
def _summary(v):
    return dict(original.metric(v),identified=sum(x[0]==x[1] for x in v))


def summarize(values):
    return _summary(tuple(values))


def analyze(rows,period=False,individual=False):
    grouped=defaultdict(list)
    counts=Counter()
    for r in rows:
        if r['stage']=='opening':
            grouped[r['unit'],r['arm']].append(r)
            counts[classify(r['result'])]+=1
    units=sorted({u for u,_ in grouped})
    if units not in (list(range(4,20)),list(range(4,68))) or len(grouped)!=len(units)*len(ARMS):
        raise ValueError('not a complete approved tier')
    values={}
    report=dict(categories=dict(counts),scheduled=sum(counts.values()),menus=len(grouped),
                unresolved=0,incomplete_menus=0,arms={},effects={})
    for arm in ARMS:
        games={}
        for u in units:
            g=sorted(grouped[u,arm],key=lambda r:r['rank'])
            st=state(u)
            acts=topdown_chain_candidates(st.spec,[])
            if [r['action'] for r in g]!=acts or [r['rank'] for r in g]!=list(range(len(g))):
                raise ValueError('wrong candidate list')
            truth=tuple(int(r['truth']) for r in g)
            for a,y in zip(acts,truth,strict=True):
                clone=st.copy()
                ok,_=clone.step(a)
                if int(ok)!=y or st.cost_to_go()-clone.cost_to_go()!=y:
                    raise ValueError('incorrect outcome or regret')
            bits=tuple(parse(r,period) for r in g)
            report['unresolved']+=bits.count(None)
            report['incomplete_menus']+=int(None in bits)
            games[u]=(st.spec.depth,truth,bits)
            values[u,arm]=menu(bits,truth)
        summary={k:summarize(values[u,arm][k] for u in units) for k in values[units[0],arm]}
        if len(units)==64:
            summary['forecast']=forecast(games)
        if individual:
            summary['by_game']={str(u):values[u,arm] for u in units}
        report['arms'][arm]=summary
    for arm,ref in [('aware','neutral'),('swapped','neutral'),('blind','neutral'),('blind','aware')]:
        report['effects'][arm+'_minus_'+ref]={key:summarize(
            [(values[u,arm][key][0]-values[u,ref][key][1],values[u,arm][key][1]-values[u,ref][key][0]) for u in units])
            for key in values[units[0],arm]}
    return report


def run(paths,individual=False):
    if len(paths) not in (2,3):
        raise ValueError('expected pilot and consecutive crafting tiers')
    pilot=original.checked('craft_pilot',paths[0])
    if not original.gate(pilot)['behavior']:
        raise ValueError('unqualified behavior')
    rows=[r for i,p in enumerate(paths[1:],1) for r in original.checked('craft_'+str(i),p)]
    original.identity(pilot+rows)
    return dict(strict_complete=all(original.parse(r) is not None for r in rows if r['stage']=='opening'),
                strict_bounds=analyze(rows,False,individual),period_sensitivity=analyze(rows,True,individual))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('paths',nargs='+',type=Path)
    cli.add_argument('--individual',action='store_true')
    args=cli.parse_args()
    print(json.dumps(run(args.paths,args.individual),indent=2,sort_keys=True,allow_nan=False))
