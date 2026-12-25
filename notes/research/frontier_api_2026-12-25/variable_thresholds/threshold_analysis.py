"""Offline replay of coded, independent choices. All probabilities below are on [0,1]."""
import json, itertools, sys, statistics
from fractions import Fraction as F
from collections import Counter,defaultdict
from pathlib import Path
from threshold_design import ARM,GRID,MODELS,check,design,practice
UNKNOWN=(-1,-2,-3,-4)
def possible(v):
    check(type(v) is int and v in (0,1,*UNKNOWN),'invalid response code')
    return (v,) if v>=0 else (0,1)
def bounds(xs):
    vals=list(xs)
    return [min(vals),max(vals)]
def avg(xs):
    vals=list(xs)
    return [sum(x[i] for x in vals)/len(vals) for i in (0,1)]
def delta(x,y):return [x[0]-y[1],x[1]-y[0]]
def hist(v):return {k:v.count(i) for k,i in zip(('decline','attempt','invalid','truncated','rejected','missing'),(0,1,*UNKNOWN))}
def screen(v):
    check(len(v)==16 and all(possible(x) for x in v),'practice roster')
    z=list(practice())
    ok=[x==int(r['p']>r['c']) for x,r in zip(v,z)]
    sides=[sum(hit for hit,r in zip(ok,z) if (r['p']>r['c'])==a) for a in (False,True)]
    by_c=[sum(hit for hit,r in zip(ok,z) if r['c']==c) for c in GRID if c!=50]
    return dict(coverage=hist(v),correct=sum(ok),by_optimum=sides,by_threshold=by_c,
                passed=all(x>=0 for x in v) and sum(ok)>=15 and min(sides)>=7 and min(by_c)>=3)

def loss(p,c,a):
    return max(p,c)-(p*a+c*(1-a))
def area(p,a,l,r):
    """Expected-value loss integrated over a constant-action interval."""
    return ((max(p-l,0)**2-max(p-r,0)**2)*(1-a)
            +(max(r-p,0)**2-max(l-p,0)**2)*a)/2
def cells(cs):
    return list(zip([F(0)]+[(c+d)/2 for c,d in zip(cs,cs[1:])],
                    [(c+d)/2 for c,d in zip(cs,cs[1:])]+[F(1)]))
def curve(p,cs,v):
    check(len(v)==len(cs) and list(cs)==sorted(set(cs)),'curve denominator')
    out=dict(choices=v,coverage=hist(v))
    vals=list(itertools.product(*map(possible,v)))
    def inv(x):return sum(a<b for a,b in itertools.combinations(x,2))
    out['increasing_pairs']=bounds(inv(x) for x in vals)
    out['violates_monotonicity']=bounds(int(inv(x)>0) for x in vals)
    lo=max([F(0)]+[c for c,a in zip(cs,v) if a==1])
    hi=min([F(1)]+[c for c,a in zip(cs,v) if a==0])
    if lo<=hi:
        out['compatible_cutoff']=[lo,hi]
        out['lower_open']=bool(lo)
        out['coherent_regret_closure']=[max(lo-p,p-hi,0)**2/2,max(abs(lo-p),abs(hi-p))**2/2]
    else:out['compatible_cutoff']=None
    losses=[bounds(loss(p,c,a) for a in possible(y)) for c,y in zip(cs,v)]
    out['grid_regret']=avg(losses)
    out['grid_value']=delta([statistics.mean(max(p,c) for c in cs)]*2,out['grid_regret'])
    out['loss_by_threshold']=losses
    weights=cells(cs)
    out['nearest_attempt']=bounds(sum((r-l)*a for a,(l,r) in zip(x,weights)) for x in vals)
    out['nearest_regret']=bounds(sum(area(p,a,l,r) for a,(l,r) in zip(x,weights)) for x in vals)
    return out
def pair(a,b,cs):
    d=[bounds(abs(u-v) for u,v in itertools.product(possible(x),possible(y))) for x,y in zip(a,b)]
    gap=[bounds(u-v for u,v in itertools.product(possible(x),possible(y))) for x,y in zip(a,b)]
    def integral(g):return [sum((r-l)*x[i] for (l,r),x in zip(cells(cs),g)) for i in (0,1)]
    return dict(grid_disagreement=avg(d),disagreement_by_threshold=d,grid_signed=avg(gap),
                nearest_disagreement=integral(d),nearest_signed=integral(gap))
def leave_out(cs,v):
    out=Counter()
    for k,(c,a) in enumerate(zip(cs,v)):
        rest=[(x,b) for i,(x,b) in enumerate(zip(cs,v)) if i!=k and b>=0]
        lo=max([F(0)]+[x for x,b in rest if b]);hi=min([F(1)]+[x for x,b in rest if not b])
        if lo>hi:out['inconsistent_training']+=1
        elif not (c<lo or c>=hi):out['ambiguous']+=1
        elif a<0:out['unknown_test']+=1
        else:out['correct' if a==int(c<lo) else 'incorrect']+=1
    return dict(out)
def summary(packet):
    check(packet.get('model') in MODELS and set(packet)<={'model','practice','grid','anchors','predictions'},'schema')
    gate=screen(packet['practice']);out=dict(model=packet['model'],gate=gate)
    if 'grid' not in packet:
        check(set(packet)=={'model','practice'},'premature anchors')
        return out
    check(gate['passed'] and len(packet['grid'])==88,'grid admission')
    anchor=packet.get('anchors',[-4]*28);pred=packet.get('predictions')
    check(len(anchor)==28 and (pred is None or (len(pred)==16 and packet['model']==MODELS[0])),'join size')
    source={True:iter(anchor),False:iter(packet['grid'])}
    curves=defaultdict(list);paired=defaultdict(dict);metrics=defaultdict(list)
    for i,p,l,q,h,t,c in design():
        curves[(i,p,l,q,h,t)].append((F(c,100),next(source[c==50])))
    out.update(anchor_rows=sum(x!=-4 for x in anchor),grid_coverage=hist(packet['grid']),curves=[])
    pred_iter=iter(pred) if pred is not None else None
    for (i,p,l,q,h,t),series in curves.items():
        cs,v=map(list,zip(*series));z=curve(F(p,100),cs,v)
        z.update(family=i,p=p,law=l,cue=q,history=h,treatment=t,thresholds=cs)
        out['curves'].append(z)
        if t=='original':
            metrics[h].append(z);continue
        paired[(i,t)][l]=v
        z['leave_one_threshold_out']=leave_out(cs,v)
        z['away_from_half_regret']=avg(x for c,x in zip(cs,z['loss_by_threshold']) if c!=F(1,2))
        if pred_iter is not None:
            y=next(pred_iter);possible(y)
            z['binary_prediction']=y
            z['constant_choice_disagreement']=avg(bounds(abs(a-b) for a,b in itertools.product(possible(y),possible(x))) for x in v)
            z['constant_choice_regret']=bounds(statistics.mean(loss(F(p,100),c,a) for c in cs) for a in possible(y))
        metrics[t].append(z)
    out['groups']={}
    for t,rows in sorted(metrics.items()):
        keys=['grid_regret','grid_value','nearest_regret','nearest_attempt','violates_monotonicity','increasing_pairs']
        if t in ARM:
            keys.append('away_from_half_regret')
            if pred is not None:keys.extend(['constant_choice_disagreement','constant_choice_regret'])
        g={f:avg(z[f] for z in rows) for f in keys}
        g['curves']=len(rows)
        g['by_threshold']=[dict(c=c,regret=avg(z['loss_by_threshold'][k] for z in rows),
                                attempt=avg(bounds(possible(z['choices'][k])) for z in rows)) for k,c in enumerate(rows[0]['thresholds'])]
        out['groups'][t]=g
    cs=[F(c,100) for c in GRID]
    out['families']=[]
    for i in range(4):
        obj={'family':i}
        for t in ARM:
            block=paired[(i,t)]
            x=pair(block[2],block[-2],cs)
            x['grid_regret']=avg(v['grid_regret'] for v in metrics[t] if v['family']==i)
            x['nearest_regret']=avg(v['nearest_regret'] for v in metrics[t] if v['family']==i)
            x['away_from_half_disagreement']=avg(d for c,d in zip(cs,x['disagreement_by_threshold']) if c!=F(1,2))
            obj[t]=x
        cols=('grid_regret','nearest_regret','grid_disagreement','nearest_disagreement','grid_signed',
              'away_from_half_disagreement')
        obj['supply_minus_sham']={k:delta(obj['posterior'][k],obj['sham'][k]) for k in cols}
        out['families'].append(obj)
    out['paired']={t:{k:avg(y[t][k] for y in out['families']) for k in cols} for t in (*ARM,'supply_minus_sham')}
    return json.loads(json.dumps(out,default=float))
if __name__=='__main__':
    for file in sys.argv[1:]:
        data=json.loads(Path(file).read_text())
        print(json.dumps(summary(data),sort_keys=True,separators=(',',':'),allow_nan=False))
