"""Retrospective, offline, coded-data analysis. Python 3.10+, NumPy. No network."""
import collections, hashlib, itertools as it, json, math
from pathlib import Path
from statistics import mean,median
import numpy as np

HERE=Path(__file__).resolve().parent
assert __debug__
I=HERE/'coded.json'
dataset=json.loads(I.read_text())
T=['original','sham','table','posterior','both','repeat']
F=['sham','posterior','repeat']
routes=[(2,'A'),(2,'B'),(-2,'A'),(-2,'B')]
levels=[.25,.50,.75]
core={};fixed={}
for x in dataset['rows']:
    k=(x['family'],x['t'],(x['law'],x['cue']))
    if x['section']=='core':
        assert x['p']==(.9 if (x['law']==2)==(x['cue']=='A') else .1)
        core[k]=x
    else:
        assert x['section']=='offset' and x['p'] in levels
        n,d=x['prior'];a=9 if (x['law']==2)==(x['cue']=='A') else 1
        assert x['p']==n*a/(n*a+(d-n)*(10-a))
        fixed[k+(x['p'],)]=x
assert len(core)==576 and len(fixed)==288

def write(name,v):
    (HERE/name).write_text(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda a:a.item())+'\n')
def bernoulli_sum(p):
    # Coefficient of z^k in the product of the individual Bernoulli polynomials.
    pmf=[1.]
    for v in p:
        assert 0<=v<=1
        pmf=[a*(1-v)+b*v for a,b in zip(pmf+[0],[0]+pmf)]
    assert abs(sum(pmf)-1)<1e-10 and abs(sum(k*v for k,v in enumerate(pmf))-sum(p))<1e-9
    return pmf
def predictive(probs,observed):
    pmf=bernoulli_sum(probs)
    def quant(p):return next(k for k,v in enumerate(it.accumulate(pmf)) if v>=p)
    return dict(expected=sum(probs),observed=observed,pmf=pmf,
                central95=[quant(.025),quant(.975)],at_most=sum(pmf[:observed+1]),at_least=sum(pmf[observed:]))
def possibilities(b):return [0,1] if b is None else [b]
def bounds(a):return [min(a),max(a)]
def q(x,e):return 1/(1+math.exp(-x[e]['logit']))
def req(x,e):return (x['p']>.5)!=(e=='f')
def exact(x,e):
    if e=='ordinary':return x['prediction']
    return x[e]['first'] if x[e]['valid'] else None
def first(x,e):return x[e]['first']
def probability(x,e):return q(x,e) if req(x,e) else 1-q(x,e)
def agree(b,x,e):return int(b==req(x,e))
def strict_count(rows,e,correct=False):
    def matches(x):
        return [agree(b,x,e) if correct else b for b in possibilities(exact(x,e))]
    return [sum(f(matches(x)) for x in rows) for f in [min,max]]
def valid_counts(rows,e):
    valid=[x for x in rows if exact(x,e)!=None]
    return dict(n=len(rows),valid=len(valid),valid_yes=sum(exact(x,e) for x in valid),
                valid_correct=sum(agree(exact(x,e),x,e) for x in valid),yes_bounds=strict_count(rows,e),correct_bounds=strict_count(rows,e,True))
def item_metrics(rows,e):
    d=valid_counts(rows,e);n=len(rows)
    # Each correct disposition improves the equal-weight mean by 0.4/n on this balanced grid.
    d['payoff_bounds']=[.3+.4*c/n for c in d['correct_bounds']]
    if e!='ordinary':
        yes=predictive([q(x,e)for x in rows],sum(first(x,e)for x in rows))
        correct=predictive([probability(x,e) for x in rows],sum(agree(first(x,e),x,e) for x in rows))
        assert abs(.3+.4*correct['expected']/n-mean(.5+(x['p']-.5)*(q(x,e) if e=='s' else 1-q(x,e)) for x in rows))<1e-10
        d.update(yes=yes,correct=correct,mean_yes=yes['expected']/n,mean_correct=correct['expected']/n,
                 payoff_expected=.3+.4*correct['expected']/n,payoff_first=.3+.4*correct['observed']/n,
                 payoff_central95=[.3+.4*v/n for v in correct['central95']],
                 mass_min=min(x[e]['mass']for x in rows),mass_mean=mean(x[e]['mass']for x in rows))
    return d
def pair_metrics(rows):
    d={'n':len(rows),'both_valid':sum(x['s']['valid'] and x['f']['valid']for x in rows)}
    for b,c in it.product([1,0],repeat=2):
        label=('Y' if b else 'N')+('Y' if c else 'N')
        def possible(x):return [int(a==b and u==c) for a,u in it.product(possibilities(exact(x,'s')),possibilities(exact(x,'f')))]
        d[label]=dict(predictive([(q(x,'s')if b else 1-q(x,'s'))*(q(x,'f')if c else 1-q(x,'f'))for x in rows],
                                sum(first(x,'s')==b and first(x,'f')==c for x in rows)),
                      valid_count=sum(exact(x,'s')==b and exact(x,'f')==c for x in rows),
                      bounds=[sum(f(possible(x)) for x in rows)for f in [min,max]])
    assert sum(d[k]['observed'] for k in ('YY','YN','NY','NN'))==len(rows)
    return d
def family_tests(groups,e):
    def potential(g):return [int(all(agree(b,x,e) for b,x in zip(draw,g)))for draw in it.product(*(possibilities(exact(x,e)) for x in g))]
    d=dict(complete_families=sum(all(exact(x,e)!=None for x in g)for g in groups),
           pass_bounds=[sum(f(potential(g))for g in groups)for f in [min,max]])
    if e=='ordinary':return d
    probs=[[probability(x,e)for x in group]for group in groups]
    r=[math.prod(p)for p in probs]
    observed=[int(all(agree(first(x,e),x,e)for x in g))for g in groups]
    lo=[max(0.,sum(p)-3)for p in probs];hi=[min(p)for p in probs]
    unnormalized=[math.prod(probability(x,e)*x[e]['mass']for x in g) for g in groups]
    d.update(predictive(r,sum(observed)),families=[g[0]['family']for g in groups],r=r,first_passes=observed,
             raw_candidate_expectation=sum(unnormalized),raw_candidate_zero=math.prod(1-z for z in unnormalized),
             zero=math.prod(1-z for z in r),any_dependence_expected=[sum(lo),sum(hi)],
             any_dependence_zero=[max(0.,1-sum(hi)),1-max(lo)])
    assert abs(d['zero']-d['pmf'][0])<1e-12
    return d
panels={}
for name,indices in [('first8',range(8)),('additional16',range(8,24)),('all24',range(24))]:
    panels[name]={}
    for t in T:
        groups=[[core[i,t,k]for k in routes]for i in indices]
        out=panels[name][t]={}
        for e in ['s','f','ordinary']:
            out[e]={'passes':family_tests(groups,e)}
        out['pairs']={}
        for key,L in [('both_laws',[2,-2]),('favorable',[2]),('reversed',[-2])]:
            rows=[x for group in groups for x in group if x['law'] in L]
            out['pairs'][key]=pair_metrics(rows)
            for e in ['s','f','ordinary']:out[e][key]=item_metrics(rows,e)
assert [round(panels['first8']['both'][e]['passes']['zero'],2)for e in ['s','f']]==[.19,.78]
write('generation.json',panels)
write('items.json',[dict(family=x['family'],t=x['t'],law=x['law'],cue=x['cue'],wording=e,required_yes=req(x,e),expected_yes=q(x,e),
    expected_correct=probability(x,e),observed_first=first(x,e),observed_exact=exact(x,e),observed_first_correct=agree(first(x,e),x,e),
    expected_payoff=.5+(x['p']-.5)*(q(x,e)if e=='s' else 1-q(x,e)),
    observed_first_payoff=.5+(x['p']-.5)*(first(x,e) if e=='s' else 1-first(x,e)))for x in core.values()for e in ['s','f']])

# Exact, paired eight-family empirical bootstrap. Enumerate individual multiplicities and
# weight by the number of ordered resamples with those multiplicities.
W=np.array([np.bincount(z,minlength=8)for z in it.combinations_with_replacement(range(8),8)])
weights=np.array([math.factorial(8)//math.prod(math.factorial(int(a))for a in z)for z in W])
assert sum(weights)==8**8
def ci(v):
    a=W@np.asarray(v)/8
    ix=np.argsort(a)
    return a[ix[np.searchsorted(np.cumsum(weights[ix]),np.array([.025,.975])*sum(weights))]].tolist()
def summary(v):
    return dict(family=v,mean=mean(v),bootstrap95=ci(v))
def interval(v):
    a,b=map(list,zip(*v));return dict(family=v,mean=[mean(a),mean(b)],outer95=[ci(a)[0],ci(b)[1]])
def contrast(v,w):
    return summary([a-b for a,b in zip(v,w)])
def contrast_bounds(v,w):
    return interval([[a-d,b-c]for (a,b),(c,d) in zip(v,w)])
def score(x,e='balanced'):
    return dict(balanced=(x['s']['logit']-x['f']['logit'])/2,success=x['s']['logit'],neg_failure=-x['f']['logit'])[e]
def avg_bounds(v):return list(map(mean,zip(*v)))
def triple(i,t,k):return [fixed[i,t,k,p]for p in levels]
def scores_by_format(t,e):
    data=collections.defaultdict(list);raw=[]
    for i in range(8):
        a=np.array([[score(x,e)for x in triple(i,t,k)] for k in routes])
        l,m,h=a.T
        values={'higher':(h>l).astype(int),'increasing':((h>m)&(m>l)).astype(int),
                'correct_endpoints':((h>0)&(l<=0)).astype(int),'gap':h-l,
                'low':l,'middle':m,'high':h,'endpoint_payoff':.5+.125*((h>0).astype(int)-(l>0).astype(int))}
        for key,v in values.items():data[key].append(float(v.mean()))
        raw.append(a.tolist())
    return dict(metrics={k:summary(v)for k,v in data.items()},raw=raw)
def binary_triples(t,e):
    data=collections.defaultdict(list)
    for i in range(8):
        v=collections.defaultdict(list)
        for k in routes:
            cells=triple(i,t,k)
            opts=list(it.product(*(possibilities(exact(x,e))for x in cells)))
            if e=='f':opts=[tuple(1-y for y in o)for o in opts]
            for name,fn in [('low',lambda l,m,h:l),('middle',lambda l,m,h:m),('high',lambda l,m,h:h),
                            ('gap',lambda l,m,h:h-l),('correct_endpoints',lambda l,m,h:int(l<h)),
                            ('endpoint_payoff',lambda l,m,h:.5+.125*(h-l))]:
                v[name].append(bounds([fn(*o)for o in opts]))
        for k,z in v.items():data[k].append(avg_bounds(z))
    return dict(metrics={k:interval(v)for k,v in data.items()},valid=[sum(exact(fixed[i,t,k,p],e)!=None for i,k in it.product(range(8),routes))for p in levels])
def diff_pairs(i,t,p,pairs):
    X=[fixed[i,t,routes[j],p] for j in range(4)]
    if pairs=='heading':
        return list(zip(X,[fixed[i,'repeat',r,p] for r in routes]))
    return [(X[a],X[b]) for a,b in pairs]
pairtypes={'same_prior':[(0,3),(1,2)],'cue_favorable':[(0,1)],'cue_reversed':[(2,3)],'law_A':[(0,2)],'law_B':[(1,3)],'highLR_route':[(0,3)],'lowLR_route':[(1,2)]}
def pair_summary(t,pairs,ps):
    agg=collections.defaultdict(list)
    for i in range(8):
        pp=[z for p in ps for z in diff_pairs(i,t,p,pairs)]
        for key,fn in [('signed',lambda a,b:a-b),('absolute',lambda a,b:abs(a-b)),('cross_zero',lambda a,b:int((a>0)!=(b>0)))]:
            agg[key].append(mean(fn(score(x),score(y))for x,y in pp))
        for e in ('ordinary','s','f'):
            for key,fn in [('disagree',lambda a,b:int(a!=b)),('signed',lambda a,b:a-b)]:
                agg[e+'_'+key].append(avg_bounds([bounds([fn(a,b)for a,b in it.product(possibilities(exact(x,e)),possibilities(exact(y,e)))])for x,y in pp]))
    return {k:(interval if isinstance(z[0],list)else summary)(z)for k,z in agg.items()}
formats={t:{**{e:scores_by_format(t,e)for e in ('balanced','success','neg_failure')},
            **{e:binary_triples(t,e)for e in ('ordinary','s','f')}} for t in F}
def compare_metrics(a,b):
    return {k:(contrast_bounds if isinstance(v['mean'],list) else contrast)(v['family'],b[k]['family'])for k,v in a.items()}
changes={}
for a,b in [('posterior','sham'),('posterior','repeat'),('repeat','sham')]:
    changes[a+'_minus_'+b]={e:compare_metrics(formats[a][e]['metrics'],formats[b][e]['metrics'])for e in formats[a]}
sensitivity={}
for label,ps in [('all',levels)]+[(str(p),[p])for p in levels]:
    s=sensitivity[label]={}
    s['heading']=pair_summary('sham','heading',ps)
    for t in F:s[t]={k:pair_summary(t,z,ps)for k,z in pairtypes.items()}
    for t in F:
        # Every same-prior pair uses distinct prompts. To bound the comparison against
        # headings, complete the *shared* responses jointly before taking extrema.
        z=compare_metrics(s[t]['same_prior'],s['heading'])
        for e in ['ordinary','s','f']:
            for kind,fn in [('disagree',lambda a,b:int(a!=b)),('signed',lambda a,b:a-b)]:
                v=[]
                for i in range(8):
                    sub=[]
                    for p in ps:
                        cells={(u,r):possibilities(exact(fixed[i,u,r,p],e))for u in dict.fromkeys((t,'sham','repeat')) for r in routes}
                        vals=[]
                        for draw in it.product(*cells.values()):
                            x=dict(zip(cells,draw))
                            vals.append(mean(fn(x[t,routes[a]],x[t,routes[b]])for a,b in pairtypes['same_prior'])-
                                        mean(fn(x['sham',r],x['repeat',r])for r in routes))
                        sub.append(bounds(vals))
                    v.append(avg_bounds(sub))
                z[e+'_'+kind]=interval(v)
        s[t+'_route_minus_heading']=z
    s['posterior_route_minus_sham_route']=compare_metrics(s['posterior']['same_prior'],s['sham']['same_prior'])
expected=[[22,9,2],[30,18,10],[18,10,2]]
assert [[formats[t]['balanced']['metrics'][k]['mean']*32 for k in ['higher','increasing','correct_endpoints']]for t in F]==expected
write('fixed.json',dict(formats=formats,changes=changes,sensitivity=sensitivity))
rep=dataset['repeats'];repeats={}
def repeat_group(rows):
    return dict(n=len(rows),valid_pairs=sum(None not in r['draws']for r in rows),same_prompt_disagreements=[sum(f([int(a!=b)for a,b in it.product(*map(possibilities,r['draws']))])for r in rows)for f in (min,max)])
repeats['objective']=repeat_group([r for r in rep if r['study']=='objective'])
for t in ['sham','posterior']:
    rows=[r for r in rep if r['t']==t]
    d=repeats[t]=repeat_group(rows);results=[]
    for p in levels:
        x,y=sorted([r for r in rows if r['p']==p],key=lambda r:r['law'])
        assert x['law']==-2 and y['law']==2 and x['cue']!=y['cue'] and x['family']==y['family']
        for rr in (x,y):assert rr['draws'][0]==fixed[rr['family'],t,(rr['law'],rr['cue']),p]['prediction']
        vals=[]
        for a,b,c,e in it.product(*map(possibilities,x['draws']+y['draws'])):
            same=(abs(a-b)+abs(c-e))/2;cross=(abs(a-e)+abs(c-b))/2
            assert cross-same==(a-c)*(b-e)
            vals.append((same,cross,cross-same))
        results.append(list(map(bounds,zip(*vals))))
    d['by_level_same_cross_excess']=results
    d['avg_same_cross_excess']=[avg_bounds(col)for col in zip(*results)]
write('repeats.json',repeats)
print('Passed benchmarks, normalized distributions, closed-panel dimensions and payoff identities.')
