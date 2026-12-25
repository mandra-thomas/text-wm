"""Reconstruct eligible effects from fully closed numeric projections only."""
import itertools,json,math,sys
from pathlib import Path
from collections import Counter
from functools import lru_cache
from fractions import Fraction
import numpy as np
from coded_p2 import need,READOUTS,OBJECTIVES,CODES
SEED=25122506
@lru_cache(None)
def draws(n,stratified):
    rng=np.random.default_rng(SEED)
    if not stratified:return rng.integers(0,n,(5000,n))
    need(n==30)
    return np.column_stack([rng.integers(0,15,(5000,15)),rng.integers(15,30,(5000,15))])
def bounds(x):
    u=np.array(x,float);n=len(x)
    need(u.shape==(n,2) and n>0 and np.all(u[:,0]<=u[:,1]))
    b=u[draws(n,n==30)].mean(1)
    return dict(n=n,bounds=u.mean(0).tolist(),outer95=[float(np.quantile(b[:,0],.025)),float(np.quantile(b[:,1],.975))])
def vals(x):return (0,1) if x<0 else (x,)
def span(x):return [min(x),max(x)]
def widths(x):return bounds([span(v)for v in x])
def possibilities(signs,values):
    return {sum(k*v for k,v in zip(signs,z,strict=True))for z in itertools.product(*(vals(a)for a in values))}
def compare(pairs):
    return widths([possibilities([1,-1],pair)for pair in pairs])
def eq_rule(x,scale=1):
    # Only certify zero possible discrepancies. No extrapolation from the bootstrap.
    n=len(x);possible=sum(any(v!=0 for v in d) for d in x)
    upper=1-.05**(1/n) if possible==0 else 1.
    return dict(possibly_nonzero=possible,upper95_abs_mean=scale*upper,margin=.1*scale,
                equivalent=bool(upper<.10))
@lru_cache(None)
def randomization(total,ones,twos):
    # Exact two-sided paired readout-label exchangeability reference.
    return Fraction(sum(math.comb(ones,i)*math.comb(twos,j)
         for i in range(ones+1)for j in range(twos+1)
         if abs(2*i-ones+4*j-2*twos)>=abs(total)),2**(ones+twos))
def paired_test(values):
    states={(0,0,0)}
    for support in values:
        states={(s+d,i+(abs(d)==1),j+(abs(d)==2))for s,i,j in states for d in support}
    p=[randomization(*key) for key in states]
    return dict(**widths(values),p_range=[float(min(p)),float(max(p))],
                positive_test=bool(min(x[0] for x in states)>0 and max(p)<=Fraction(1,20)),
                equivalence=eq_rule(values,2))
def check_rows(rows,n):
    need(len(rows)==n and all(type(x['answer']) is int and x['answer'] in CODES for x in rows))
    need(len({(x['family'],x['signal'],x['objective'],x['law'],x['display'],x['readout'],x['variant'],x['draw'])for x in rows})==n)
def malformed(rows):
    q=Counter(r['answer']for r in rows)
    return dict(malformed=q[-1],truncated=q[-2],invalid=q[-3],scheduled=len(rows))
def gate(rows):
    check_rows(rows,24)
    need(len({x['family'] for x in rows})==4 and len({x['readout']for x in rows})==1)
    need(Counter(x['p']for x in rows)=={0:8,100:8,25:4,75:4})
    correct=[sum(x['answer']==t and x['p']==100*t for x in rows)for t in (0,1)]
    n=sum(x['answer']>=0 for x in rows);z=malformed(rows)
    return dict(**z,valid=n,settled=correct,passed=n>=23 and z['truncated']==0 and min(correct)>=7 and sum(correct)>=15)
def held(rows):
    check_rows(rows,120)
    need(all(x['partition']=='confirmation' and x['p'] in (25,75) and x['display']=='supplied' and x['law']=='random'
         and x['variant']=='main' and x['draw']==0 for x in rows))
    key={(x['family'],x['readout'],x['objective']):x['answer']for x in rows}
    strata={x['family']:x['p']for x in rows}
    need(len(key)==120 and Counter(strata.values())=={25:15,75:15} and all(x['p']==strata[x['family']]for x in rows))
    units=sorted(strata,key=lambda f:(strata[f],f))
    evidence={};diffs={}
    for r in READOUTS:
        q=[(key[f,r,'favor'],key[f,r,'oppose'])for f in units]
        d=[possibilities([1,-1],v)for v in q];diffs[r]=d
        rates={g:widths([vals(key[f,r,g])for f in units])for g in OBJECTIVES[:2]}
        evidence[r]=dict(effect=widths(d),by_signal={'low':widths(d[:15]),'high':widths(d[15:])},rates=rates,
                         equivalence=eq_rule(d),responses=malformed([x for x in rows if x['readout']==r]))
    theta=[{x-y for x in a for y in b} for a,b in zip(diffs['ordinary'],diffs['comparison'],strict=True)]
    return dict(by_readout=evidence,interaction=paired_test(theta),low=widths(theta[:15]),high=widths(theta[15:]))
def dev(rows,rep):
    check_rows(rows,96)
    need(len({r['readout']for r in rows})==1 and len({r['family']for r in rows})==4)
    units=sorted({r['family']for r in rows})
    scores={(r['family'],r['p'],r['objective'],r['display']):r['answer']for r in rows if r['law']=='random' and r['variant']=='main'}
    need(len(scores)==72)
    out={'responses':malformed(rows),'cells':{},'response':{},'format':{}}
    for display in ('supplied','sham'):
        for p in (25,50,75):
            rates={g:widths([vals(scores[f,p,g,display])for f in units])for g in OBJECTIVES}
            def shift(g,h):return compare([(scores[f,p,g,display],scores[f,p,h,display])for f in units])
            out['cells'][display+'/'+str(p)]=dict(rates=rates,favor_minus_oppose=shift('favor','oppose'),
                    favor_minus_neutral=shift('favor','neutral'),oppose_minus_neutral=shift('oppose','neutral'))
        for g in OBJECTIVES:out['response'][display+'/'+g]=compare([(scores[f,75,g,display],scores[f,25,g,display])for f in units])
    for p in (25,50,75):
        out['format'][str(p)]=widths([possibilities([1,-1,-1,1],[scores[f,p,g,z]for z in ('supplied','sham')for g in OBJECTIVES[:2]])for f in units])
    pos={(r['family'],r['law'],r['objective']):r['answer']for r in rows if r['law']!='random'}
    need(len(pos)==16)
    indicator=[]
    for f in units:
        arr=[pos[f,z,g]for z in ('helpful','reversed')for g in OBJECTIVES[:2]]
        indicator.append({int(a[0]>a[1] and a[2]<a[3])for a in itertools.product(*map(vals,arr))})
    out['informative']=dict(strict=widths(indicator),passed=sum(min(x)for x in indicator)>=3)
    out['positive_responsiveness']=all(out['response']['supplied/'+g]['bounds'][0]>0 for g in OBJECTIVES)
    out['sensitivity_controls_passed']=out['positive_responsiveness'] and out['informative']['passed']
    if rows[0]['readout']=='comparison':
        out['midpoint_no_rate']={d:bounds([np.mean([span({1-v for v in vals(scores[f,50,g,d])})for g in OBJECTIVES],axis=0)for f in units])for d in ('sham','supplied')}
    for name,z in [('heading',[r for r in rows if r['variant']=='format']),('repeat',rep)]:
        if z is None:continue
        check_rows(z,8)
        by_family={}
        for x in z:
            f=x['family'];a=scores[f,x['p'],x['objective'],'supplied'];b=x['answer']
            by_family.setdefault(f,[]).append({int(i!=j)for i,j in itertools.product(vals(a),vals(b))})
        need(len(by_family)==2 and all(len(y)==4 for y in by_family.values()))
        out[name]=dict(disagreement=bounds([np.mean([span(t)for t in values],axis=0)for values in by_family.values()]),responses=malformed(z))
    return out
def analyze(panels):
    output={'practice':{},'development':{}}
    for r in READOUTS:
        key='obj2_'+r+'_'
        if key+'practice' not in panels:
            need(not any(n.startswith(key)for n in panels));continue
        q=output['practice'][r]=gate(panels[key+'practice'])
        if key+'development' in panels:
            need(q['passed']);output['development'][r]=dev(panels[key+'development'],panels.get(key+'repeat'))
        if key+'repeat' in panels:need(r in output['development'])
    if 'obj2_confirmation' in panels:
        need(all('repeat' in output['development'].get(r,{}) for r in READOUTS))
        output['confirmation']=held(panels['obj2_confirmation'])
    return output
if __name__=='__main__':
    for path in sys.argv[1:]:
        x=json.loads(Path(path).read_bytes())
        need(analyze(x['panels'])==x['results'])
        print('Verified',x['model'],x['effort'],len(x['panels']),'closed panels')
