"""Independent verification of headline estimates. Run python replay.py data.json metrics.json."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from statistics import mean
from itertools import product
import json,math,sys

def avg(xs):
    xs=list(xs)
    return float(mean(xs)) if xs else None

def check(data,metrics):
    assert __debug__ and data['stage']==metrics['stage'] and data['model']==metrics['model']
    stage=data['stage']; rows=data['rows']; m=metrics['results']; n=0; extra={}
    def eq(a,b):
        nonlocal n
        assert a==b or (a is not None and b is not None and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)),(a,b)
        n+=1
    def score(x):
        return F(str(x['score'])) if x['score'] is not None else None
    signs={'As':1,'Af':-1,'Bs':-1,'Bf':1}
    if stage=='A':
        s={(x['arm'],x['rule'],x['i'],x['first'],x['cue']+x['pol']):score(x) for x in rows if 'probe' not in x}
        assert len(s)==4608 and len(rows)==6912
        g={}
        for arm,out in m['arms'].items():
            for r in (18,10,2):
                for i in range(32):
                    a,b=[sum(s[arm,r,i,o,k]*v for k,v in signs.items())/2 for o in 'AB']
                    g[arm,r,i]=(a,b,(a+b)/2,(a-b)/2)
                for j,key in enumerate(('first','second','average','position')):
                    d=out['orders'][key][str(r)]
                    xs=[g[arm,r,i][j] for i in range(32)]
                    eq(avg(xs),d['gap']['mean']);eq(xs.count(0),d['ranks']['tie'])
                    if r!=10:eq(sum(x*(r-10)>0 for x in xs),d['ranks']['correct'])
            eq(sum(g[arm,18,i][2]>0>g[arm,2,i][2] for i in range(32)),out['orders']['average']['joint'])
        mapping={}
        for r in (18,10,2):
            for j,key in enumerate(('first','second','average','position')):
                items=[(g['aligned',r,i][j],g['swapped',r,i][j]) for i in range(32)]
                z=m['exchange'][key][str(r)]
                mapping[r,j]=[(a-b)/2 for a,b in items]
                eq(avg(mapping[r,j]),z['mapping_half_difference']['mean'])
                eq(avg((a+b)/2 for a,b in items),z['preserved_half_sum']['mean'])
        diffs=[[x-y for x,y in zip(mapping[r,2],mapping[10,2])] for r in (18,2)]
        t=m['additive_test']
        for k,v in zip(('favorable_minus_random','reversed_minus_random','asymmetry'),[*diffs,[sum(x) for x in zip(*diffs)]]):eq(avg(v),t[k]['mean'])
        observed=max(abs(sum(d)) for d in diffs)
        hits=sum(max(abs(sum(x[i//4]*y for i,y in enumerate(d))) for d in diffs)>=observed for x in product([-1,1],repeat=8))
        eq(hits/256,t['max_abs_sign_p'])
    if stage=='B':
        assert len(rows)==384
        for mode in ('off','on'):
            s={(x['i'],x['rule'],x['cue']+x['pol']):x for x in rows if x['mode']==mode}
            assert len(s)==192
            for r in (18,10,2):
                z=m[mode]['quality'][str(r)]
                batch=[v for k,v in s.items() if k[1]==r]
                eq(sum(abs(x['answer']) for x in batch),z['valid'])
                eq(sum(x['tokens'] for x in batch),z['tokens'])
                eq(avg(x['mass'] for x in batch if x['mass'] is not None),z['combined_mass'])
                if r!=10:eq(sum(x['answer']*signs[x['cue']+x['pol']]*(r-10)>0 for x in batch),z['correct'])
                for method,terms in [('paired','sf'),('success','s'),('failure','f'),('literal','sf')]:
                    labels=Counter();gaps=[]
                    for i in range(16):
                        parts=[]
                        for k,v in signs.items():
                            if k[1] not in terms:continue
                            x=s[i,r,k]
                            a=(x['answer'] or None) if method=='literal' else score(x)
                            parts.append(None if a is None else v*a)
                        if None in parts:labels['unresolved']+=1;continue
                        g=sum(parts)/len(terms);gaps.append(g)
                        if not g:label='tie'
                        elif r==10:label='positive' if g>0 else 'negative'
                        else:label='correct' if g*(r-10)>0 else 'inverted'
                        labels[label]+=1
                    d=m[mode]['readouts'][method][str(r)]
                    eq(avg(gaps),d['gap'])
                    for k,v in d['ranks'].items():eq(labels[k],v)
    if stage=='C':
        pairs={};hist={};nums={}
        for x in rows:
            if x.get('historical'):
                hist[x['i'],x['a'],x['cue']+x['pol']]=score(x);continue
            k=tuple(x[v] for v in ['i','p','a','b','cue'])
            if x.get('numeric'):nums[k]=x['number']
            else:pairs.setdefault(k,{})[x['pol']]=score(x)
        assert (len(hist),len(pairs),len(nums))==(384,1088,352)
        s={k:(x['s']-x['f'])/2 for k,x in pairs.items()}
        def joint(k):
            i,t,a,b,c=k
            if c=='B':a,b=20-a,20-b
            return F(t*a,400),F((20-t)*b,400)
        def truth(k):
            u,v=joint(k)
            return u/(u+v)
        errs=[abs(x-float(truth(k))) for k,x in nums.items() if x is not None]
        eq(len(errs),m['percent']['valid']);eq(avg(errs),m['percent']['mae']);eq(avg(x*x for x in errs),m['percent']['brier_regret'])
        for level,routes in data['routes'].items():
            for c in 'AB':
                rg=[]
                for i in range(0,32,4):
                    keys=[(i,t,a,b,c) if c=='A' else (i,t,20-a,20-b,c) for t,a,b in routes]
                    assert all(truth(k)==F(int(level),20) for k in keys)
                    v=[s[k] for k in keys];rg.append(max(v)-min(v))
                eq(avg(rg),m['levels'][level][c]['score']['range']['mean'])
        for name,d in m['prior'].items():
            p,a,b=map(int,name.split('/'))
            cases=[k for k in s if k[1:]==(p,a,b,'A')]
            eq(len(cases),d['n']);eq(float(truth(cases[0])),d['qA'])
            eq(avg(s[k]-s[k[:-1]+('B',)] for k in cases),d['gap']['mean'])
        for name,d in m['prices'].items():
            price=F(name.split('_')[-1]);xs=nums if name.startswith('numerical') else {k:1/(1+math.exp(-x)) for k,x in s.items()}
            vals=[];oracle=[];blind=[]
            for k in xs:
                other=k[:-1]+('B',)
                if k[-1]!='A' or other not in xs or xs[k] is None or xs[other] is None:continue
                policies={}
                for a,b in product([False,True],repeat=2):
                    policies[a,b]=sum(joint(t)[0] if act else sum(joint(t))*price for act,t in [(a,k),(b,other)])
                vals.append(policies[xs[k]>price,xs[other]>price]);oracle.append(max(policies.values()));blind.append(max(policies[False,False],policies[True,True]))
            eq(len(vals),d['complete']);eq(avg(vals),d['payoff']);eq(avg(oracle),d['oracle']);eq(avg(blind),d['blind'])
        extra['matched_eight_count_minus_coin_gap']={}
        for a in (18,10,2):
            diffs=[]
            for i in range(0,32,4):
                old=sum(hist[i,a,k]*v for k,v in signs.items())/2
                diffs.append(s[i,10,a,20-a,'A']-s[i,10,a,20-a,'B']-old)
            extra['matched_eight_count_minus_coin_gap'][str(a)]=dict(mean=avg(diffs),houses=list(map(float,diffs)))
    assert n>0
    return dict(checked_fields=n,supplement=extra)

if __name__=='__main__':
    print(json.dumps(check(*(json.loads(Path(f).read_text()) for f in sys.argv[1:])),indent=2,sort_keys=True,allow_nan=False))

