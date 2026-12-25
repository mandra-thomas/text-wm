"""Frozen paired binary confirmation. Only complete coded panels enter this routine."""
from fractions import Fraction
from math import comb
from pathlib import Path
import itertools, json, sys
import numpy as np

PRO='deepseek-v4-pro/none'
ASTRA='gpt-6.3-astra/low'
ORDER=(0,1,1,0)  # reversed A, B then favorable A, B
N=16
SEED=25122026


def check(ok):
    if not ok:
        raise ValueError('Unexpected confirmation data')


def strict(bits):
    check(len(bits)==4 and all(type(v) is int and v in (-3,-2,-1,0,1) for v in bits))
    if any(x>=0 and x!=v for x,v in zip(bits,ORDER)):
        return (0,)
    return (0,1) if min(bits)<0 else (1,)


def exact(w,l):
    n=w+l
    return min(Fraction(1),Fraction(2*sum(comb(n,j) for j in range(min(w,l)+1)),2**n))


def interval(bounds):
    a=np.array(bounds,dtype=float)
    check(a.shape==(N,2))
    draws=np.random.default_rng(SEED).integers(N,size=(5000,N))
    means=a[draws].mean(axis=1)
    return dict(bounds=a.mean(axis=0).tolist(),
                outer95=[float(np.quantile(means[:,0],.025)),float(np.quantile(means[:,1],.975))])


def analyze(panels):
    check(set(panels)=={PRO,ASTRA})
    flags={}
    result={}
    for setting in (PRO,ASTRA):
        x=panels[setting]
        check(type(x) is list and len(x)==4*N)
        flags[setting]=[strict(x[j:j+4]) for j in range(0,len(x),4)]
        result[setting]=dict(strict=interval([[min(g),max(g)] for g in flags[setting]]),
                             malformed=x.count(-1),truncated=x.count(-2),invalid=x.count(-3))
    states={(0,0)}
    paired=[]
    for a,b in zip(flags[ASTRA],flags[PRO]):
        differences={x-y for x,y in itertools.product(a,b)}
        paired.append([min(differences),max(differences)])
        states={(w+(d==1),l+(d==-1)) for d in differences for w,l in states}
    ps=[exact(w,l) for w,l in states]
    paired=interval(paired)
    passed=paired['bounds'][0]>0 and max(ps)<=Fraction(1,20)
    result['astra_minus_pro']=dict(**paired,possible_discordances=sorted(map(list,states)),
                                   exact_two_sided_p=[float(min(ps)),float(max(ps))],
                                   confirmed=bool(passed))
    return result


if __name__=='__main__':
    obj=json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(analyze(obj),indent=2,sort_keys=True,allow_nan=False))
