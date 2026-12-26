"""Exact expected payoffs for controlled synthetic assignment problems."""
from fractions import Fraction as F
import itertools
import random

SEED = 26122026

def joint(prior, present, absent):
    assert sum(present)==sum(absent)==1
    return [(prior*a,(1-prior)*b) for a,b in zip(present,absent,strict=True)]

def rewards(pairs,win,loss,sure):
    attempt=[a*win+b*loss for a,b in pairs]
    pass_=[(a+b)*sure for a,b in pairs]
    return max(sum(attempt),sum(pass_)),sum(map(max,attempt,pass_)),attempt,pass_

def cutoff_value(scores,attempt,pass_):
    take=sum(attempt);best=max(take,sum(pass_))
    for _,group in itertools.groupby(sorted(zip(scores,attempt,pass_)),key=lambda z:z[0]):
        for _,a,b in group:take+=b-a
        best=max(best,take)
    return best

def simulate(n):
    rng=random.Random(SEED)
    groups={k: [] for k in (2,3,4,8)}
    for i in range(n):
        k=rng.choice((2,3,4,8));prior=F(rng.randint(1,19),20)
        pos=[rng.randint(1,24) for _ in range(k)];neg=[rng.randint(1,24) for _ in range(k)]
        if i%6==0:neg=pos[:]
        weight=F(rng.randint(0,10),10)
        x=[F(w,sum(pos)) for w in pos]
        y=[weight*F(w,sum(neg))+(1-weight)*u for w,u in zip(neg,x)]
        # Observe an empty report whose probabilities given presence/absence both vary.
        miss=F(rng.randint(1,20),20);specificity=F(rng.randint(1,20),20)
        updated=prior*miss/(prior*miss+(1-prior)*specificity)
        win,loss=F(rng.randint(1,10),5),F(-rng.randint(0,6),5)
        sure=loss+(win-loss)*F(rng.randint(1,19),20)
        pairs=joint(updated,x,y)
        post=[a/(a+b) for a,b in pairs]
        blind,oracle,attempt,pass_=rewards(pairs,win,loss,sure)
        right=cutoff_value(post,attempt,pass_);wrong=cutoff_value([-v for v in post],attempt,pass_)
        # Independent exhaustive enumeration of every possible task-indexed action.
        brute=max(sum(a if flag else b for flag,a,b in zip(bits,attempt,pass_)) for bits in itertools.product((False,True),repeat=k))
        assert sum(a+b for a,b in pairs)==1 and brute==oracle==right and blind==wrong
        groups[k].append(oracle-blind)

    def summary(values):
        mean = sum(values)/len(values)
        return dict(problems=len(values),
                    positive_information_value=sum(v>0 for v in values),
                    mean_information_value=float(mean))
    return dict(seed=SEED, **summary(sum(groups.values(),[])),
                by_tasks={k:summary(v) for k,v in groups.items()})
