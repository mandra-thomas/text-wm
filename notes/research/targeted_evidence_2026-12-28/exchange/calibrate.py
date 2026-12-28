"""Rows are [family, occupied target count, first, observed, polarity, micro-nats].
Natural-log Yes versus No odds are rounded to six decimal places per candidate.
Run with Python 3 and NumPy.
"""
from itertools import product
from collections import Counter
import numpy as np, json,sys,math
from pathlib import Path

def stats(values,block):
    a=np.array(values,dtype=float)
    out={'mean':float(a.mean())}
    if block:
        b=a.reshape(-1,block).mean(axis=1)
        idx=np.random.default_rng(281308).integers(len(b),size=(10000,len(b)))
        out.update(blocks=b.tolist(),interval=np.quantile(b[idx].mean(axis=1),[.025,.975]).tolist())
    return out

def panel(rows,denom,block):
    n=len(set(r[0] for r in rows))
    laws=sorted({r[1] for r in rows},reverse=True)
    assert laws==([18,10,2] if denom==20 else [900,500,250,100,50,10,1])
    cells={tuple(r[:-1]):r[-1] for r in rows}
    assert len(cells)==len(rows)==n*len(laws)*8
    x=np.array([cells[k] for k in product(range(n),laws,'AB','AB','sf')],dtype=np.int64).reshape(n,len(laws),2,2,2)
    paired=x[...,0]-x[...,1]
    avg=paired.sum(2)
    methods={'success':x[:,:,0,:,0]*4,'first':paired[:,:,0]*2,'second':paired[:,:,1]*2,'average':avg,
             'subtract':(paired[:,:,0]-paired[:,1:2,0])*2,'combined':avg-avg[:,1:2]}
    assert np.array_equal(methods['combined'],(paired-paired[:,1:2]).sum(2))
    result={};raw={}
    for label,v in methods.items():
        dif=v[:,:,0]-v[:,:,1]
        good=dif*np.sign(np.array(laws)*2-denom)>0
        out={};result[label]=out
        rewards=[]
        for j,r in enumerate(laws):
            d=dif[:,j]
            p=np.array([r/denom,1-r/denom])
            pay=np.where(v[:,j]>0,p,.5).mean(1)
            rewards.append(pay)
            out[str(r)]=dict(gap=stats(d/4e6,block),positive=int(sum(d>0)),negative=int(sum(d<0)),ties=int(sum(d==0)),
                correct=int(sum(good[:,j])) if j!=1 else None,inverted=int(sum(~good[:,j] & (d!=0))) if j!=1 else None,
                oracle_gap=2*math.log(r/(denom-r)),payoff=stats(pay,block),oracle_payoff=(.5+max(p))/2)
        both=good[:,0]&good[:,laws.index(denom//10)]
        pay=(rewards[0]+rewards[laws.index(denom//10)])/2
        out.update(joint=int(sum(both)),joint_rate=stats(both,block),strong_payoff=stats(pay,block))
        raw[label]=(both.astype(int),pay,dif/4e6)
        if denom==1000:
            first=[];lost=0
            for row in good[:,2:]:
                k=next((j for j,x in enumerate(row) if x),None)
                first.append('never' if k is None else str(laws[k+2]))
                lost+=int(k is not None and not all(row[k:]))
            out.update(first_reversal=dict(Counter(first)),lost_later=lost,extreme_correct=stats(good[:,-1],block))
    out=result['combined']
    for j,k in enumerate(['joint_change','payoff_change']):
        out[k]=stats(raw['combined'][j]-raw['average'][j],block)
    return result,raw

if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps({k:panel(v,20,None)[0] for k,v in data.items()},indent=2,sort_keys=True))
