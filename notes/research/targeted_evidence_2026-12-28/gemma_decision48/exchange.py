"""Secondary policy. Read a released 32-house or 64-house data.json."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import json,sys
from calibrate import stats

def run(data):
    d={}
    for row in data['rows']:
        if isinstance(row,dict):
            if 'probe' in row:continue
            a,i,r,o,c,p=[row[k] for k in ('arm','i','rule','first','cue','pol')]
            v=round(row['score']*1e6)
        else:a,i,r,o,c,p,v,length=row
        if a in ('bare','aligned','swapped'):
            key=i,a,r,o,c,p
            assert key not in d
            d[key]=v
    n=len(d)//72
    assert n in [32,64] and len(d)==72*n
    out={};units={}
    for label,arms in [('bare',['bare']),('aligned',['aligned']),('swapped',['swapped']),('exchange',['aligned','swapped'])]:
        rows=[]
        for i in range(n):
            def s(law,c):
                return sum(d[i,a,law,o,c,'s']-d[i,a,law,o,c,'f'] for a,o in product(arms,'AB'))
            fv,rv=[[s(r,c) for c in 'AB'] for r in [18,2]]
            gain=int(fv[0]>0)-int(fv[1]>0)-int(rv[0]>0)+int(rv[1]>0)
            rows.append(dict(joint=int(fv[0]>fv[1] and rv[0]<rv[1]),payoff=float(F(5+gain,10)),
                         favorable=int(fv[0]>fv[1]),reversed=int(rv[0]<rv[1]),any_tie=int(fv[0]==fv[1] or rv[0]==rv[1]),
                         both_attempts=int(fv[0]>0 and fv[1]>0)+int(rv[0]>0 and rv[1]>0),
                         both_pass=int(fv[0]<=0 and fv[1]<=0)+int(rv[0]<=0 and rv[1]<=0),
                         all_decisions=int(gain==2)))
        units[label]=rows
        out[label]={k:stats([x[k] for x in rows],4) for k in rows[0]}
    for other in ['aligned','swapped','bare']:
        out['exchange_minus_'+other]={k:stats([x[k]-y[k] for x,y in zip(units['exchange'],units[other])],4) for k in ['joint','payoff','all_decisions']}
    return out
if __name__=='__main__':
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())),indent=2,sort_keys=True))
