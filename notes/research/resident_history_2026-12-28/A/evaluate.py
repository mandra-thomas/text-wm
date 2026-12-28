"""Replay supplementary results with python evaluate.py data.json."""
import random,sys,json,math
from itertools import product
from pathlib import Path
from statistics import fmean
from collections import Counter
from analyze import summarize
from panel import panel

def estimate(data):
    allrows=[x for x in panel() if x['split']=='pilot']
    rows=[x for x in allrows if x['id'] in data]
    arms=sorted(set(r['arm'] for r in rows))
    assert len(data)==len(rows)==512*len(arms)
    for v in data.values():
        assert abs(v['s']-(v['logits'][0]-v['logits'][1]))<1e-6 and 0<=v['mass']<=1.00001
    fs=sorted(set(r['family'] for r in rows));assert len(fs)==32
    rng=random.Random(261226)
    draws=[rng.choices(range(32),k=32) for _ in range(10000)]
    blocks=sorted(set(i//2 for i in fs))
    rng=random.Random(281409)
    sets={k:[j for j,f in enumerate(fs) if f//2==k] for k in blocks}
    bdraws=[[j for k in rng.choices(blocks,k=len(blocks)) for j in sets[k]] for _ in range(10000)]
    def ci(vals,block=False):
        z=sorted(sum(vals[i] for i in draw)/len(draw) for draw in (bdraws if block else draws))
        return dict(mean=fmean(vals),interval=[z[249],z[9749]])
    out={}
    for mode in ['paired','s','f']:
        result={};out[mode]=result
        joint={};shifts={};gaps={}
        for arm in arms:
            sub=[r for r in rows if r['arm']==arm]
            table={(r['family'],r['v'],r['t'],r['c'],r['pol']):data[r['id']]['s'] for r in sub}
            def read(i,v,t,c):
                a,b=table[i,v,t,c,'s'],-table[i,v,t,c,'f']
                return (a+b)/2 if mode=='paired' else a if mode=='s' else b
            z=result[arm]={}
            good=[]
            for v in (0,1):
                scores=[(read(i,v,t,t),read(i,v,t,1-t)) for i in fs for t in range(2)]
                ds=[a-b for a,b in scores];gaps[arm,v]=ds
                orient=[(1-2*v)*d for d in ds]
                ev={'gap':ci([(a+b)/2 for a,b in zip(ds[::2],ds[1::2])]),'by_target':[]}
                for t in (0,1):
                    vals=ds[t::2]
                    ev['by_target'].append(dict(gap=ci(vals),positive=sum(x>0 for x in vals),negative=sum(x<0 for x in vals),ties=vals.count(0)))
                if arm!='control':
                    ok=[int(x>0 and y>0) for x,y in zip(orient[::2],orient[1::2])]
                    good.append(ok)
                    aligned=[(1-2*v)*y for a,b in scores for y in [a,-b]]
                    pay=[.5+.1*(1-2*v)*(int(a>0)-int(b>0)) for a,b in scores]
                    ev.update(correct_targets=sum(x>0 for x in orient),inverted=sum(x<0 for x in orient),ties=orient.count(0),both_targets=ci(ok),
                        strict_zero_correct=sum(x>0 for x in aligned),zero_ties=aligned.count(0),class_n=128,score_policy_payoff=ci([(a+b)/2 for a,b in zip(pay[::2],pay[1::2])]))
                z[str(v)]=ev
            u,w=gaps[arm,0],gaps[arm,1]
            shifts[arm]=[sum(u[j:j+2])/2-sum(w[j:j+2])/2 for j in range(0,64,2)]
            z['response']=ci(shifts[arm])
            if arm!='control':
                joint[arm]=[int(a and b) for a,b in zip(*good)]
                z['joint']=ci(joint[arm]);z['joint_n']=sum(joint[arm])
                z['family_misses']=[i for i,ok in enumerate(joint[arm]) if not ok]
                z['components']=[]
                for t in (0,1):
                    mid=[(a+b)/2 for a,b in zip(u[t::2],w[t::2])]
                    response=[(a-b)/2 for a,b in zip(u[t::2],w[t::2])]
                    item=dict(midpoint=ci(mid),half_response=ci(response),both_correct=sum(b>abs(a) for a,b in zip(mid,response)))
                    if arm=='examples' and 'control' in arms:
                        item['midpoint_minus_control']=ci([m-(a+b)/2 for m,a,b in zip(mid,gaps['control',0][t::2],gaps['control',1][t::2])])
                    z['components'].append(item)
            if mode=='paired':
                mass=[data[r['id']]['mass'] for r in sub]
                z['candidate_mass']=dict(mean=fmean(mass),minimum=min(mass),below_half=sum(x<.5 for x in mass),n=len(mass))
        diffs={}
        for a,b in [('examples','frequency'),('mechanism','frequency'),('examples','mechanism')]:
            if a in joint and b in joint:diffs[a+'_minus_'+b+'_joint']=[x-y for x,y in zip(joint[a],joint[b])]
        if 'examples' in arms and 'control' in arms:diffs['examples_minus_null_response']=[a-b for a,b in zip(shifts['examples'],shifts['control'])]
        result['contrasts']={k:dict(family=ci(d),schedule=ci(d,True)) for k,d in diffs.items()}
    if len(arms)==4:
        reg=summarize(rows,data)
        for k in ['examples_minus_frequency_joint','examples_minus_null_response']:
            assert reg[k]==out['paired']['contrasts'][k]['family']
        for a,d in reg['arms'].items():
            assert d['version_difference']==out['paired'][a]['response']
            if a!='control':assert d['joint_correct']==out['paired'][a]['joint']['mean']
        reg.pop('hosted_trigger')
        out['original_estimators']=reg
    return out
if __name__=='__main__':print(json.dumps(estimate(json.loads(Path(sys.argv[1]).read_text())),sort_keys=True,indent=2,allow_nan=False))
