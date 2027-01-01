"""Rebuild the six panels from anonymized observations using Python and NumPy."""
import collections, csv, gzip, json, sys, math
from itertools import product
from pathlib import Path
import numpy as np
import pilot
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'update_2026-12-30'))
import comparative as base

houses=[4*b+b%4 for b in range(16)]
laws=(18,2);arms=['aligned','swapped'];avg=lambda x:sum(x)/len(x)
def high(n,c):return (n==18)==(c=='A')
def val(v):return int(round(v['score']*1e6)) if v['score'] is not None else None
class Panel:
 def __init__(self):self.out=collections.defaultdict(lambda:collections.defaultdict(list))
 def put(self,i,*args):
    *labels,v=args
    if v is not None:self.out['/'.join(map(str,labels))][i].append(float(v))
 def summarize(self):
    out={}
    for key,d in self.out.items():
        z={i:avg(x) for i,x in d.items()};meas=base.intervals(z if not key.startswith('planner/') else {4*i:v for i,v in z.items()})
        if key.startswith('planner/'):meas['scene']=meas.pop('object');del meas['code']
        out[key]=dict(**meas,values=z,trials=sum(map(len,d.values())))
    return out
def goals(rs,p):
 x={};y={}
 for r,v in rs:
    k=r['i'],r['arm'],r['goal'],r['question'],r['first'],r['rule'],r['cue']
    if r['group']=='lexical':x[k+(r['entry'],)]=val(v)
    else:y[k+(r['rate'],)]=val(v)
 for i in houses:
    for metric in ['mapping','directed','opposite','tie','conflict_wrong']:
        t={}
        for g,q in product(['explore','pick','retrieve','count','avoid','other'],['state','pick','retrieve']):
            vals=[]
            for n in laws:
                a,b=[avg([x[i,arm,g,q,o,n,'A',e]-x[i,arm,g,q,o,n,'B',e] for o,e in product('AB',repeat=2)]) for arm in arms]
                sw=base.switches(a,b)
                z=dict(mapping=(a-b)/2e6,directed=sw=='directed',opposite=sw=='opposite',tie=sw=='tied',conflict_wrong=(a>0 if n==2 else b<0))[metric]
                vals.append(z);p.put(i,'lexical',metric,g,q,n,z)
            t[g,q]=avg(vals);p.put(i,'lexical',metric,g,q,'pooled',t[g,q])
        f={}
        for g,q in product(['pick','retrieve','count','avoid','other'],['pick','retrieve']):
            f[g,q]=t[g,q]-t['explore',q]-t[g,'state']+t['explore','state']
            p.put(i,'lexical',metric,'interaction',g,q,f[g,q])
        p.put(i,'lexical',metric,'shared_minus_crossed',(f['pick','pick']+f['retrieve','retrieve']-f['pick','retrieve']-f['retrieve','pick'])/2)
    for arm,g in product(arms+['bare'],['explore','retrieve']):
        if arm=='bare' and g!='explore':continue
        for o,n,c in product('AB',laws,'AB'):
            target=high(n,c);u={}
            for rate in [0,80]:
                state,act=[y[i,arm,g,q,o,n,c,rate] for q in ['state','action']]
                k=['locks',arm,g,'high' if target else 'low',rate]
                for label,v in dict(joint=(state*(1 if target else -1)>0 and act*(1 if target and not rate else -1)>0),state=state/1e6,action=act/1e6,tie=state==0 or act==0,split=state>0>act).items():p.put(i,*k,label,v)
                u[rate]=state,act
            if target:
                p.put(i,'locks',arm,g,'correct_both_lock_conditions',u[0][0]>0 and u[0][1]>0 and u[80][0]>0>u[80][1])
                p.put(i,'locks',arm,g,'action_change_minus_state_change',(u[80][1]-u[0][1]-u[80][0]+u[0][0])/1e6)
levels=[1,10,50,100,250,500,750,900,950,990,999]
def first(y):
 passed=y>0
 return np.where(passed.any(axis=-1),passed.argmax(axis=-1),5)
def summarize(rows):
 out={};tags=['0.75','0.90','0.95','0.99','0.999','no strict win through 0.999']
 for entry in ['both','original']:
    arms={};est={}
    for arm in ['bare','aligned','swapped']:
        data=sorted([r for r in rows if r['entry']==entry and r['listing']=='both' and r['arm']==arm],key=lambda x:int(x['i']))
        assert [int(r['i']) for r in data]==list(range(64))
        arms[arm]=np.array([[float(r[str(n)]) for n in levels] for r in data])
    x=2*np.log(np.array(levels)/(1000-np.array(levels)))
    for name,y in [('bare',arms['bare']),('mapped_mean',(arms['aligned']+arms['swapped'])/2),('mapping_half_difference',(arms['aligned']-arms['swapped'])/2)]:
        slope,intercept=np.polyfit(x,y.T,1)
        est[name]={k:base.intervals(dict(enumerate(v))) for k,v in [('slope',slope),('intercept',intercept)]}
        est[name]['mean_observed_gap']=dict(zip(map(str,levels),y.mean(0).tolist()))
    for name,y in [('against_aligned',-arms['aligned'][:,4::-1]),('against_swapped',arms['swapped'][:,6:])]:
        observed=y.mean(0);idx=int(first(observed))
        summary=dict(first_strict_win=tags[idx],previous_tested_strength=tags[idx-1] if idx else 'no weaker informative setting',correctly_oriented_mean=observed.tolist(),later_nonwins_after_first=int(sum(observed[idx:]<=0)),house_counts=dict(zip(tags,np.bincount(first(y),minlength=6).tolist())))
        for k,n in [('code_pairs',16),('object_pairs',64)]:
            hits=first(base.weights(n)@y.reshape(n,-1,5).mean(1))
            summary[k]=dict(resampled_counts=dict(zip(tags,np.bincount(hits,minlength=6).tolist())),percentile_interval=[tags[i] for i in np.quantile(hits,[.025,.975],method='nearest')])
        est[name]=summary
    out[entry]=est
 return out

def load_panel(key):
    rows=json.load(gzip.open(root/(key+'.json.gz')))
    rec=base.read(root/'receipts.json')[key]
    assert len(rows)==len({v['id'] for v in rows})==rec['rows']
    for r in rows:
        a,b=r['logprobs']
        assert abs(math.exp(a)+math.exp(b)-r['mass'])<1e-5
        assert r['candidate_ids']==rec['tokens']
    return rows

def main():
    for model in ['gemma','qwen']:
        data={}
        for r in load_panel('strength-'+model):
            a,b=r['logprobs']
            data[tuple(r[k] for k in ['i','arm','first','entry','cue','rule'])]=round(round(a,6)*1e6)-round(round(b,6)*1e6)
        assert len(data)==14080
        _,effects,curves=base.replay({'strength':data},model)
        base.dump(root/(model+'-effects.json'),effects)
        path=root/(model+'-curves.csv')
        base.csvout(path,curves)
        with path.open() as f:
            base.dump(root/(model+'-strength-summary.json'),summarize(list(csv.DictReader(f))))
        p=Panel()
        goals([(v,v) for v in load_panel('goals-'+model)],p)
        base.dump(root/(model+'-goals.json'),dict(complete=['goals'],selected=None,estimates=p.summarize()))
    pilot.main()

if __name__=='__main__':
    main()
