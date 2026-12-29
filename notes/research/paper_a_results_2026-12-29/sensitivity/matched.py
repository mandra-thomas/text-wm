"""Paired complete contrasts only. Discrete votes are used only for strict signs and ties."""
from pathlib import Path
import json,gzip,collections,math
from itertools import product
import numpy as np
root=Path(__file__).resolve().parent
def describe(x):
    return dict(n=len(x),mean=float(np.mean(x)),quantiles=np.quantile(x,[0,.25,.5,.75,1]).tolist(),values=x) if x else dict(n=0)
def compare(pairs):
    out=collections.Counter()
    for a,b in pairs:
        out['planned']+=1
        if a is None or b is None:out['unresolved']+=1;continue
        out['resolved']+=1
        out['correct_before' if a else 'incorrect_before']+=1
        out['kept_correct' if a and b else 'kept_incorrect' if not a and not b else 'recovered' if b else 'lost']+=1
    for k,den in [('recovered','incorrect_before'),('lost','correct_before')]:
        out[k+'_fraction']=out[k]/out[den] if out[den] else None
    out['unchanged_fraction']=(out['kept_correct']+out['kept_incorrect'])/out['resolved'] if out['resolved'] else None
    return dict(out)
def signed(v,kind):
    if v is None:return None
    if kind=='literal':return {'Yes':1,'No':-1,'':None}[v['answer']]
    if 'lp' not in v:return None
    y,n=v['lp']
    return round(round(y,6)*1e6)-round(round(n,6)*1e6)
def pairs(rows,kind):
    table={}
    for t in rows:
        i,r,b,g,q,a,e,c,s=t['id'].split('/')
        key=(i,a+e,g,q,int(b),int(r),c,s)
        assert key not in table
        table[key]=signed(t['immediate' if kind=='immediate' else 'native'],kind)
    gap={};constant={};joint={};switch={};kvals={};metrics={}
    for base in sorted({k[:4] for k in table}):
        for m,r in product([0,1],[18,2,10]):
            k=base+(m,r)
            v=[table[k+(c,p)] for c in 'AB' for p in 'sf']
            gap[k]=None if None in v else (v[0]-v[1]-v[2]+v[3])/(2 if kind=='literal' else 2e6)
            constant[k]=None if None in v else len(set(v))==1
        for m in [0,1]:
            k=base+(m,);f,b=gap[k+(18,)],gap[k+(2,)]
            joint[k]=None if f is None or b is None else f>0>b
            if joint[k] is not None and kind!='literal':
                mid=(f+b)/2;o=(f-b)/2;h=o-abs(mid)
                assert (h>0)==joint[k]
                metrics[k]=dict(M=mid,O=o,abs_M=abs(mid),H=h)
        for r in [18,2,10]:
            x,y=[gap[base+(m,r)] for m in [0,1]]
            switch[base+(r,)]=('unresolved' if x is None or y is None else 'tie' if x*y==0 else
                'directed' if x>0>y else 'reverse' if y>0>x else 'stable_correct' if r!=10 and (x>0)==(r==18)
                else 'stable_wrong' if r!=10 else 'stable')
        if all(base+(m,) in metrics for m in [0,1]):
            u,v=[metrics[base+(m,)] for m in [0,1]]
            kvals[base]=dict(K=(u['M']-v['M'])/2,O=(u['O']+v['O'])/2)
    return gap,joint,switch,metrics,kvals,constant
def counts(items):
    v=list(items)
    return dict(planned=len(v),resolved=sum(x is not None for x in v),correct=v.count(True),incorrect=v.count(False),unresolved=v.count(None))
def measure(rows,kind):
    gap,joint,sw,mt,kv,const=pairs(rows,kind)
    correct={k:(None if x is None else (x>0 if k[-1]==18 else x<0)) for k,x in gap.items() if k[-1]!=10}
    out=dict(joint=counts(joint.values()),switches=dict(collections.Counter(z for k,z in sw.items() if k[-1]!=10)),
        random_switches=dict(collections.Counter(z for k,z in sw.items() if k[-1]==10)))
    for name,select in [('favorable',lambda m,r:r==18),('reversed',lambda m,r:r==2),('agree',lambda m,r:(m==0)==(r==18)),('conflict',lambda m,r:(m==1)==(r==18))]:
        keys=[k for k in correct if select(*k[-2:])]
        out[name]=counts(correct[k] for k in keys)
        out[name]['ties']=sum(gap[k]==0 for k in keys)
        if kind=='literal':out[name]['constant_four']=sum(const[k] is True for k in keys)
    if kind=='literal':
        sessions=collections.defaultdict(list)
        for t in rows:
            i,r,b,g,q,a,e,c,s=t['id'].split('/')
            if r!='10':sessions[i,a,e,g,q].append(signed(t['native'],kind))
        fully=[v for v in sessions.values() if None not in v]
        out['constant_sessions']=dict(evaluable=len(fully),constant=sum(len(set(v))==1 for v in fully))
    if kind!='literal':
        out['distributions']={z:describe([u[z] for u in mt.values()]) for z in ['M','O','H','abs_M']}
        out['distributions']['K']=describe([u['K'] for u in kv.values()])
    return out,(correct,joint,sw,mt,kv)
def contrast(a,b):
    join=lambda x,y:((x[k],y[k]) for k in x)
    out=dict(rule=compare(join(a[0],b[0])),joint=compare(join(a[1],b[1])))
    out['matched_rule']={}
    for name,select in [('favorable',lambda m,r:r==18),('reversed',lambda m,r:r==2),('agree',lambda m,r:(m==0)==(r==18)),('conflict',lambda m,r:(m==1)==(r==18))]:
        out['matched_rule'][name]=compare((a[0][k],b[0][k]) for k in a[0] if select(*k[-2:]))
    out['transitions']=dict(collections.Counter(x+' to '+b[2][k] for k,x in a[2].items() if k[-1]!=10))
    out['switch_outcomes']=dict(collections.Counter(b[2][k] for k,x in a[2].items() if x in ['directed','reverse'] and k[-1]!=10))
    for i,fields in [(3,['O','abs_M','H']),(4,['K'])]:
        keys=sorted(a[i].keys()&b[i].keys())
        for f in fields:
            u=[a[i][k][f] for k in keys];v=[b[i][k][f] for k in keys]
            out[f]=dict(before=describe(u),after=describe(v),change=describe([y-x for x,y in zip(u,v)]))
        if i==4 and keys:
            for t,idx in [('before',a),('after',b)]:
                K=sum(idx[i][k]['K'] for k in keys)/len(keys);O=sum(idx[i][k]['O'] for k in keys)/len(keys)
                out[t+'_scale']=dict(K=K,O=O,ratio=K/O if O else None,bounded=K/(abs(K)+abs(O)) if K or O else None)
    for h,o,m in zip(*[out[f]['change'].get('values',[]) for f in ['H','O','abs_M']]):
        assert abs(h-o+m)<1e-10
    return out
def report(rows):
    v=[r['native'] for r in rows if r['native'] is not None]
    coverage=dict(planned=len(rows),saved=len(v),missing=len(rows)-len(v),valid=sum('lp' in x for x in v),
        unavailable=sum('lp' not in x for x in v),truncated=sum(x['truncated'] for x in v),
        malformed_terminated=sum(not x['truncated'] and not x['answer'] for x in v),
        literal=sum(bool(x['answer']) for x in v),outside=sum(x.get('outside',False) for x in v),
        visible_over_100_chars=sum((x['visible_chars'] or 0)>100 for x in v),answers=dict(collections.Counter(x['answer'] or 'unresolved' for x in v)))
    valid=[r for r in rows if 'lp' in (r['native'] or {})]
    for tag in ['immediate','native']:
        z=[r[tag]['mass'] for r in valid]
        coverage[tag+'_mass']=dict(n=len(z),mean=float(np.mean(z)) if z else None,median=float(np.median(z)) if z else None)
    coverage['immediate_outside_on_paired']=sum(t['immediate']['outside'] for t in valid)
    coverage['immediate_mass_planned']=float(np.mean([t['immediate']['mass'] for t in rows]))
    out=dict(coverage=coverage);raw={}
    for kind in ['immediate','native','literal']:out[kind],raw[kind]=measure(rows,kind)
    out['change']=contrast(raw['immediate'],raw['native'])
    lit=contrast(raw['immediate'],raw['literal'])
    out['score_to_literal']={k:lit[k] for k in ['rule','joint','matched_rule','transitions','switch_outcomes']}
    return out
def main(m):
    rows=json.load(gzip.open(root/(m+'.json.gz')))
    assert len(rows)==len({x['id'] for x in rows})==768
    out={}
    for b in ['all','U','V','W','X']:
        rs=[r for r in rows if b=='all' or r['block']==b]
        out[b]={'pooled':report(rs)}
        for g,q in product(['explore','retrieve'],['action','state']):
            out[b][g+'_'+q]=report([r for r in rs if r['id'].split('/')[3:5]==[g,q]])
    return out
if __name__=='__main__':
    out={m:main(m) for m in ('gemma','qwen') if (root/(m+'.json.gz')).exists()}
    (root/'matched.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
