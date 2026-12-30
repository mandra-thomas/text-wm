"""Validate all single-presentation FP32 cells against the prior order table and fill in agree/conflict."""
import csv,sys,json
from itertools import product
from collections import Counter
from replies import root,source,load,write
sys.path.insert(0,str(root.parent/'categorical'))
import analyze as previous
archive={(x['model'],x['form'],x['order'],x['method']):x for x in csv.DictReader((root.parent/'categorical/orders.csv').open())}
out=[]
def measure(model,form,order,kind,t,roster):
    l,d=order;counts=Counter()
    for h in roster:
        gaps={}
        for n in (18,2):
            for arm in ['bare','aligned','swapped']:
                a,b=[t[h,n,l,'none' if arm=='bare' else d,arm,c] for c in 'AB']
                x=gaps[arm,n]=a-b
                cond='bare' if arm=='bare' else 'agreement' if (n==18)==(arm=='aligned') else 'conflict'
                counts[cond+('_tie' if x==0 else '_correct' if (n-10)*x>0 else '_wrong')]+=1
            u,v=gaps['aligned',n],gaps['swapped',n]
            counts['directed']+=int(u>0>v);counts['reverse']+=int(v>0>u);counts['any_tie']+=int(u*v==0)
        for arm in ['bare','aligned','swapped']:counts[arm+'_joint']+=int(gaps[arm,18]>0>gaps[arm,2])
    fields='directed reverse any_tie bare_joint aligned_joint swapped_joint'.split()
    if form in previous.forms:
        old=archive[model,form,order,kind]
        assert all(counts[k]==int(old[k]) for k in fields)
    out.append(dict(model=model,form=form,order=order,method=kind,houses=len(roster),per_condition=2*len(roster),
             **{k:counts[k] for k in fields+[c+'_'+s for c in ['bare','agreement','conflict'] for s in ['correct','wrong','tie']]}))
for model in ['gemma','qwen']:
    scores,_=previous.load_case(model)
    for f,order,(method,i) in product(previous.forms,previous.orders,[('continuous',0),('categorical',3)]):
        assert all(x[3]==x[4] for x in scores[f].values())
        measure(model,f,order,method,{k:v[i] for k,v in scores[f].items()},range(64))
write('fp32',out);out=[]
for model in ['gemma','qwen']:
    records=load(source/(model+'-comparative.json.gz'))
    for mode in ('short','native','worked'):
        data=[r for r in records if r['mode']==mode]
        if not data:continue
        for kind in (['literal'] if mode=='worked' else ['continuous','literal']):
            t={}
            for r in data:
                _,_,h,a,n,l,d,c=r['id'].split('/')
                v=r['literal'] if kind=='literal' else previous.exact(r['lp'][0])-previous.exact(r['lp'][1])
                assert v is not None
                t[int(h),int(n),l,d,a,c]=v
            for order in previous.orders:measure(model,mode,order,kind,t,sorted({k[0] for k in t}))
write('response_orders',out)
