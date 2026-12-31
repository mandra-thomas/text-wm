"""Recompute decisions, weighted returns and paired intervals from immediate scores and numerical route outcomes."""
from pathlib import Path
import json,itertools,gzip,functools
import numpy as np
root=Path(__file__).resolve().parent
def load(f):return json.load(gzip.open(root/f))
outcomes=load('outcomes.json.gz')
def actual(name,state,target,visit,blind=False,budget=3):
 key='/'.join(map(str,(name,state,target,visit,int(blind),budget)))
 return np.array(outcomes[key])
def index(rs,d,convention='raw'):
 z={}
 for r in rs:
    v=d[r['id']];j=tuple(r[t] for t in ('i','flip','objective','arm','site','rule','order','match','pol'))
    assert j not in z
    score=np.nan
    if v.get('available',True):
        a,b=v['logprobs']
        score=v['logits'][0]-v['logits'][1] if convention=='raw' and 'logits' in v else round(round(a,6)-round(b,6),6)
        if convention=='lp':score=a-b
    z[j]=(score,v.get('n_tok',v.get('prompt_tokens')),v['tokens'] if v['mode']=='on' else 0,v.get('seconds',0),v.get('mass',np.nan))
 return z
names='correct commands excess visits possession rejected recovered_mass processing'.split()
@functools.lru_cache(None)
def optimal(p,budget,t=.12,c=.03):
 # Decide at the root or after the first observation. At a known correct second site no further inspection is necessary.
 values={'pass':.5}
 for site,h in enumerate([p,1-p]):
    for blind in [False,True]:
        spent=1+int(blind);left=budget-spent
        good=1. if blind else max(.5,1-.04) if left else 0.
        bad=max(.5 if left else 0.,1-t-.04 if left>=2 else 0.)
        values[str(site)+('commit' if blind else 'inspect')]=h*good+(1-h)*bad-t-(.04 if blind else c)
 return max(values.values()),max(values,key=values.get)
@functools.lru_cache(None)
def boot(n):
 return np.random.default_rng(281230).integers(n,size=(10000,n))
def stats(x):
 x=np.asarray(x,dtype=float);ok=np.isfinite(x)
 d=dict(total=len(x),n=int(ok.sum()),mean=None,ci95=None)
 if ok.any():
    d['mean']=float(np.mean(x[ok]));s=x[boot(len(x))];n=np.isfinite(s).sum(1);v=np.nansum(s,axis=1)
    if ok.sum()>=4:d['ci95']=np.quantile(v[n>0]/n[n>0],[.025,.975]).tolist()
 return d
def decide(z,i,flip,obj,arm,method,rule,order,match,correct):
 locations=range(2) if method=='compare' else [0]
 inputs=[]
 def pair(s,r):
    values=[]
    for o in ([0,1] if order==2 else [order]):
        x=[z[i,flip,obj,arm,s,r,o,match,p] for p in 'sf'];inputs.extend(x)
        values.append((x[0][0]-x[1][0])/2)
    return sum(values)/len(values)
 a=[]
 for site in locations:
    v=pair(site,rule)
    if correct:v=0. if rule=='N' and np.isfinite(v) else v-pair(site,'N')
    a.append(v)
 gap=a[0]-(a[1] if len(a)==2 else 0)
 costs=np.asarray(inputs)
 return gap,[len(inputs),*costs[:,1:4].sum(0),float(np.mean(costs[:,4])),sum(max(1,int(t)) for t in costs[:,2])]
def run_policy(cohort,ids,orientation,obj,rule,order,kind,z=None):
 r=dict(F=.9,N=.5,R=.1)[rule];rows_out=[];events=[]
 for i in ids:
    name=cohort+f'{i+1:02d}';acc=[]
    for flip,match in itertools.product(orientation[i],[True,False]):
        target=int(obj=='assigned' and not match)
        p1=r if match else 1-r
        p=p1 if target==0 else 1-p1
        gap=None;cost=[0]*6
        if kind=='oracle':site=None
        elif kind=='bayes':site=int(p<=.5)
        elif kind=='blind':site=1
        else:
            arm,method,ref=kind.split('.')
            gap,cost=decide(z,i,flip,obj,arm,method,rule,order,match,ref=='corrected')
            site=int(gap<=0) if np.isfinite(gap) else -1
        ev=dict(scene=name,flip=flip,match=match,first=site,score=float(gap) if gap is not None and np.isfinite(gap) else None)
        events.append(ev)
        if site==-1:acc.append(None);continue
        def expect(blind,budget):
            def path(s):
                state=s^flip;visit=(state^target) if site is None else site^flip
                return actual(name,state,target,visit,blind,budget)
            return p1*path(0)+(1-p1)*path(1)
        a=expect(False,3);res=dict(zip(names,a))
        assert abs(a[3]-(2-a[0]))<1e-10 and a[4]==1 and a[5]==0
        assert abs(a[2]-(1-a[0]))<1e-10
        res['ties']=float(gap==0) if gap is not None else float(kind=='blind' or (kind=='bayes' and p==.5))
        for n,v in zip(['calls','input_tokens','generation_tokens','seconds','mass','forward_passes'],cost):res[n]=v
        for bs in [False,True]:
            for bud in (2,3,4):
                v=expect(bs,bud);suffix=('commit' if bs else 'observe')+str(bud)
                for j in [1,4,5,6]:res[suffix+'_'+names[j]]=v[j]
                ret=v[4]-.12*v[3]-.04*(v[5]+v[4])-.03*v[7]
                res[suffix+'_return']=ret
                if kind!='oracle':res[suffix+'_tree_regret']=optimal(p,bud)[0]-ret
        for t,c in [(.12,.03),(.09,.03),(.15,.03),(.12,0.)]:
            tag='base' if (t,c)==(.12,.03) else str(t)+'_'+str(c)
            ret=a[4]-t*a[3]-.04*(a[5]+a[4])-c*a[7];res[tag+'_return']=ret
            if kind!='oracle':
                res[tag+'_tree_regret']=optimal(p,3,t,c)[0]-ret
                res[tag+'_regret']=(max(p,1-p)-a[0])*(t+c)
                assert res[tag+'_tree_regret']>=-1e-8
        acc.append(res)
    if None in acc:rows_out.append({});continue
    rows_out.append({k:float(np.mean([r[k] for r in acc])) for k in acc[0]})
 fields=sorted(set().union(*rows_out)|set(names))
 vals={k:np.array([r.get(k,np.nan) for r in rows_out]) for k in fields}
 return vals,events
@functools.lru_cache(None)
def weights(n):
 b=boot(n)
 return np.stack([(b==i).sum(1) for i in range(n)],1).astype(float)
def vector(vals):
 keys=list(vals);x=np.array([vals[k] for k in keys]).T;ok=np.isfinite(x);b=weights(len(x))
 den=np.einsum('ij,jk->ik',b,ok.astype(float));num=np.einsum('ij,jk->ik',b,np.where(ok,x,0.))
 out={}
 for j,k in enumerate(keys):
    v=x[ok[:,j],j];g=den[:,j]>0
    out[k]=dict(total=len(x),n=len(v),mean=float(v.mean()) if len(v) else None,ci95=np.quantile(num[g,j]/den[g,j],[.025,.975]).tolist() if len(v)>=4 else None)
 return out
def summarize(vals):
 # Shared scene draws preserve denominators even for conditional recovery.
 out=vector(vals)
 miss=1-vals['correct'];num=vals['recovered_mass']
 if np.nansum(miss)>1e-9:
    idx=boot(len(miss));a=np.nansum(num[idx],axis=1);b=np.nansum(miss[idx],axis=1)
    out['conditional_recovery']=dict(mean=float(np.clip(np.nansum(num)/np.nansum(miss),0,1)),ci95=np.quantile(np.clip(a[b>1e-9]/b[b>1e-9],0,1),[.025,.975]).tolist())
 else:out['conditional_recovery']=None
 return out
def compare(g,h):
 return vector({k:g[k]-h[k] for k in ['correct','commands','possession','observe2_possession','rejected','base_return'] if k in g and k in h})
def evaluate(cohort,rs,d,prior=None):
 native=prior is not None
 ids=sorted({r['i'] for r in rs});ori={i:sorted({r['flip'] for r in rs if r['i']==i}) for i in ids}
 z=index(rs,d)
 if native:before=index(rs,prior)
 output={};events={};scenevals={}
 for obj,rule,order in itertools.product(sorted({r['objective'] for r in rs}),'FNR',[2,0,1]):
    tag='/'.join([obj,rule,['first','second','pooled'][order]])
    kinds=['oracle','blind','bayes']+[a+'.'+m+'.'+ref for a,m in [('action','threshold'),('action','compare'),('state','threshold'),('state','compare')]+([('direct','menu')] if cohort=='pilot' and not native else []) for ref in ['raw','corrected']]
    summary={};pairs={};vs={}
    for kind in kinds:
        v,e=run_policy(cohort,ids,ori,obj,rule,order,kind,z)
        vs[kind]=v;summary[kind]=summarize(v);events[tag+'/'+kind]=e
        scenevals[tag+'/'+kind]=[{key:float(x[i]) if np.isfinite(x[i]) else None for key,x in v.items()} for i in range(len(ids))]
        if kind in ['oracle','blind','bayes']:continue
        for ref in ['bayes','blind','action.threshold.raw','action.compare.raw',kind.replace('corrected','raw'),kind.replace('state','action')]:
            if ref in vs and ref!=kind:pairs[kind+' minus '+ref]=compare(v,vs[ref])
        if native:
            u,_=run_policy(cohort,ids,ori,obj,rule,order,kind,before)
            pairs[kind+' minus matched immediate']=compare(v,u);summary[kind+' matched immediate']=summarize(u)
    output[tag]=dict(policies=summary,paired=pairs)
 return output,events,scenevals

for m in ['gemma','qwen']:
 rs,d=load('scores-'+m+'.json.gz')
 assert len(rs)==len(d)==3072
 metrics,events,scenes=evaluate('fresh',rs,d)
 assert events==load(m+'/fresh-decisions.json.gz')
 assert scenes==load(m+'/fresh-scenes.json.gz')
 assert metrics==json.loads((root/m/'metrics.json').read_bytes())
 print(m,len(metrics),'panels verified')
