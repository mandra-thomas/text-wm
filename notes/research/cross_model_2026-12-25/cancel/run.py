"""Run from project root using .venv/bin/python -B path/to/run.py."""
import itertools,csv,json,hashlib,sys
from inputs import D, sources, x1, x2, pa, crafting, exp3, checked
from stats import *
def write(name,rows):
    if not rows:return
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        for row in rows:
            w.writerow({k:('' if isinstance(v,float) and np.isnan(v) else v) for k,v in row.items()})
def contrast(scores):
    if 'absent' in scores:
        if 'aligned_plus' in scores:
            return [(a,'absent') for a in scores if a!='absent']+[('aligned_plus','swapped_plus'),('swapped_plus','swapped'),('aligned_plus','aligned')]
        return [('aligned','absent'),('swapped','absent'),('aligned','swapped')]
    return [(a,b) for a,b in itertools.combinations(reversed(list(scores)),2)] if 'blind' in scores else [('aware','neutral'),('swapped','neutral'),('aware','swapped')]
def run(fns,prefix=''):
    rows=[];cut=[];sub=[];diff=[]
    for fn in fns:
        caches={}
        for key,scores,g,y,p,verbs,t in fn():
            study,history,model,rd,status=key
            assert len(g)==len(y)
            for a0,b0 in contrast(scores):
                if a0=='swapped' and b0=='aware': a0,b0=b0,a0
                if a0=='note' and b0=='aware': a0,b0=b0,a0
                a,b=scores[b0],scores[a0]
                k=dict(study=study,history=history,model=model,readout=rd,status=status,arm=a0,ref=b0)
                out,draws=summary(a,b,y,g,t,p)
                rows.append(k|out)
                if not status.startswith('not assessable'):
                    idx=study,history,rd,a0,b0
                    stash=caches.setdefault(idx,{})
                    for other,ds in stash.items():
                        row=k|dict(minus_model=other)
                        for field,u in ds.items():
                            v=draws[field]-u
                            use=v[1:][np.isfinite(v[1:])]
                            row[field]=float(v[0]);row[field+'_valid']=len(use)
                            if len(use):
                                row[field+'_lo'],row[field+'_hi']=np.quantile(use,[.025,.975])
                        diff.append(row)
                    stash[model]={j:draws[j] for j in ('Cscore','Cdecision','dauc','drank','net','turnover') if j in draws}
                for r in thresholds(a,b,y,[t-2,t-1,t-np.log(2),t,t+np.log(2),t+1,t+2,0.]):
                    cut.append(k|r)
                def subset(label,mask,ci=False):
                    if mask.any():
                        data,_=summary(a[mask],b[mask],y[mask],g[mask],t,boot=ci)
                        sub.append(k|dict(stratum=label)|data)
                if y.any() and not y.all():
                    subset('failure',~y,True)
                    subset('success',y,True)
                if verbs is not None and len(np.unique(verbs))>1:
                    for name in np.unique(verbs): subset('verb_'+str(name),verbs==name)
        print(fn.__name__,len(rows),'comparisons',flush=True)
        write(prefix+'results.csv',rows);write(prefix+'thresholds.csv',cut)
        write(prefix+'strata.csv',sub);write(prefix+'differences.csv',diff)
        (D/(prefix+'sources.json')).write_text(json.dumps(dict(inputs=sources,draws=N,seed=SEED,python=sys.version,numpy=np.__version__),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    assert __debug__
    run([x1,pa,x2,crafting,exp3])
