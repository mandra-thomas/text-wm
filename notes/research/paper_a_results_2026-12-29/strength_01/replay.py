"""Replay paired forecasts. Requires Python 3 and NumPy, no inference."""
import csv, gzip, json, itertools, collections
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
q=np.array([750,900,950,990,999])
x=np.log(q/(1000-q))
conditions=['bare','agreement','conflict']
tables=collections.defaultdict(list)
weights=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)/16

def add(name,**v):
    tables[name].append(v)

def interval(z,prefix):
    b=z.reshape(16,-1).mean(1)
    lo,hi=np.quantile(weights@b,[.025,.975])
    loo=(b.sum()-b)/15
    return {prefix+k:v for k,v in dict(mean=b.mean(),low=lo,high=hi,omit_min=loo.min(),omit_max=loo.max(),
        blocks_negative=sum(b<0),blocks_positive=sum(b>0),blocks_zero=sum(b==0)).items()}

def half_unit(y):
    # Conservative half spacing of the BF16 bin at a recorded logit.
    return 2.**(np.frexp(abs(y))[1]-9) if y else 0.

def data(model):
    rows=json.load(gzip.open(root.parent/'ice_01'/('strength-'+model+'.json.gz')))
    assert len(rows)==14080
    lookup={}
    for r in rows:
        a,b=r['logprobs']
        u,v=r['logits']
        k=tuple(r[z] for z in ['i','first','entry','cue','arm','rule'])
        assert k not in lookup and abs((u-v)-(a-b))<.0002
        lookup[k]=np.array([a-b,u-v,(round(round(a,6)*1e6)-round(round(b,6)*1e6)),half_unit(u)+half_unit(v)])
    # One axis per house, better code, condition, statistical order, dictionary order, rate.
    t=np.empty((64,2,3,2,2,5,4))
    for i,j,m,l,e,h in np.ndindex(t.shape[:-1]):
        best='AB'[j];arm='bare' if not m else ('aligned' if (j==0)==(m==1) else 'swapped')
        order='AB'[e] if m else 'none'
        rate=q[h] if not j else 1000-q[h]
        def fetch(c):return lookup[i,'AB'[l],order,c,arm,rate]
        u,v=fetch(best),fetch('AB'[1-j])
        z=u-v;z[3]=u[3]+v[3];t[i,j,m,l,e,h]=z
    # Bare is broadcast only to form a matched contrast, never counted twice.
    assert np.array_equal(t[:,:,0,:,0],t[:,:,0,:,1])
    return t

def panels(model,t):
    pooled=t.mean((3,4))
    for l,e in [('both','both'),*itertools.product('AB','AB')]:
        mixed=l=='both'
        z=pooled if mixed else t[:,:,:,'AB'.index(l),'AB'.index(e)]
        for m,c in enumerate(conditions):
            meta=dict(model=model,condition=c,listing=l,dictionary=e if m else 'none')
            g=z[:,:,m,:,0];correct=(g>0).astype(int)
            bare=z[:,:,0,:,0];bc=(bare>0).astype(int)
            for h,rate in enumerate(q):
                if not m and e=='B':continue
                y=g[:,:,h];r=z[:,:,m,h]
                add('curves',**meta,rate=rate,n=y.size,positive=sum((y>0).flat),ties=sum((y==0).flat),
                    both_directions=int((y>0).all(1).sum()),both_bare=int((bare[:,:,h]>0).all(1).sum()),
                    **interval(y,'gap_'),**interval((y>0),'accuracy_'))
                for label,a,tol in [('raw',r[:,:,0],0),('raw_1e-6',r[:,:,0],1e-6),('raw_0.01',r[:,:,0],.01),
                                    ('published',r[:,:,2],0),('logits',r[:,:,1],0),('bf16_bin',r[:,:,1],r[:,:,3])]:
                    pos=a>tol;neg=a< -np.asarray(tol)
                    add('resolution',**meta,rate=rate,method=label,positive=pos.sum(),negative=neg.sum(),
                        tied_or_indeterminate=(~(pos|neg)).sum(),different_from_raw=((pos.astype(int)-neg.astype(int))!=np.sign(y)).sum())
                if h==0:continue
                dc=correct[:,:,h]-correct[:,:,h-1];dg=y-g[:,:,h-1];db=bc[:,:,h]-bc[:,:,h-1]
                stable=(bc[:,:,h]&bc[:,:,h-1]).all(axis=1)
                add('changes',**meta,lower=q[h-1],upper=rate,n=dc.size,lost=(dc<0).sum(),gained=(dc>0).sum(),
                    stayed_correct=(correct[:,:,h]&correct[:,:,h-1]).sum(),stable_bare_houses=stable.sum(),
                    stable_low=correct[stable,:,h-1].sum(),stable_high=correct[stable,:,h].sum(),
                    **interval(dc,'accuracy_'),**interval(dg,'gap_'),**interval(dc-db,'relative_bare_'),
                    **interval(dg-np.diff(bare,axis=-1)[:,:,h-1],'relative_gap_'))
                if mixed:
                    for b in range(16):
                        sl=slice(4*b,4*b+4)
                        add('blocks',**meta,lower=q[h-1],upper=rate,block=b,correct_low=correct[sl,:,h-1].sum(),
                            correct_high=correct[sl,:,h].sum(),gap_change=dg[sl].mean(),net_minus_bare=(dc-db)[sl].sum())
            if not m and e=='B':continue
            for what,y in [('gap',g),('correct',correct)]:
                dif=np.diff(y,axis=-1);falls=(dif<0).any(-1);both=falls&(dif>0).any(-1)
                add('prevalence',**meta,measure=what,declining_pairs=falls.sum(),nonmonotonic_pairs=both.sum(),
                    houses_any_decline=falls.any(1).sum(),houses_rise_and_fall=both.any(1).sum(),
                    adjacent_declines=(dif<0).sum(),opportunities=dif.size)
    for i,j,m in np.ndindex((64,2,3)):
        row=pooled[i,j,m,:,0]
        add('scenario',model=model,house=i,block=i//4,better='AB'[j],condition=conditions[m],
            **{'gap_'+str(h):y for h,y in zip(q,row)})
    for h,rate in enumerate(q):
        for m,c in enumerate(conditions):
            for first in (True,False):
                cells=np.stack([t[:,j,m,j if first else 1-j,:,h,0].mean(1) for j in range(2)],axis=1)
                add('position',model=model,rate=rate,condition=c,better_listed_first=first,correct=(cells>0).sum(),ties=(cells==0).sum(),mean_gap=cells.mean())
    return pooled[...,0].reshape(128,3,5)

def isotonic(y):
    groups=[]
    for u in y:
        groups.append([u,1])
        while len(groups)>1 and groups[-2][0]/groups[-2][1]>groups[-1][0]/groups[-1][1]:
            v,n=groups.pop();groups[-1][0]+=v;groups[-1][1]+=n
    return np.array([v/n for v,n in groups for _ in range(n)])

def compare(model,y):
    # Balanced observations. Demeaning within house and direction estimates the common slope.
    for split in ['block','strength']:
        pred={name:np.full_like(y,np.nan) for name in ['linear','isotonic','flexible']}
        for k in range(16 if split=='block' else 5):
            train=np.arange(128)//8!=k if split=='block' else np.ones(128,bool)
            levels=np.arange(5)!=k if split=='strength' else np.ones(5,bool)
            w=y[train][:,:,levels];mean=w.mean((1,2))[:,None,None]
            target=np.ix_(~train if split=='block' else train,np.arange(3),levels if split=='block' else ~levels)
            intercept=mean.mean() if split=='block' else mean
            z=w-mean;dx=x[levels]-x[levels].mean();slope=max(0.,z.mean((0,1))@dx/(dx@dx))
            effect=(z[:,1].mean()-z[:,2].mean())/2
            new=x[levels] if split=='block' else x[~levels]
            pred['linear'][target]=intercept+slope*(new-x[levels].mean())+np.array([0,1,-1])[:,None]*effect
            for name in ['isotonic','flexible']:
                lines=[np.interp(new,x[levels],isotonic(v) if name=='isotonic' else v) for v in z.mean(0)]
                pred[name][target]=intercept+np.array(lines)
        for name,p in pred.items():
            assert np.isfinite(p).all()
            for m,c in enumerate(conditions+['all']):
                s=slice(m,m+1) if m<3 else slice(None)
                for h,rate in [(-1,'all'),*enumerate(q)]:
                    l=slice(h,h+1) if h>=0 else slice(None)
                    a,b=p[:,s,l],y[:,s,l]
                    add('prediction',model=model,holdout=split,method=name,condition=c,per_thousand=rate,n=a.size,
                        rmse=np.sqrt(np.mean((a-b)**2)),mae=np.mean(abs(a-b)),positive_class_match=np.mean((a>0)==(b>0)),
                        predicted_mean=a.mean(),observed_mean=b.mean())

if __name__=='__main__':
    for model in ['gemma','qwen']:
        compare(model,panels(model,data(model)))
    for name,rows in tables.items():
        with (root/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
