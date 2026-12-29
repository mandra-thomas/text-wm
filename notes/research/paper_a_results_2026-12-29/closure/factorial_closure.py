"""Recompute the house contrasts. Run from any directory with Python 3 and NumPy."""
import gzip,json,itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
models={'gemma':(10784,3771),'qwen':(9175,2665)}
slots=['AA','AB','BA','BB']
tasks=['explore','retrieve']
questions=['state','action']
maps=['aligned','swapped']
def load(m,rows,data,raw=False):
    ids=sorted({r['i'] for r in rows})
    x=np.full((len(ids),4,2,2,2,3,2,2,5),np.nan)
    assert len(rows)==len(data)==x[...,0].size and set(data)=={r['id'] for r in rows}
    for r in rows:
        v=data[r['id']]
        y,n=v['logprobs']
        a,b=v['logits']
        assert abs(np.exp(y)+np.exp(n)-v['mass'])<1e-5 and abs(y-n-a+b)<1e-4
        ix=ids.index(r['i']),slots.index(r['first']+r['entry']),r['mapping'],tasks.index(r['goal']),questions.index(r['question']),[18,10,2].index(r['rule']),'AB'.index(r['cue']),'sf'.index(r['pol'])
        assert np.isnan(x[ix][0])
        s=(round(round(y,6)*1e6)-round(round(n,6)*1e6))
        x[ix]=[s,a-b,y-n,v['mass'],int(v['top'] in models[m])]
    assert np.isfinite(x).all()
    return ids,x
def gaps(t):
    return (t[...,0,0]-t[...,0,1]-t[...,1,0]+t[...,1,1])/2
def interaction(d):
    b=(d[:,0]-d[:,1])/2
    g=b[:,1]-b[:,0]
    return g[:,1]-g[:,0]
def analyze(d,scale=1):
    f,n,r=d.transpose(4,0,1,2,3)
    midpoint=(f+r)/2
    response=(f-r)/2
    margin=response-abs(midpoint)
    rank=(margin>0).astype(float)
    assert np.array_equal(rank.astype(bool),(f>0)&(r<0))
    j=interaction(d)/scale
    info=(j[:,0]+j[:,2])/2
    loss=(rank[:,:,0]-rank[:,:,1]).mean(axis=1)
    values=dict(forward=j[:,0],reverse=j[:,2],informative=info,random=j[:,1],extra=info-j[:,1],direction=(j[:,0]-j[:,2])/2,
            pickup_loss=loss[:,1],presence_loss=loss[:,0],excess_loss=loss[:,1]-loss[:,0])
    for g,q in itertools.product(range(2),repeat=2):
        key=tasks[g]+'/'+questions[q]+'/'
        for name,val in [('midpoint',midpoint),('response',response),('margin',margin),('joint',rank),('favorable',f),('reversed',r)]:
            v=val[:,:,g,q]/(1 if name=='joint' else scale)
            for m in range(2):values[key+maps[m]+'/'+name]=v[:,m]
            if name in ('response','midpoint','margin'):
                values[key+name+'_half_difference']=(v[:,0]-v[:,1])/2
                values[key+name+'_average']=v.mean(axis=1)
        f0,f1=f[:,:,g,q].T
        r0,r1=r[:,:,g,q].T
        values[key+'agree']=((f0>0)*1.+(r1<0))/2
        values[key+'conflict']=((f1>0)*1.+(r0<0))/2
        values[key+'penalty']=values[key+'agree']-values[key+'conflict']
        values[key+'switch']=((f0>0)*(f1<0)*1.+(r0>0)*(r1<0))/2
    for q in questions:
        for tag in ['midpoint_half_difference','response_half_difference','response_average','margin_average','penalty']:
            values['change/'+q+'/'+tag]=values['retrieve/'+q+'/'+tag]-values['explore/'+q+'/'+tag]
    return values
def summarize(vals,weights):
    mat=np.stack(list(vals.values()),axis=1)
    lo,hi=np.quantile(weights@mat/len(mat),[.025,.975],axis=0)
    return {k:dict(mean=float(v.mean()),ci95=[lo[j],hi[j]],positive=int((v>0).sum()),negative=int((v<0).sum()),tie=int((v==0).sum()),houses=v.tolist()) for j,(k,v) in enumerate(vals.items())}
def run(m,base):
    rows,data=json.load(gzip.open(base/m/'scores.json.gz'))
    ids,x=load(m,rows,data)
    assert ids==list(range(32))
    rng=np.random.default_rng(291227)
    w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=10000)
    s,logit,unrounded,mass,top=np.moveaxis(x,-1,0)
    out={'house_ids':ids,'coverage':{},'orders':{},'sensitivity':{}}
    for g,q in itertools.product(range(2),repeat=2):
        sub=mass[:,:,:,g,q]
        hit=top[:,:,:,g,q]
        out['coverage'][tasks[g]+'/'+questions[q]]=dict(n=sub.size,top_candidate=int(hit.sum()),mean=float(sub.mean()),quantiles=np.quantile(sub,[0,.05,.25,.5,.75,.95,1]).tolist(),ge_90=int((sub>=.9).sum()),ge_99=int((sub>=.99).sum()))
    for label,idx in [('ensemble',range(4)),*[(k,[j]) for j,k in enumerate(slots)],('A*',[0,1]),('B*',[2,3]),('*A',[0,2]),('*B',[1,3])]:
        d=gaps(s[:,idx]).mean(1)
        result=analyze(d,1e6)
        out['orders'][label]=summarize(result,w)
        variants={'direct_logits':gaps(logit),'unrounded':gaps(unrounded),'positive':s[...,0,0]-s[...,1,0],'complement':s[...,1,1]-s[...,0,1]}
        alt=out['sensitivity'][label]={}
        for name,a in variants.items():
            y=a[:,idx].mean(1)
            v=analyze(y,1e6 if name in ['positive','complement'] else 1)
            alt[name]=dict(sign_changes=int(np.count_nonzero(np.sign(y)!=np.sign(d))),**{k:dict(mean=float(v[k].mean()),positive=int((v[k]>0).sum())) for k in ['informative','random','excess_loss','extra']})
        for threshold in [.9,.99]:
            meanmass=mass[:,idx].mean(axis=tuple(range(1,8)))
            minmass=mass[:,idx].min(axis=tuple(range(1,8)))
            for k,v in [('mean',meanmass),('minimum',minmass)]:
                sel=v>=threshold
                alt[k+str(threshold)]=dict(n=int(sel.sum()),ids=np.flatnonzero(sel).tolist(),**{tag:float(result[tag][sel].mean()) if sel.any() else None for tag in ['informative','random','excess_loss']})
    return out
if __name__=='__main__':
    for m in models:
        out=run(m,root.parent/'factorial')
        p=root/(m+'.json')
        if p.exists():assert json.loads(p.read_bytes())==out
        else:p.write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=1)+'\n')
        print(m,{k:out['orders']['ensemble'][k]['mean'] for k in ('informative','random','extra','direction','excess_loss')})
