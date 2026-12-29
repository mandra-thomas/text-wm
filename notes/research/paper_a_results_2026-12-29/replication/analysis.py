"""Reconstruct all rankings from anonymous per-question scores. Requires NumPy."""
import json,gzip,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
arms=['bare','aligned','swapped']
laws=[18,10,2]
rng=np.random.default_rng(291264)
weights=rng.multinomial(16,[1/16]*16,size=10000)/16
def matrix(rows,method):
    x=np.full((64,3,3,2,2,2,2),np.nan)
    for i,arm,n,o,c,p,flip,y,no,logit,top in rows:
        pos=i,arms.index(arm),laws.index(n),'AB'.index(o),flip,'AB'.index(c),'sf'.index(p)
        assert np.isnan(x[pos]) and np.isfinite([y,no]).all()
        raw=round(round(y,6)*1e6)-round(round(no,6)*1e6)
        x[pos]={'primary':raw,'unrounded':y-no,'logit':logit}[method]
    assert np.isfinite(x[:,:,:,:,0]).all() and np.isnan(x[:,0,:,:,1]).all()
    if len(rows)==7680:assert np.isfinite(x[:,1:,:,:,1]).all()
    else:assert len(rows)==4608
    x[:,0,:,:,1]=x[:,0,:,:,0]
    return (x[...,0,0]-x[...,0,1]-x[...,1,0]+x[...,1,1])/2
def views(x):
    for d in (['original','flipped','both','entry_A','entry_B'] if np.isfinite(x).all() else ['original']):
        if d.startswith('entry'):
            idx=(np.arange(64)%4>=2).astype(int)^int(d.endswith('B'))
            y=np.stack([x[i,:,:,:,j] for i,j in enumerate(idx)])
        elif d=='both':y=x.mean(-1)
        else:y=x[...,int(d=='flipped')]
        for o in ['A','B','mean']:
            yield d+'/'+o,y.mean(-1) if o=='mean' else y[...,'AB'.index(o)]
def estimates(d,scale):
    vals={};counts={}
    for j,label in enumerate(arms):
        f,n,r=d[:,j].T;mid=(f+r)/2;resp=(f-r)/2
        joint=(f>0)&(r<0)
        assert np.array_equal(joint,resp>abs(mid))
        counts[label]=dict(favorable=int((f>0).sum()),reversed=int((r<0).sum()),joint=int(joint.sum()),ties=[int((v==0).sum()) for v in (f,n,r)])
        vals[label+'_joint']=joint*1.
        vals[label+'_accuracy']=((f>0)*1.+(r<0))/2
        for k,v in zip(['F','N','R','M','O','margin','asymmetry'],[f,n,r,mid,resp,resp-abs(mid),f+r-2*n]):
            vals[label+'_'+k]=v/scale
    a,b=d[:,1],d[:,2];k=(a-b)/(2*scale)
    vals.update(K_F=k[:,0],K_R=k[:,2],K0=k[:,1],K=(k[:,0]+k[:,2])/2,delta_O=vals['aligned_O']-vals['swapped_O'])
    vals['J']=vals['K']-vals['K0']
    for tag,j in [('F',[0]),('N',[1]),('R',[2]),('informative',[0,2])]:
        u,v=a[:,j],b[:,j]
        parts=[(u>0)&(v<0),(u<0)&(v>0),(u>0)&(v>0),(u<0)&(v<0),(u==0)|(v==0)]
        assert np.all(sum(t*1 for t in parts)==1)
        counts[tag]=dict(zip(['directed','reverse','positive_both','negative_both','tie_either'],[int(t.sum()) for t in parts]))
        vals['directed_'+tag]=parts[0].mean(1)
    agree=np.column_stack([a[:,0]>0,b[:,2]<0])
    conflict=np.column_stack([b[:,0]>0,a[:,2]<0])
    bare=np.column_stack([d[:,0,0]>0,d[:,0,2]<0])
    for name,x in [('agreement',agree),('conflict',conflict),('bare',bare)]:
        vals[name+'_accuracy']=x.mean(1)
        counts[name+'_correct']=int(x.sum())
    counts['conflict_wrong_after_bare_correct']=int((bare&~conflict).sum())
    counts['conflict_inverted_after_bare_correct']=int((bare&np.column_stack([b[:,0]<0,a[:,2]>0])).sum())
    counts['conflict_correct_after_bare_wrong']=int((~bare&conflict).sum())
    for lhs,rhs in [('agreement','conflict'),('bare','conflict'),('agreement','bare')]:
        vals[lhs+'_minus_'+rhs]=vals[lhs+'_accuracy']-vals[rhs+'_accuracy']
    for label in arms[1:]:
        vals[label+'_minus_bare_joint']=vals[label+'_joint']-vals['bare_joint']
    return counts,vals
def intervals(v):
    keys=list(v);x=np.stack(list(v.values()),axis=1)
    block=x.reshape(16,4,-1).mean(1);m=block.mean(0)
    ci=np.quantile(weights@block,[.025,.975],axis=0);omit=(block.sum(0)-block)/15
    return {key:dict(mean=float(m[j]),ci95=ci[:,j].tolist(),blocks=block[:,j].tolist(),omit_range=[float(omit[:,j].min()),float(omit[:,j].max())],positive=int((x[:,j]>0).sum()),ties=int((x[:,j]==0).sum()),houses=x[:,j].tolist()) for j,key in enumerate(keys)}
def analyze(rows):
    primary=dict(views(matrix(rows,'primary')))
    methods=['unrounded']+(['logit'] if all(r[-2] is not None for r in rows) else [])
    alternatives={name:dict(views(matrix(rows,name))) for name in methods}
    out={'n':len(rows),'views':{},'sensitivity':{},'coverage':{}}
    for arm in arms:
        sub=[r for r in rows if r[1]==arm and not r[6]]
        mass=np.array([np.exp(r[7])+np.exp(r[8]) for r in sub]);top=[r[10] for r in sub if r[10] is not None]
        out['coverage'][arm]=dict(n=len(sub),mean_mass=float(mass.mean()),mass_quantiles=np.quantile(mass,[0,.05,.5,.95,1]).tolist(),top_available=len(top),top_count=sum(top) if top else None)
    for key,d in primary.items():
        counts,v=estimates(d,1e6)
        if '/' in key and not key.startswith('original'):
            _,ref=estimates(primary['original/'+key.split('/')[1]],1e6)
            for tag in ('K','K0','J','directed_informative','conflict_accuracy','agreement_accuracy'):
                v[tag+'_minus_original']=v[tag]-ref[tag]
        out['views'][key]=dict(counts=counts,values=intervals(v))
        sens=out['sensitivity'][key]={}
        for method,alt in alternatives.items():
            e=alt[key];cnt,z=estimates(e,1)
            delta=e-d/1e6
            sens[method]=dict(counts=cnt,sign_changes_by_law=[int((np.sign(d[:,:,j])!=np.sign(e[:,:,j])).sum()) for j in range(3)],largest_gap_drift=float(abs(delta).max()),K_mean=float(z['K'].mean()),largest_K_drift=float(abs(z['K']-v['K']).max()),K_sign_changes=int((np.sign(z['K'])!=np.sign(v['K'])).sum()),margin_changes={t:int((np.sign(v[t+'_margin'])!=np.sign(z[t+'_margin'])).sum()) for t in arms})
    return out
if __name__=='__main__':
    base=json.loads(gzip.decompress((root/'original.json.gz').read_bytes()))
    for m,r in base.items():
        z=analyze(r);f=root/(m+'.json')
        if f.exists():assert json.loads(f.read_bytes())==z
        else:f.write_text(json.dumps(z,sort_keys=True,allow_nan=False,indent=1)+'\n')
        print(m,z['views']['original/mean']['values']['K']['mean'])
