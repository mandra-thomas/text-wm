"""Measure numerical drift within the same physical device. No refitting or filtering."""
import numpy as np, json,gzip,sys
from pathlib import Path
import factorial_closure as fc
def compare(rows,data,m):
    out={}
    for kind in ('precision','exchange'):
        block=[r for r in rows if r['arm']==kind]
        if not block:continue
        fields={}
        for p in ['bf16','fp32']:
            rs=[r for r in block if r['precision']==p]
            if kind=='exchange':
                rs=[dict(r,entry='A',goal='explore',question='action',mapping=int(r['variant']=='swapped')) for r in rs]
                ids=sorted(set(r['i'] for r in rs))
                t=np.full((len(ids),2,2,3,2,2),np.nan)
                for r in rs:
                    k=ids.index(r['i']),'AB'.index(r['first']),r['mapping'],[18,10,2].index(r['rule']),'AB'.index(r['cue']),'sf'.index(r['pol'])
                    assert np.isnan(t[k])
                    t[k]=np.subtract(*data[r['id']]['logits'])
                assert np.isfinite(t).all()
                x=fc.gaps(t)
            else:
                ids,raw=fc.load(m,rs,{r['id']:data[r['id']] for r in rs})
                x=fc.gaps(raw[...,1])
            fields[p]=x
        a,b=fields.values()
        y=out[kind]=dict(ids=ids,orders={})
        for lab,n in [('ensemble',None),*zip(fc.slots if kind=='precision' else 'AB',range(a.shape[1]))]:
            d,e=[u.mean(1) if n is None else u[:,n] for u in (a,b)]
            z=y['orders'][lab]={}
            dr,er=d[...,[0,2]],e[...,[0,2]]
            z.update(n=dr.size,changed=int((np.sign(dr)!=np.sign(er)).sum()),ties_in=int(((dr!=0)&(er==0)).sum()),ties_out=int(((dr==0)&(er!=0)).sum()),flips=int((dr*er<0).sum()),random_changed=int((np.sign(d[...,1])!=np.sign(e[...,1])).sum()))
            def values(v):
                if kind=='precision':return fc.analyze(v)
                f,n,r=v.transpose(2,0,1)
                z={}
                for k,t in [('midpoint',(f+r)/2),('response',(f-r)/2),('margin',np.minimum(f,-r)),('joint',(np.minimum(f,-r)>0)*1.)]:
                    for j,name in enumerate(fc.maps):z[name+'/'+k]=t[:,j]
                    z[k+'_half_difference']=(t[:,0]-t[:,1])/2
                z['switch']=((f[:,0]>0)*(f[:,1]<0)*1.+(r[:,0]>0)*(r[:,1]<0))/2
                z['agree']=((f[:,0]>0)*1.+(r[:,1]<0))/2
                z['conflict']=((r[:,0]<0)*1.+(f[:,1]>0))/2
                return z
            v,w=values(d),values(e)
            z['gaps']=[d.tolist(),e.tolist()]
            z['contrasts']={k:dict(bf16=t.tolist(),fp32=w[k].tolist(),drift=(w[k]-t).tolist(),abs_drift_ge_abs_reference=int((abs(w[k]-t)>=abs(t)).sum()),sign_changes=int((np.sign(t)!=np.sign(w[k])).sum()),means=[float(t.mean()),float(w[k].mean())]) for k,t in v.items()}
    return out
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    for m in fc.models:
        rows,data=json.load(gzip.open(root/(m+'_precision.json.gz')))
        z=compare(rows,data,m)
        f=root/(m+'_drift.json')
        if f.exists():assert json.loads(f.read_bytes())==z
        else:f.write_text(json.dumps(z,sort_keys=True,allow_nan=False)+'\n')
        print(m,{k:(v['changed'],v['n'],v['ties_in'],v['ties_out'],v['flips']) for k,v in z['precision']['orders'].items()})
