"""Rule-specific mapping contrasts, retaining each house and display."""
from pathlib import Path
import csv,sys,json,numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'sensitivity'))
import scale
ref=json.loads((p.parent/'sensitivity/scale.json').read_text())
draw=np.random.default_rng(291229).integers(32,size=(20000,32))
frozen=np.random.default_rng(281229).choice(list(range(32)),(10000,32))
out=[];raw=[]
def summarize(z):
    return [float(z.mean()),*np.quantile(z[draw].mean(axis=1),[.025,.975]).tolist()]
for model in ('gemma','qwen'):
    d=scale.load(p.parent,model)
    for display,u in zip(['ensemble']+scale.orders,[d.mean(1)]+list(d.transpose(1,0,2,3,4))):
        k,om,z,j=scale.components(u)
        b=(u[:,:,0,:]-u[:,:,1,:])/4e6
        assert np.allclose((b[:,:,0]+b[:,:,2])/2,k) and np.allclose(b[:,:,1],z)
        f,n,r=[scale.diff(x) for x in b.transpose(2,0,1)]
        vals=dict(favorable=f,random=n,reversed=r,informative=(f+r)/2,extra=(f+r)/2-n,O_mapping=(f-r)/2)
        assert np.allclose(vals['informative'],scale.diff(k))
        assert np.allclose(vals['O_mapping'],scale.diff((om[...,0]-om[...,1])/2))
        for index,law in enumerate(['F','N','R']):
            for j,name in enumerate(scale.labels):vals['B_'+law+'_'+name]=b[:,j,index]
        for m,x in [('aligned',om[...,0]),('exchanged',om[...,1]),('mean',om.mean(axis=2))]:
            vals['response_'+m+'_presence']=x[:,1]-x[:,0]
            vals['response_'+m+'_pickup']=x[:,3]-x[:,2]
            vals['response_'+m+'_interaction']=scale.diff(x)
        for name,x in vals.items():
            mu,lo,hi=summarize(x)
            if name in ['informative','random','extra','O_mapping','response_mean_interaction']:
                assert np.allclose([mu,lo,hi],ref[model][display]['effects']['O' if name=='response_mean_interaction' else name],atol=1e-10)
            fl,fh=np.quantile(x[frozen].mean(axis=1),[.025,.975])
            out.append(dict(model=model,display=display,measure=name,estimate=mu,low=lo,high=hi,original_low=fl,original_high=fh))
        raw.extend(dict(model=model,display=display,house=i,**{k:x[i] for k,x in vals.items()}) for i in range(32))
for name,data in [('rule_contrasts',out),('rule_houses',raw)]:
    with (p/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
