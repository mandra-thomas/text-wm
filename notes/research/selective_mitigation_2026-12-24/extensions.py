"""Predeclared exploratory falsification of selective replay; no model inference."""
from pathlib import Path
import json, argparse, hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import independent_replay as core

ROOT=Path(__file__).resolve().parent
METHODS=['blind','ordinary','projected','rule','sign','mean_update','mean_both','lookup','temperature_intercept','joint_ordinary','joint_projected','reliability_pair','naming_pair','equal_query','matched_evidence_average','quartet_local_ordinary','one_sided','shuffle','broken_alignment']

def subset(d,ix):
    return {k:v[ix] for k,v in d.items() if isinstance(v,np.ndarray) and v.shape==d['B'].shape}

def mean_feature(tr,te,key):
    out=np.zeros(len(te['B']))
    # Amplitude uses named orientation and reliability sign; zero stays zero.
    for h in np.unique(te['h']):
        for q in np.unique(abs(te['q'])):
            a=(tr['h']==h)&(abs(tr['q'])==q); b=(te['h']==h)&(abs(te['q'])==q)
            if key=='B': out[b]=np.mean(tr[key][a])
            elif q: out[b]=np.mean(tr[key][a]*tr['s'][a]*np.sign(tr['q'][a]))*te['s'][b]*np.sign(te['q'][b])
    return out

def feature(d,m):
    if m=='sign': return d['s']*np.sign(d['q'])
    if m in d: return d[m]
    L=d['L'].reshape(-1,4,5,2)
    if m=='reliability_pair': u=(L-L[:,:,::-1,:])/2
    elif m=='naming_pair': u=(L-L[:,:,:,::-1])/2
    elif m=='equal_query': u=(L+L[:,:,::-1,:]+L[:,:,:,::-1]+L[:,:,::-1,::-1])/4-d['B'].reshape(L.shape)
    elif m=='matched_evidence_average': u=(L+L[:,:,::-1,::-1])/2-d['B'].reshape(L.shape)
    elif m=='quartet_local_ordinary': u=(L+L[:,:,::-1,:]+L[:,:,:,::-1]+L[:,:,::-1,::-1])/4+(L-L[:,:,:,::-1])/2-d['B'].reshape(L.shape)
    elif m=='one_sided': u=(L-L[:,:,:,::-1]-L[:,:,2:3,:]+L[:,:,2:3,::-1])/2
    else: raise ValueError(m)
    return u.ravel()

def fit_predict(tr,te,m,cap=100,rng=None):
    a=core.fit(tr['B'],tr['p0'],cap=cap)
    base=te['B']; bt=tr['B']; intercept=0.
    if m=='lookup':
        p=np.zeros(len(base)); n=np.zeros(len(base))
        for h in np.unique(te['h']):
            for q in np.unique(te['q']):
                for s in (1,-1):
                    src=(tr['h']==h)&(tr['q']==q)&(tr['s']==s); dst=(te['h']==h)&(te['q']==q)&(te['s']==s)
                    if not np.any(src): raise ValueError('lookup unavailable outside support')
                    p[dst]=np.mean(tr['truth'][src]); n[dst]=np.mean(tr['p0'][src])
        return p,n,dict(a=None,b=None)
    if m=='temperature_intercept':
        x=tr['L']; y=tr['truth']
        def obj(v):
            z=v[0]*x+v[1]; r=expit(z)-y
            return np.mean(np.logaddexp(0,z)-y*z),np.array([np.mean(r*x),np.mean(r)])
        r=minimize(obj,[1.,0.],jac=True,bounds=[(0,cap),(-100,100)],method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-10})
        if not r.success: raise RuntimeError(r.message)
        a,intercept=r.x
        return expit(a*te['L']+intercept),expit(a*base+intercept),dict(a=float(a),b=None,intercept=float(intercept))
    method=m.replace('joint_','')
    if m in ['mean_update','mean_both','shuffle','broken_alignment']: method='projected'
    u=tr[method] if method in tr else feature(tr,method)
    v=te[method] if method in te else feature(te,method)
    if m in ['mean_update','mean_both']:
        u=mean_feature(tr,tr,'projected'); v=mean_feature(tr,te,'projected')
    if m=='mean_both':
        bt=mean_feature(tr,tr,'B'); base=mean_feature(tr,te,'B'); a=core.fit(bt,tr['p0'],cap=cap)
    if m=='shuffle':
        arr=v.reshape(-1,40); v=arr[rng.permutation(len(arr))].ravel()
    if m=='broken_alignment':
        v=v.reshape(-1,40)*rng.choice([-1,1],size=(len(v)//40,1)); v=v.ravel()
    b=1. if method in ['blind','rule'] else core.fit(u,tr['truth'],offset=a*bt,cap=cap)
    if m.startswith('joint_'):
        X=np.column_stack([bt,u]); y=tr['truth']
        def obj(v):
            z=X@v; return np.mean(np.logaddexp(0,z)-y*z),X.T@(expit(z)-y)/len(y)
        r=minimize(obj,[a,b],jac=True,bounds=[(0,cap)]*2,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-10})
        if not r.success: raise RuntimeError(r.message)
        a,b=r.x
    return expit(a*base+b*v),expit(a*base),dict(a=float(a),b=float(b))

def metrics(d,p,n):
    masks={'all':np.ones(len(p),bool),'open_nonzero':np.isin(d['h'],['H0','Hn'])&(d['q']!=0),'positive':np.isin(d['h'],['H0','Hn'])&(d['q']>0),'negative':np.isin(d['h'],['H0','Hn'])&(d['q']<0),'random':d['q']==0,'settled':np.isin(d['h'],['Hf','Hs'])}
    masks.update({h:d['h']==h for h in ['H0','Hn','Hf','Hs']})
    out={}
    for label,ix in masks.items():
        if not np.any(ix): continue
        err=(p-d['truth'])**2
        out[label]={'mse':float(np.mean(err[ix])),'movement':float(np.mean(abs(p-n)[ix])),'legitimate_update_error':float(np.mean(abs((p-n)-(d['truth']-d['p0']))[ix])),'neutral_mse':float(np.mean((n-d['p0'])[ix]**2))}
        for c in [.5,.6,.65,.7,.8]:
            regret=np.maximum(c,d['truth'])-np.where(p>c,d['truth'],c)
            out[label]['regret_'+str(c)]=float(np.mean(regret[ix]))
    return out

def crossfit(d,m,cap=100,purge=False):
    p=np.zeros(len(d['B'])); n=p.copy(); coeff=[]; rng=np.random.default_rng(451)
    for fold in [0,1]:
        test=(d['item']>=48)==bool(fold); train=~test
        if purge: train&=d['item']!=(48 if fold==0 else 47)
        pr,ne,co=fit_predict(subset(d,train),subset(d,test),m,cap,rng)
        p[test]=pr; n[test]=ne; coeff.append(dict(fold=fold,**co))
    return p,n,coeff

def bootstrap(d,count):
    rng=np.random.default_rng(920241224); vals=[]
    groups=[np.arange(48),np.arange(48,96)]; rows=np.arange(len(d['B'])).reshape(96,40)
    for b in range(count):
        samples=[rng.choice(g,len(g),replace=True) for g in groups]; diffs=[]
        for fold in [0,1]:
            tr=subset(d,rows[samples[1-fold]].ravel()); te=subset(d,rows[samples[fold]].ravel())
            use=np.isin(te['h'],['H0','Hn'])&(te['q']!=0)
            losses=[]
            for m in ['projected','ordinary','rule','mean_update']:
                p,_,_=fit_predict(tr,te,m); losses.append(np.mean((p[use]-te['truth'][use])**2))
            diffs.append(np.array(losses[0])-np.array(losses[1:]))
        vals.append(np.mean(diffs,axis=0))
    x=np.asarray(vals)
    return {'replicates':count,'contrasts':['projected-ordinary','projected-rule','projected-mean_update'],'mean':x.mean(0).tolist(),'percentile_95':np.quantile(x,[.025,.975],axis=0).T.tolist(),'draws':x.tolist(),'multiplicity':'descriptive unadjusted; no discovery claim'}

def transfer(d):
    out=[]
    conditions=[('magnitude_1_to_2',abs(d['q'])==1,abs(d['q'])==2),('magnitude_2_to_1',abs(d['q'])==2,abs(d['q'])==1),('H0_to_Hn',d['h']=='H0',d['h']=='Hn'),('Hn_to_H0',d['h']=='Hn',d['h']=='H0')]
    for label,trmask,temask in conditions:
        for m in ['ordinary','projected','rule','sign']:
            preds=[]; neutral=[]; indices=[]; coeff=[]
            for fold in [0,1]:
                test=(d['item']>=48)==bool(fold); tr=subset(d,(~test)&trmask); ix=test&temask; te=subset(d,ix)
                p,n,c=fit_predict(tr,te,m); preds.extend(p); neutral.extend(n); indices.extend(np.where(ix)[0]); coeff.append(c)
            out.append(dict(split=label,method=m,metrics=metrics(subset(d,np.array(indices)),np.array(preds),np.array(neutral)),coeff=coeff))
    return out

def diagnostics(d):
    u=d['projected']; use=np.isin(d['h'],['H0','Hn'])&(d['q']!=0)
    return dict(open_sign_accuracy=float(np.mean((u[use]*d['e'][use])>0)),open_zero_fraction=float(np.mean(u[use]==0)),open_abs_quantiles=np.quantile(abs(u[use]),[0,.1,.5,.9,1]).tolist(),unique_open_updates=len(np.unique(u[use])),symmetry_residual=float(np.max(abs(u.reshape(96,4,5,2)+u.reshape(96,4,5,2)[:,:,::-1,:]))))

def substitution_diagnostics(d):
    out=[]
    for fold in [0,1]:
        test=(d['item']>=48)==bool(fold); tr=subset(d,~test); te=subset(d,test)
        p,n,c=fit_predict(tr,te,'projected'); a,b=c['a'],c['b']
        mean=mean_feature(tr,te,'projected')
        fixed=expit(a*te['B']+b*mean)
        B=te['B'].reshape(-1,40); U=te['projected'].reshape(-1,40); truth=te['truth'].reshape(-1,40)
        pred=expit(a*B[:,None,:]+b*U[None,:,:])
        use=(np.isin(te['h'],['H0','Hn'])&(te['q']!=0)).reshape(-1,40)[0]
        # Exact expectation over all aligned donors, including self.
        mse=np.mean((pred[:,:,use]-truth[:,None,use])**2)
        # Correct public neutral baseline tests whether item variation compensates baseline errors.
        prior_logit=np.log(np.clip(te['p0'],1e-15,1-1e-15)/np.clip(1-te['p0'],1e-15,1))
        actual=expit(prior_logit+b*te['projected']); averaged=expit(prior_logit+b*mean)
        actual=np.where(te['p0']==0,0,np.where(te['p0']==1,1,actual)); averaged=np.where(te['p0']==0,0,np.where(te['p0']==1,1,averaged))
        out.append(dict(fold=fold,fixed_slope_mean=metrics(te,fixed,n),all_donor_open_mse=float(mse),true_baseline_individual=metrics(te,actual,te['p0']),true_baseline_mean=metrics(te,averaged,te['p0'])))
    return out

def run(count):
    outdir=ROOT/'extension_outputs'; outdir.mkdir(exist_ok=True)
    summary={}
    for path in sorted((ROOT/'source/notes/research/LS_analysis/evaluation').glob('*/scores.jsonl')):
        model=path.parent.name; d=core.load_model(path); result={'methods':{},'diagnostics':diagnostics(d)}; saved={}
        # Counterfactual controls prepared on complete item grids before subsetting.
        for m in ['reliability_pair','naming_pair','equal_query','matched_evidence_average','quartet_local_ordinary','one_sided']: d[m]=feature(d,m)
        for m in METHODS:
            p,n,c=crossfit(d,m); saved[m]=p
            result['methods'][m]={'metrics':metrics(d,p,n),'coeff':c}
            np.savez_compressed(outdir/(model+'_'+m+'.npz'),item=d['item'],h=d['h'],q=d['q'],s=d['s'],truth=d['truth'],p=p,neutral=n)
        result['harm_rescue']={}
        for m in ['projected','rule','mean_update']:
            diff=(saved[m]-d['truth'])**2-(saved['ordinary']-d['truth'])**2
            result['harm_rescue'][m]={'gross_harm':float(np.mean(np.maximum(diff,0))),'gross_rescue':float(np.mean(np.maximum(-diff,0))),'harmed_fraction':float(np.mean(diff>1e-12))}
        result['purged']={m:metrics(d,*crossfit(d,m,purge=True)[:2]) for m in ['ordinary','projected','rule','mean_update']}
        result['caps']={str(cap):{m:dict(metrics=metrics(d,*crossfit(d,m,cap)[:2]),coeff=crossfit(d,m,cap)[2]) for m in ['ordinary','projected']} for cap in [1,5,20,100]}
        result['transfer']=transfer(d)
        result['substitution_diagnostics']=substitution_diagnostics(d)
        result['bootstrap']=bootstrap(d,count)
        summary[model]=result
        (outdir/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        print(model,'done',flush=True)
    files=sorted(p for p in outdir.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    (outdir/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--bootstrap',type=int,default=400); args=ap.parse_args(); run(args.bootstrap)
