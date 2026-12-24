"""Review-requested disaggregation; post-replay clustered sensitivity explicitly labeled."""
from pathlib import Path
import json, numpy as np
import extensions as e
R=Path(__file__).resolve().parent

def run(reuse=False):
    out=R/'supplement_outputs'; out.mkdir(exist_ok=True)
    items=json.loads((R/'independent_outputs/items.json').read_text())[:96]
    verbs=np.array([x['verb'] for x in items]); groups=np.unique(verbs); results={}
    prior=json.loads((out/'metrics.json').read_text()) if reuse else {}
    for path in sorted((R/'source/notes/research/LS_analysis/evaluation').glob('*/scores.jsonl')):
        model=path.parent.name; d=e.core.load_model(path); data={}; ordinary=np.load(R/'extension_outputs'/f'{model}_ordinary.npz')['p']
        for method in ['ordinary','projected','rule','mean_update','mean_both','sign']:
            z=np.load(R/'extension_outputs'/f'{model}_{method}.npz'); p=z['p']; n=z['neutral']
            masks={'open_random':np.isin(d['h'],['H0','Hn'])&(d['q']==0),'settled_random':np.isin(d['h'],['Hf','Hs'])&(d['q']==0),'open_nonzero':np.isin(d['h'],['H0','Hn'])&(d['q']!=0),'settled':np.isin(d['h'],['Hf','Hs'])}
            masks.update({h:d['h']==h for h in ('Hf','Hs')})
            data[method]={}
            for label,mask in masks.items():
                diff=(p-d['truth'])**2-(ordinary-d['truth'])**2
                cell={'mse':float(np.mean((p[mask]-d['truth'][mask])**2)),'movement':float(np.mean(abs(p[mask]-n[mask]))),'gross_mse_harm':float(np.mean(np.maximum(diff[mask],0))),'gross_mse_rescue':float(np.mean(np.maximum(-diff[mask],0)))}
                for name,s in [('A',1),('B',-1)]:
                    ix=mask&(d['s']==s); cell[name+'_signed_vs_neutral']=float(np.mean(p[ix]-n[ix])); cell[name+'_absolute_vs_neutral']=float(np.mean(abs(p[ix]-n[ix])))
                for c in [.5,.6,.65,.7,.8]:
                    reg=np.maximum(c,d['truth'])-np.where(p>c,d['truth'],c)
                    orig=np.maximum(c,d['truth'])-np.where(ordinary>c,d['truth'],c)
                    cell['regret_'+str(c)]=float(np.mean(reg[mask])); cell['gross_regret_harm_'+str(c)]=float(np.mean(np.maximum(reg[mask]-orig[mask],0))); cell['gross_regret_rescue_'+str(c)]=float(np.mean(np.maximum(orig[mask]-reg[mask],0)))
                data[method][label]=cell
        if reuse:
            results[model]={'disaggregated':data,'verb_cluster_bootstrap':prior[model]['verb_cluster_bootstrap']}
            (out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n'); continue
        rng=np.random.default_rng(2401224); rows=np.arange(len(d['B'])).reshape(96,40); vals=[]
        for rep in range(200):
            sampled=rng.choice(groups,len(groups),replace=True); diffs=[]
            for fold in [0,1]:
                test_ids=np.concatenate([np.where((verbs==v)&((np.arange(96)>=48)==bool(fold)))[0] for v in sampled]); train_ids=np.concatenate([np.where((verbs==v)&((np.arange(96)>=48)!=bool(fold)))[0] for v in sampled])
                tr=e.subset(d,rows[train_ids].ravel()); te=e.subset(d,rows[test_ids].ravel()); ix=np.isin(te['h'],['H0','Hn'])&(te['q']!=0); losses=[]
                for m in ['projected','ordinary','rule','mean_update']:
                    p,_,_=e.fit_predict(tr,te,m); losses.append(np.mean((p[ix]-te['truth'][ix])**2))
                diffs.append(losses[0]-np.array(losses[1:]))
            vals.append(np.mean(diffs,axis=0))
        results[model]={'disaggregated':data,'verb_cluster_bootstrap':{'groups':len(groups),'replicates':200,'posthoc':True,'contrasts':['projected-ordinary','projected-rule','projected-mean_update'],'ci95':np.quantile(vals,[.025,.975],axis=0).T.tolist(),'draws':np.asarray(vals).tolist(),'caution':'Only eight verb clusters; descriptive sensitivity, no confirmatory inference. Shared objects/templates not independent.'}}
        (out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n'); print(model,flush=True)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--reuse-bootstrap',action='store_true'); args=ap.parse_args(); run(args.reuse_bootstrap)
