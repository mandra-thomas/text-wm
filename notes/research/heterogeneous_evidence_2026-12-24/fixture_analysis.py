"""Programmed controls establish instrument identifiability, not LLM performance."""
from pathlib import Path
import json, numpy as np
import heterogeneous as h

def run():
    rows=h.panel('development');selected=[c for c in rows if c['variant']=='base' and c['g'] is not None and c['profile']!='no_history']
    truth=np.array([h.truth(c) for c in selected]); predictions={m:[] for m in ['analytic','empirical','pooled','history_only','last_example']}
    for c in selected:
        v=h.controls(c)
        for m in predictions:predictions[m].append(v[m])
    predictions={m:np.array(v) for m,v in predictions.items()}
    families=np.array([c['family'] for c in selected]);hist=np.array([c['h'] for c in selected]);mask=np.isin(hist,['unseen','noisy']);coarse=[]
    # Conditions omit issuer-specific counts while retaining pooled counts and length.
    for c in selected:coarse.append((c['n'],c['h'],c['g'],sum(r['g']==r['state'] for r in c['records']),c['format'],c['mapping']))
    mean=np.zeros(len(truth))
    for fold in [0,1]:
        train=(families-100)%2!=fold;test=~train
        accum={}
        for i in np.where(train)[0]:accum.setdefault(coarse[i],[]).append(truth[i])
        for i in np.where(test)[0]:mean[i]=np.mean(accum[coarse[i]])
    predictions['coarse_train_mean']=mean
    results={}
    for method,p in predictions.items():
        groups={}
        for i,c in enumerate(selected):
            key=tuple((k,str(c[k])) for k in ['family','n','profile','h','g','format','mapping'])
            groups.setdefault(key,{})[c['j']]=i
        pairs=np.array([[v[0],v[1]] for v in groups.values()]);dp=p[pairs[:,0]]-p[pairs[:,1]];dt=truth[pairs[:,0]]-truth[pairs[:,1]]
        nz=abs(dt)>1e-12;null=~nz
        results[method]={'open_mse':float(np.mean((p[mask]-truth[mask])**2)),'all_mse':float(np.mean((p-truth)**2)),
                         'contrast_mse':float(np.mean((dp-dt)**2)),'direction_accuracy_nonzero':float(np.mean(dp[nz]*dt[nz]>0)),
                         'signed_slope':float(np.dot(dp,dt)/np.dot(dt,dt)),'absolute_null_contrast':float(np.mean(abs(dp[null])))}
        for safe in [.5,.6,.65,.7,.8]:results[method]['regret_'+str(safe)]=float(np.mean((np.maximum(safe,truth)-np.where(p>safe,truth,safe))[mask]))
    manifest={'type':'programmed controls only; no LLM results','rows':len(rows),'evaluated_base_named_rows':len(selected),'families':32,'models':results,
              'coarse_context':['length','history','current_assignment','pooled_agreements','format','code_mapping'],
              'open_target_residual_mse':float(np.mean((truth[mask]-mean[mask])**2)),
              'source_identity_switch_example':{'counts':[3,1],'per_source_length':4,'baseline':.5,'target_assignment':1,'posterior_A':2/3,'posterior_B':1/3},
              'limitation':'This is a balanced stress grid, not a Beta-population draw; labels/object IDs are held out, templates and semantic objects are not.'}
    out=h.ROOT/'fixture_outputs';out.mkdir(exist_ok=True);(out/'metrics.json').write_text(json.dumps(manifest,indent=2)+'\n')
    np.savez_compressed(out/'cells.npz',family=families,history=hist,truth=truth,**predictions)
    print(json.dumps({'rows':len(rows),'target_residual':manifest['open_target_residual_mse'],'methods':results},indent=2))
if __name__=='__main__':run()
