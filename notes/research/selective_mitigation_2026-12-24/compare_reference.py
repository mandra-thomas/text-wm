"""Compare supplied exploratory program only after independent hash freeze."""
from pathlib import Path
import json,csv,importlib.util,numpy as np,hashlib
import independent_replay as core
R=Path(__file__).resolve().parent
SPEC=R/'reference_sources/selective_replay.py'
spec=importlib.util.spec_from_file_location('reference',SPEC); ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
mapping=[('mse_open_nonzero','open_nonzero','mse'),('mse_positive','open_positive','mse'),('mse_negative','open_negative','mse'),('mse_zero','open_random','mse'),('mse_settled','settled','mse'),('mse_noisy_nonzero','Hn_nonzero','mse'),('regret_open','open_nonzero','regret'),('regret_positive','open_positive','regret'),('regret_negative','open_negative','regret'),('abs_zero_vs_neutral','open_random','movement'),('abs_settled_vs_neutral','settled','movement')]
ours={(x['model'],x['regime'],x['method']):x for x in json.loads((R/'independent_outputs/metrics.json').read_text())}
checks=[]; cell_checks=[]
for p in sorted((R/'source/notes/research/LS_analysis/evaluation').glob('*/scores.jsonl')):
    model=p.parent.name; rows=[json.loads(x) for x in p.read_text().splitlines()]; d=core.load_model(p); rd=ref.inputs(rows)
    for key,rkey in [('B','neutral'),('ordinary','ordinary'),('subtraction','subtraction'),('projected','projected'),('e','rule'),('truth','truth'),('p0','p0')]:
        cell_checks.append(dict(model=model,field=key,max_abs_difference=float(np.max(abs(d[key]-rd[rkey])))))
    for regime,method,vals in ref.replay(rows):
        regime='uncalibrated' if regime=='none' else regime; row=ours[model,regime,method]
        expected=[row['subsets'][subset][stat] for _,subset,stat in mapping]+[row['fits'][f][k] for f in [0,1] for k in ['a','b']]
        fields=[v[0] for v in mapping]+['a1','b1','a2','b2']
        for field,x,y in zip(fields,vals,expected): checks.append(dict(model=model,regime=regime,method=method,field=field,reference=float(x),independent=float(y),difference=float(y-x)))
        pred,_,_=core.crossfit(d,method,regime); original=np.zeros(len(pred))
        for f in [0,1]:
            ix=(d['item']>=48)==bool(f); a,b=vals[11+2*f:13+2*f]
            original[ix]=ref.sigmoid(a*rd['neutral'][ix]+b*(np.zeros(np.sum(ix)) if method=='blind' else rd[method][ix]))
        cell_checks.append(dict(model=model,regime=regime,method=method,field='prediction',max_abs_difference=float(np.max(abs(pred-original)))))
result=dict(reference_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),independent_manifest_sha256=hashlib.sha256((R/'independent_outputs/SHA256SUMS').read_bytes()).hexdigest(),row_count=len(checks)//15,scalar_checks=len(checks),max_scalar_difference=max(abs(x['difference']) for x in checks),max_cell_difference=max(x['max_abs_difference'] for x in cell_checks),failures=[x for x in checks if abs(x['difference'])>1e-6],cell_checks=cell_checks,checks=checks)
(R/'reference_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k not in ['cell_checks','checks']})
