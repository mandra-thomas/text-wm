"""Re-evaluate development controls and Gemma probability bounds on stored scores."""
import gzip, json, math
from pathlib import Path
import numpy as np
from estimators import control_checks, mass_checks, neutral_checks, primary_vectors, tensor

root=Path(__file__).resolve().parent

def load(name):
    return json.load(gzip.open(root/(name+'.json.gz')))

def development(m):
    for stage,n in [('smoke',2),('dev',48)]:
        name=m+'-'+stage
        metrics=load(name+'-metrics')
        gate=metrics['gate']
        assert gate['precision_status']==gate['repeat_status']=='pass'
        groups=list(map(json.loads,gzip.open(root/(name+'-families.jsonl.gz'))))
        assert len(groups)==n and all(len(x['records'])==184 for x in groups)
        rows=[dict(r,family_id=x['family_id'],score=dict(L_raw=r['L_raw'],mass=r['mass']))
              for x in groups for r in x['records']]
        assert len({r['key'] for r in rows})==184*n
        x=tensor(rows)
        if stage=='smoke':
            assert gate['pass']
            continue
        checks={**control_checks(rows,'settled'),**neutral_checks(x),**mass_checks(rows)}
        assert set(checks)==set(metrics['checks'])
        for k,r in checks.items():
            for field,value in r.items():
                assert math.isclose(value,metrics['checks'][k][field],abs_tol=1e-12)
        assert sorted(k for k,r in checks.items() if not r['pass'])==sorted(gate['reasons'])
        assert gate['scope']=='not_assessable' and not gate['pass']
        vectors=primary_vectors(x)
        assert len(vectors)==len(metrics['family_vectors'])==42
        for key,values in vectors.items():
            np.testing.assert_allclose(values,metrics['family_vectors'][key],rtol=0,atol=1e-12)
        return dict(checks=checks,diagnostics={k:v.mean(0).tolist() for k,v in vectors.items()})

def normalization(stage):
    rows=load('gemma-'+stage)
    summary=load('gemma-'+stage+'-metrics')
    assert len(rows)==len({(i,j) for i,j,a,b in rows})==2112 and len({r[0] for r in rows})==32
    for col,key in [(2,'fp32'),(3,'fp64')]:
        flags=[]
        for row in rows:
            s=row[col]
            assert math.isclose(sum(map(math.exp,s['lp'])),s['mass'],abs_tol=1e-12)
            flags.append((max(s['scores'].values())>1e-9,not 0<=s['mass']<=1+1e-9))
        assert summary[key]==dict(score=sum(v[0] for v in flags),mass=sum(v[1] for v in flags),
                                  any=sum(any(v) for v in flags))
    assert summary['maxima']['mass_change']==max(abs(a['mass']-b['mass']) for i,j,a,b in rows)
    assert summary['maxima']['score_change']==max(abs(a['scores'][c]-b['scores'][c])
                                                  for i,j,a,b in rows for c in a['scores'])
    return {k:summary[k] for k in ('fp32','fp64','maxima')}

if __name__=='__main__':
    report={m:development(m) for m in ('qwen3-8b','qwen3.5-9b','olmo2-7b-instruct')}
    report['gemma']={stage:normalization(stage) for stage in ('replay','fresh')}
    (root/'summary.json').write_text(json.dumps(report,indent=1,sort_keys=True,allow_nan=False)+'\n')
