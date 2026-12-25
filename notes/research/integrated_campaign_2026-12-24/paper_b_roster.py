"""Construct an inert proposed roster from the original LM run-list function and sealed gate."""
import hashlib, json, sys, tarfile
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'scripts/research'))
import LM_runlists as lr
base=root/'notes/research'
raw=base/'LM_raw'
name='LM/calib/gate_qwen3-8b.json'
sha='08ad8fbb6197406d0f50444c10a6541b9f8408f5b1cd9ad356d7693a78143696'
rec,=[x for x in json.loads((raw/'manifest.json').read_bytes()) if x['path']==name]
with tarfile.open(raw/rec['archive']) as arc:
    data=arc.extractfile(name).read()
if hashlib.sha256(data).hexdigest()!=sha:
    raise ValueError('LM gate mismatch')
gate=json.loads(data)
if (gate['model'],gate['verdict'],float(gate['lr']))!=('qwen3-8b','pass',3.e-4):
    raise ValueError('not a passed Qwen3-8B calibration')
seeds=range(61401,61427)
released=json.loads((base/'LM_analysis/LM_metrics.json').read_bytes())
used={int(k.split('/')[-1]) for k in released['per_run']}
if set(seeds)&used or set(lr.CORR)!={'r0_LR9','rp1_LR9','rp1w_LR9'}:
    raise ValueError('overlap or arm mismatch')
rows=[]
for s in seeds:
    for a in lr.CORR:
        x=lr.run(gate['model'],gate['lr'],a,s)
        if x['gen']!='LR9' or x['n_train']!=20000 or x['steps']!=626 or x['plan'] is not None:
            raise ValueError('unexpected configuration')
        x['probes']='DR3/probes/probes.jsonl'
        rows.append(x)
if len({x['id'] for x in rows})!=78:
    raise ValueError('incomplete roster')
out=dict(status='PROPOSED ONLY. Not a training runlist. No planner episodes attached.',gate_sha256=sha,
         source_sha256=hashlib.sha256(Path(lr.__file__).read_bytes()).hexdigest(),runs=rows)
Path(sys.argv[2]).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
