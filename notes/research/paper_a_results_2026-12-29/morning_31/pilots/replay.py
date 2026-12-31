"""Validate the bare-only expansion receipt and replay the pilot panels."""
from pathlib import Path
import hashlib,sys,json,subprocess
out=Path(__file__).resolve().parent
base=out.parents[1]/'cross_family'
sys.path.insert(0,str(base))
from select_panel import select
import gzip
s=json.loads((out/'selection.json').read_bytes())
inputs={}
for model in ('llama','mistral','olmo'):
 rows=inputs[model]=[]
 for v in json.load(gzip.open(out/f'panel_{model}_pilot.json.gz')):
  _,_,h,a,r,l,_,x,f=v['id'].split('/')
  if a=='bare':rows.append(dict(i=int(h),rule=int(r),first=l,cue=x,form=f,choice={0:'No',1:'Yes'}[v['literal']]))
inp=(json.dumps(inputs,sort_keys=True,allow_nan=False,ensure_ascii=False)+'\n').encode()
assert hashlib.sha256(inp).hexdigest()==s['source']
assert all(s[k]==v for k,v in select(json.loads(inp)).items())
subprocess.run([sys.executable,'-B',base/'analysis.py',out],check=True)
