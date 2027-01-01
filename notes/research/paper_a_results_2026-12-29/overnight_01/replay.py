"""Replay after checking out the full results folder. Requires Python, NumPy and SciPy."""
from pathlib import Path
import csv,json,gzip,hashlib,sys
root=Path(__file__).resolve().parent
base=root.parent/'open_31'
sys.path[:0]=[str(base),str(base/'controls')]
import estimate,relevance,secondary,materials
def load(p):return json.load(gzip.open(p))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def old(m):return load(base/m/'observations.json.gz')
models={r['folder']:r for r in csv.DictReader((base/'models.csv').open())}
panels={};seen=set()
for path in sorted(root.glob('*/receipt.json')):
    d=path.parent;k=d.name;cert=json.loads(path.read_text());m=cert['model']
    assert cert['revision']==models[m]['revision'] and cert['checkpoint']==models[m]['checkpoint']
    for n in ['bindings','observations']:assert sha(d/(n+'.json.gz'))==cert[n]
    data=load(d/'observations.json.gz');bind=load(d/'bindings.json.gz')
    assert len(data)==len(bind)==cert['rows']==len({x['id'] for x in data})
    for z in data:
        t=z['token'];assert bind[z['id']][1]==t and (m,t) not in seen
        assert (z['kind']=='literal')==(z['y'] in (-1,1))
        assert z['mass'] is None or 0<=z['mass']<=1.00001
        seen.add((m,t))
    panels[k]=data
assert len(seen)==21152,len(seen)
def folder(n):
 p=root/n;p.mkdir(exist_ok=True);return p
for m,keys in [('llama',['llama-first','llama-rest']),('gl',['gl']),('ne',['ne'])]:
 data=old(m)+sum((panels[k] for k in keys),[])
 assert len({x['token'] for x in data})==len(data)
 estimate.export(estimate.analyze(data,{}),folder(m))
estimate.export(estimate.analyze(panels['wording']+[r for r in load(base/'controls'/'observations.json.gz') if r['p'].startswith('c')],{}),folder('wording'))
for m in ['ol','qwen','ms']:
 k='control-'+m
 relevance.analyze(old(m)+panels[k],json.loads((root/k/'links.json').read_bytes())).export(root/k)
materials.export(panels['fresh'],['q0h0','q1h1'],root/'fresh')
prior=load(base/'bindings.json.gz')
for row in panels['native-00']:
    msg,tok,_=prior['gemma/'+row['id']]
    assert tok==row['short_token'] and msg==load(root/'native-00/bindings.json.gz')[row['id']][0]
secondary.native(panels['native-00'],old('gemma')).export(root/'native-00')
print('Verified',len(seen),'new choices, probes and matched forecasts')
import subprocess
for k in ['readouts','search','search-qwen']:
 subprocess.run([sys.executable,'-B',root/k/'replay.py'],check=True)
