"""Offline reconstruction of the fixed-target decision on the pilot scenes."""
from pathlib import Path
from itertools import product
import numpy as np
import sys,json,gzip,hashlib
a=Path(sys.argv[1])
s=a/'pairedsearch28'
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verified(p,m):
 j=p/'retrieved'/m/'journal.jsonl'
 assert hashlib.sha256(j.read_bytes()).hexdigest()==read(j.parent/'DONE.json')['journal']
 d={}
 for line in j.open():
    v=json.loads(line);assert sha(v['value'])==v['sha256']
    r=v['value'];assert r['id'] not in d
    d[r['id']]=r
 return d
def manifest(p,st):return {r['id']:r for r in map(json.loads,gzip.open(p/f'snapshot/{st}.jsonl.gz'))}
def check(m):
 p=s/'D';c=a/'resident28_retry/C'
 d=verified(p,m);old=verified(c,m)
 orig=manifest(c,'C')
 rs=list(manifest(p,'D').values())+read(s/'reuse.json')
 scores=np.full((16,2,2,3,2,2,2),np.nan)
 for r in rs:
    if r['arm']!='action' or r['objective']!='fixed':continue
    if 'reuse' in r:
        x=orig[r['reuse']];assert r['messages']==x['messages'];v=old[r['reuse']]
    else:x=r;v=d[r['id']]
    assert sha(x)==v['row_hash']
    k=r['i'],r['flip'],r['site'],'FNR'.index(r['rule']),r['order'],int(not r['match']),'sf'.index(r['pol'])
    assert np.isnan(scores[k])
    scores[k]=v['logits'][0]-v['logits'][1]
 assert np.isfinite(scores).all()
 paired=(scores[...,0]-scores[...,1])/2
 draws=np.random.default_rng(291228).integers(16,size=(10000,16))
 out={}
 for k,z in [('first',paired[:,:,:,:,0]),('second',paired[:,:,:,:,1]),('ensemble',paired.mean(4))]:
    for what,gap in [('threshold',z[:,:,0]),('comparison',z[:,:,0]-z[:,:,1])]:
        for j,rate in enumerate([.9,.5,.1]):
            g=gap[:,:,j];prior=np.array([rate,1-rate])
            success=np.where(g>0,prior,1-prior).mean((1,2))
            out['/'.join((k,what,'FNR'[j]))]=dict(mean=float(success.mean()),delta_ci=np.quantile(success[draws].mean(1)-.5,[.025,.975]).tolist(),scene=success.tolist(),ties=int((g==0).sum()),choices_first=int((g>0).sum()),commands=float(3-success.mean()))
 return out
print(json.dumps({m:check(m) for m in ['gemma','qwen']},indent=1))
