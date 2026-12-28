"""Reconstruct original prompts, join the numeric records and replay each analysis."""
import gzip,json,math,sys
from pathlib import Path
import panel_a,panel_b
def compare(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
 if isinstance(a,(int,float)):return math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8)
 return a==b
def replay():
 for k,mod in [('gemma-a',panel_a),('gemma-b',panel_b),('qwen-b',panel_b)]:
    raw=json.loads(gzip.decompress(Path(k+'.json.gz').read_bytes()))
    base={r['id']:r for r in mod.rows('evaluation')}
    assert len(raw)==len(base)==len(set(r['id'] for r in raw))
    rows=[]
    for r in raw:
        for p in ['logits','logprobs']:
            assert abs(r[p][0]-r[p][1]-r['score'])<.0001
        rows.append({**base[r['id']],**r})
    assert compare(mod.analyze(rows),json.loads(Path(k+'.json').read_bytes()))
    print(k,len(rows),'replayed')
if __name__=='__main__':replay()
