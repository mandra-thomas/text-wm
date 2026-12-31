from relevance import *
root=Path(__file__).resolve().parent
def read(f):return json.load(gzip.open(f))
rows=read(root/'observations.json.gz');hashes=read(root/'bindings.json.gz')
assert len(hashes)==len(rows)==3072 and all(hashes[r['id']][1]==r['token'] for r in rows)
old=read(root.parent/'gemma/observations.json.gz')
data=rows+old;links=json.loads((root/'links.json').read_bytes())
s=analyze(data,links);s.export(root)
# Repeat identically for the original formulation and relabel both dictionary orderings consistently.
other=[dict(v,p={'q0b':'q1b','q0h0':'q1h1','q0u':'q1u','q0f':'q1f'}[v['p']]) for v in data if v['p'] in ('q0b','q0h0','q0u','q0f')]
analyze(other,links).export(root/'original')
import sys
sys.path.insert(0,str(root.parent))
import estimate
(root/'combined').mkdir(exist_ok=True)
estimate.export(estimate.analyze(data,links),root/'combined')
assert all(v['kind']=='literal' for v in data if v['p'] in ('q1f','q1u','q1h1','q1b'))
for c,total in [('bare',55),('filler',41),('unrelated',59),('relevant',6)]:assert tuple(s.data['both','all',c,'strict'].sum(axis=0))==(total,128)
