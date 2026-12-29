"""Readable distributions generated from replay.py."""
from replay import *
d=json.loads((root/'distribution.json').read_text())
out=['# Listing patterns and distributions','', 'Each rule-pair classification requires strict signs. The denominator for A first and A second is the number of houses. Pooled rows count the two presentations separately. Averaged rows take the sign after averaging scores. Each cell gives a count and percentage. No gaps were missing.','', '| Model | Mapping | Houses | Presentation | Correct | Fixed A | Fixed B | Inverted | Tied |','|---|---|---:|---|---:|---:|---:|---:|---:|']
dist=['','## Gemma bare distributions in nats','','Individual statistics pool the two listings. The position component, invariant component, averaged margin and gain have one value per house. Quartiles use linear interpolation.','','| Houses | Measure | Mean | Minimum | First quartile | Median | Third quartile | Maximum |','|---:|---|---:|---:|---:|---:|---:|---:|']
for k,v in d.items():
 m,a,s=k.split('/');n=v['gain']['n']
 for fld,label in [('class1','A first'),('class2','A second'),('both_listings','Pooled'),('class_avg','Averaged')]:
    t=v[fld];z=sum(t.values());assert z==n*(1+(fld=='both_listings'))
    out.append('| '+' | '.join([{'gemma':'Gemma','qwen':'Qwen3.8'}[m],a.replace('swapped','exchanged'),str(n),label]+[f'{t.get(x,0)} ({100*t.get(x,0)/z:.1f}%)' for x in ['correct','fixedA','fixedB','inverted','tied']])+' |')
 if m=='gemma' and a=='bare':
    for key,name in [('O_listings','Response'),('abs_M_listings','Absolute midpoint'),('H_listings','Individual margin'),('abs_position','Position magnitude'),('abs_invariant','Invariant magnitude'),('ensemble','Averaged margin'),('gain','Gain')]:
        dist.append('| '+' | '.join([str(n),name]+[f'{v[key][t]:.4f}' for t in ['mean','min','q1','median','q3','max']])+' |')
(root/'tables.md').write_text('\n'.join(out+dist)+'\n')
