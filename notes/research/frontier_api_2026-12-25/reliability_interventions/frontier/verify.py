"""Independent checks of the new family algebra. No import of the estimator."""
from pathlib import Path
from itertools import product
from math import isclose
import json, subprocess
import numpy as np
out=json.loads(Path(__file__).with_name('decomposition.json').read_text())
def get(k):
    return json.loads(subprocess.check_output(['git','show',out['revision']+':notes/research/frontier_api_2026-12-25/'+k]))
def check(x,msg):
    if not x:raise ValueError(msg)
def compare(a,b):
    check(np.allclose(a,b,rtol=0,atol=1e-12),'numeric mismatch')
n=0
for key,z in out['house'].items():
    for j,pairs in enumerate(z['feasible_gap_pairs']):
        opts=[]
        for x,y in pairs:
            switch=(x-y)/2
            residual=(x+y)/2
            positive={-1:.3,0:.5,1:.7}[x]
            reversal={-1:.7,0:.5,1:.3}[y]
            opts.append(dict(B=residual,R=switch,M=min(x,-y),joint=int(x==1 and y==-1),
                 positive_value=positive,reversed_value=reversal,worst_value=min(positive,reversal),
                 average_value=(positive+reversal)/2))
        for name in opts[0]:
            v=[w[name]for w in opts]
            compare([min(v),max(v)],z['family_bounds'][name][j])
        n+=1
p=get('selective_reasoning/source/paired_scores.json')['cells']
t=out['flash_poster']['family_bounds']
for i in range(16):
    # Inspect every endpoint of the posterior score box. Margin is monotone in each input.
    options=[]
    for a,b,c,d in product(*(p[s][i]for s in ('helpful_A','helpful_B','reversed_A','reversed_B'))):
        fixed_hi=a-d;fixed_lo=c-b
        offset=(fixed_hi+fixed_lo)/2
        response=(a+d-b-c)/2
        margin=response-abs(offset)
        options.append(dict(B=offset,R=response,M=margin,J_higher=fixed_hi,J_lower=fixed_lo,joint=int(a>b and c<d)))
    for name in options[0]:
        v=[w[name]for w in options]
        compare([min(v),max(v)],t[name][i])
check(n==168,'family roster')
print('Verified feasible-gap decompositions and utility on',n,'quartets and poster corner extrema on 16 paired score boxes.')
