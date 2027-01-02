"""Replay the matched Gemma comparison from three released numeric batches."""
from pathlib import Path
import gzip, json
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
def load(path):
    with gzip.open(D/path) as stream:
        return json.load(stream)
old,controls=load('../strict_replication_01/part-05.json.gz')
new,simple=load('part-14.json.gz')
assert old['model']==new['model']=='gemma' and old['question']=='q2'
prior=[v for v in load('../overnight_01/wording/observations.json.gz') if v['p'].startswith('q2') and v['f']=='table']+controls
def pair(v):
    return tuple(v.get(k) for k in ('h','p','f','l','x','r','d','m','perm'))
a={pair(v):v for v in prior}
b={pair(v):v for v in simple}
assert len(a)==len(b)==len(prior)==len(simple)==1280 and set(a)==set(b)
assert all(v['kind']=='literal' and v['y'] in (-1,1) for v in simple+prior)
def group(v):
    if v['p']=='q2h1':
        return 'Agreement' if v['m']==v['r'] else 'Conflict'
    return {'q2b':'Bare','q2f':'Filler','q2u':'Unrelated'}[v['p']]
weights=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
out={}
for g in ['Bare','Filler','Unrelated','Agreement','Conflict']:
    keys=[k for k in a if group(a[k])==g]
    n=len(keys)
    wins=Counter()
    blocks=[0]*16
    for k in keys:
        ok1=a[k]['y']==a[k]['r']
        ok2=b[k]['y']==b[k]['r']
        wins[ok1,ok2]+=1
        blocks[a[k]['h']//4]+=int(ok2)-int(ok1)
    assert set(Counter(a[k]['h']//4 for k in keys).values())=={n//16}
    out[g]=dict(n=n,both=wins[True,True],repaired=wins[False,True],lost=wins[True,False],neither=wins[False,False],change=sum(blocks)/n,interval=np.quantile(weights@blocks/n,[.025,.975]).tolist(),net_by_house=blocks)
assert out['Conflict']['repaired']==250 and out['Unrelated']['repaired']==24 and sum(r['lost']+r['neither'] for r in out.values())==0
(D/'gemma_display.json').write_text(json.dumps(out,indent=2)+'\n')
text=['# Gemma recovered every conflict choice when the two counts for each code appeared together','','Gemma 4 31B made 1,280 immediate choices on each of two presentations. The original table grouped counts by box contents. The revised display put each code on its own line with its occupied and empty frequencies side by side. The statistical relation, question, response options, house, action and dictionary were held fixed. Both conditions used greedy FP32 decoding with reasoning disabled. All answers were literal X or Y.','','| Condition | Original correct | Revised correct | Errors repaired | Correct answers lost | Gain in points [95% interval] |','|---|---:|---:|---:|---:|---:|']
for g,z in out.items():
    lo,hi=z['interval']
    text.append(f"| {g} | {z['both']+z['lost']}/{z['n']} | {z['both']+z['repaired']}/{z['n']} | {z['repaired']} | {z['lost']} | {100*z['change']:.1f} [{100*lo:.1f}, {100*hi:.1f}] |")
text+=['','All 16 houses had perfect bare accuracy in both conditions. In each house the revised display repaired between 14 and 16 of the 16 conflict choices. Target-directed switches fell from 250 of 256 to zero. The two displays therefore give different conclusions about interference on the same material. This is a boundary on the original finding. Grouping, wording, length and position changed together, so the comparison cannot isolate a single causal feature or establish how the model computed its answers.','','This paired transition analysis is retrospective. The [simplified display](plan.md) was selected on separate bare development houses before evaluation. Accuracy changes use 10,000 paired resamples of the 16 intact house and code blocks with seed 291529. Zero-width intervals reflect identical observed changes across sampled houses. See [all models](report.md), [house-level changes](gemma_display.json) and [replay code](gemma_display.py).']
(D/'gemma_display.md').write_text('\n'.join(text)+'\n')
