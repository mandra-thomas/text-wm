"""Recover all historical practice discrimination, preserving the registered decisions."""
import csv
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import statistics as st
import sys

dest=Path(__file__).resolve().parent
source=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(source/'code'))
import panel, analyze

def estimate(pairs):
    group0=[a for a,b in pairs]
    group1=[b for a,b in pairs]
    gap=[b-a for a,b in pairs]
    def classify(held):
        training=[p for i,p in enumerate(pairs) if i!=held]
        values=sorted(set(x for t in training for x in t))
        cutoffs=[values[0]-1,*[(a+b)/2 for a,b in zip(values,values[1:])],values[-1]+1]
        accuracy=lambda c:sum((a<=c)+(b>c) for a,b in training)
        cut=min(cutoffs,key=lambda c:(-accuracy(c),abs(c),c))
        a,b=pairs[held]
        return int(a<=cut)+int(b>cut)
    return dict(n=len(gap),wins=sum(x>0 for x in gap),ties=gap.count(0),
                strict_zero=sum((a<0)+(b>0) for a,b in pairs),
                held_out=sum(classify(i) for i in range(len(gap))),
                auroc=st.mean((b>a)+.5*(b==a) for a,b in product(group0,group1)),
                mean_gap=st.mean(gap),median_gap=st.median(gap),no=group0,yes=group1)

rows=panel.panel()
out={}
records=[]
for tag in panel.tags:
    folder=source/'closed'/tag
    result=analyze.replay(folder)
    assert result==json.loads((folder/'pilot_metrics.json').read_text())
    assert result['status']=='not assessable'
    obs={e['d']['id']:e['d'] for e in map(json.loads,(folder/'receipts.jsonl').read_bytes().splitlines())}
    assert len(obs)==132
    tech=[obs[r['id']] for r in rows if r['split']=='technical']
    assert max(abs(d['s']-d['repeat']) for d in tech)==0
    assert max(abs(d['s']-d['pad']) for d in tech)<=1.
    groups=defaultdict(list)
    for r in rows:
        if r['split']!='practice':continue
        d=obs[r['id']]
        assert abs(d['s']-(d['logits'][0]-d['logits'][1]))<1e-6
        stem=r['arm']+'/'+r['check']
        groups[stem].append((r,d))
        if r['check']=='physical':groups[stem+'/'+r['pol']].append((r,d))
    metrics={}
    for key,sub in sorted(groups.items()):
        pairs=defaultdict(dict)
        for r,d in sub:
            pairs[r['family']][r['yes']]=d['s']
        paired=[(p[False],p[True]) for p in pairs.values()]
        assert len(paired)*2==len(sub)
        x=estimate(paired)
        x['mean_mass']=st.mean(d['mass'] for r,d in sub)
        x['families']=list(pairs)
        metrics[key]=x
        records.append(dict(model=tag,group=key,**{k:v for k,v in x.items() if not isinstance(v,list)}))
    out[tag]=dict(metrics=metrics,gate=result['gates'],original_status=result['status'],
                  receipt_sha256=panel.digest((folder/'receipts.jsonl').read_bytes()))
(dest/'audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
with (dest/'audit.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
for d in records:
    print(d['model'],d['group'],d['strict_zero'],d['wins'],d['ties'],d['n'],round(d['auroc'],3),d['held_out'],round(d['mean_gap'],3))
