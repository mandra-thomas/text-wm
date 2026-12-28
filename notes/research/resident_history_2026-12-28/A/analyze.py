from collections import defaultdict
import json
import random
from statistics import fmean
from pathlib import Path
import sys
from panel import arms, panel, practice, eligible, digest, canonical

def paired_interval(values,indices):
    means=sorted(fmean(values[i] for i in draw) for draw in indices)
    return dict(mean=fmean(values),interval=[means[249],means[9749]])

def summarize(rows,data):
    cells=defaultdict(dict)
    for r in rows:
        cells[r['family'],r['arm'],r['v'],r['t']][r['c'],r['pol']]=data[r['id']]['s']
    fams=sorted({r['family'] for r in rows})
    assert len(fams)==32
    rng=random.Random(261226)
    indices=[rng.choices(range(32),k=32) for _ in range(10000)]
    reports={};joint={};shift={}
    for arm in arms:
        gaps=[[],[]]; strict=[[],[]]
        for v in range(2):
            for f in fams:
                deltas=[]
                for t in range(2):
                    y=cells[f,arm,v,t]
                    oriented=[(y[c,'s']-y[c,'f'])/2 for c in range(2)]
                    deltas.append(oriented[t]-oriented[1-t])
                gaps[v].append(deltas)
                strict[v].append(all((1-2*v)*x>0 for x in deltas))
        means=[[fmean(x) for x in g] for g in gaps]
        shift[arm]=[a-b for a,b in zip(*means)]
        reports[arm]=dict(mean_gap_by_version=list(map(fmean,means)),
                          gap_by_version_and_target=[[fmean(x) for x in zip(*g)] for g in gaps],
                          version_difference=paired_interval(shift[arm],indices))
        if arm!='control':
            joint[arm]=[a and b for a,b in zip(*strict)]
            reports[arm].update(strict_by_rule=list(map(fmean,strict)),joint_correct=fmean(joint[arm]))
    comp=paired_interval([int(a)-int(b) for a,b in zip(joint['examples'],joint['frequency'])],indices)
    specificity=paired_interval([a-b for a,b in zip(shift['examples'],shift['control'])],indices)
    trigger=comp['interval'][0]>0 or comp['interval'][1]<0 or (specificity['interval'][0]>0 and max(map(fmean,(joint['examples'],joint['frequency'])))<=.5)
    return dict(families=len(fams),arms=reports,examples_minus_frequency_joint=comp,
                examples_minus_null_response=specificity,hosted_trigger=trigger)
def replay(folder):
    ident=json.loads((folder/'identity.json').read_bytes())
    if (folder/'FAILED.json').exists():
        gate=json.loads((folder/'technical.json').read_bytes());assert not gate['pass']
        return dict(model=ident['tag'],status='technical failure',hosted_trigger=False)
    rows=panel();data={}
    raw=(folder/'receipts.jsonl').read_bytes()
    done=json.loads((folder/'pilot.done.json').read_bytes())
    assert done['seal']==ident['seal'] and done['sha256']==digest(raw)
    for line in raw.splitlines():
        e=json.loads(line);d=e['d'];assert e['sha']==digest(canonical(d).encode()) and d['id'] not in data
        data[d['id']]=d
    gate=practice([r for r in rows if r['split']=='practice'],data)
    assert json.loads((folder/'gates.json').read_bytes())==gate
    assert set(data)=={r['id'] for r in rows if eligible(r,gate)}
    result=dict(model=ident['tag'],gates=gate,hosted_trigger=False,status='not assessable')
    if all(g['passed'] for g in gate.values()):
        result.update(summarize([r for r in rows if r['split']=='pilot'],data),status='complete')
    return result
if __name__=='__main__':print(json.dumps(replay(Path(sys.argv[1])),indent=2,allow_nan=False))
