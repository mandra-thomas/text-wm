"""Retrospective original-eight fit. Reads no additional-family observations."""
from pathlib import Path
import json,hashlib,sys

ARMS=('original','sham','table','posterior','both','repeat')
MODEL='deepseek-v4-pro'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def prep(root):
    src=root/'reliability_interventions'/'live'/MODEL/'none'
    file=src/'hetero_score_core8.observations.json'
    assert json.loads((src/'hetero_score_pilot.summary.json').read_bytes())['gate']['score']
    data=json.loads(file.read_bytes())
    assert len(data)==384 and len(set(r['id'] for r in data))==384
    gains={}
    for r in data:
        family=int(r['family'].split('-')[1])
        key=r['treatment'],family,r['level'],r['cue']
        gains.setdefault(key,{})[r['readout']]=r['odds']
    fitted={}
    for t in ARMS:
        points=[]
        for i in range(8):
            for l in (-2,2):
                for c in 'AB':
                    pair=gains[t,i,l,c]
                    score=(pair['s']-pair['f'])/2
                    points.append((score,1 if (c=='A')==(l==2) else -1))
        def gain(x):return sum(d for z,d in points if z>x)
        choices=sorted(set(z for z,d in points),key=lambda z:(-gain(z),abs(z),z))
        x=choices[0]
        fitted[t]=dict(cutoff=x if gain(x)>0 else None,net_correct_splits=gain(x),
                       development_value=.5+gain(x)/80,optimal_candidates=[v for v in choices if gain(v)==gain(x)])
    return dict(original8_sha256=sha(file),common_increasing=fitted)
if __name__=='__main__':
    print(json.dumps(prep(Path(sys.argv[1])),sort_keys=True,indent=2,allow_nan=False))
