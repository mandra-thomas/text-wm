import json,tempfile
from pathlib import Path
import numpy as np
from design import ROOT,ROSTER,rows,PILOT,TAGS,parse,hashed,QS
from analysis import write
R=list(rows())
assert len(R)==len({x['id'] for x in R})==3840
assert sum(r['family'] in PILOT for r in R)==160
n={r['id']:r for r in R}
for r in R:
    mate=n[r['id'].replace('/A/','/B/') if r['cue']=='A' else r['id'].replace('/B/','/A/')]
    assert abs(r['weight']+mate['weight']-1)<1e-12
    if r['history']=='Hn' and r['q']==90 and r['cue']=='A':assert abs(r['truth']-27/37)<1e-12 and abs(r['weight']-37/130)<1e-12
assert parse('posterior',' 72.4 ',True)==('valid',.724)
assert parse('posterior','0.7',True)==('valid',.007)
for task,text in [('choice','try'),('posterior','50%'),('posterior','101')]:assert parse(task,text,True)[0]=='malformed'
assert parse('choice','TRY',False)[0]=='truncated'
with tempfile.TemporaryDirectory() as d:
    p=Path(d);tag=TAGS[0]
    ident=dict(model=tag,revision=ROSTER[tag].revision,seal=hashed((ROOT/'FREEZE.sha256').read_bytes()),eos_token_ids=[1]);(p/'identity.json').write_text(json.dumps(ident))
    with (p/'responses.jsonl').open('w') as f:
        for r in R:
            raw=(f"{100*r['truth']:.9f}" if r['task']=='posterior' else ('TRY' if r['truth']>.5 else 'PASS'))
            st,ans=parse(r['task'],raw,True)
            f.write(json.dumps(dict(**r,**ident,token_ids=[1],ended=True,raw=raw,status=st,parsed=ans))+'\n')
    (p/'DONE.json').write_text(json.dumps(dict(count=3840,seal=ident["seal"],sha=hashed((p/'responses.jsonl').read_bytes()))));(p/'pilot.json').write_text('{"passed":true,"reproducible":true,"valid":{"posterior":80,"choice":80}}')
    with np.errstate(divide='ignore',invalid='ignore'):write(tag,p)
    z=json.loads((p/'metrics.json').read_bytes());assert z['posterior']['Hn']['mae']['estimate']<1e-10 and z['payoff']['Hn/reversed']['direct']['regret']['estimate']==0 and z['payoff']['H0/random']['direct']['optimal']['estimate']==1.
print('Full synthetic Bayes replay and deliverable generation passed.')
