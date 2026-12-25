"""Recover the joint empirical availability pattern from the public practice observations."""
import gzip
import json
from pathlib import Path
def make(folder):
    by_model={}
    for line in gzip.open(folder/'observations.jsonl.gz','rt'):
        r=json.loads(line)
        if r['panel']!='pilot_score' or r['effort']!='none':continue
        _,family,arm,_,hist,_,polarity,_=r['id'].split('_')
        assert arm=='neutral'
        by_model.setdefault(r['model'],{}).setdefault(family,{})[hist+'|'+polarity]=dict(status=r['status'],aligned=r['aligned'],
            candidates=sorted(r['exact_candidate_logprobs']))
    assert all(len(d)==12 and all(len(x)==8 for x in d.values()) for d in by_model.values())
    return by_model
