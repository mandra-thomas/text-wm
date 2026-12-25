"""Independent structural validation and known-response tests, entirely offline."""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import json
import math
import tempfile
import hashlib
import argparse
import numpy as np
import analyze
import panels


def posterior(cell):
    kind,_,q,other,companion,focal,*_,truth=cell
    if kind=='settled':
        return Fraction(truth)
    def likelihood(name,k):
        if name=='withheld':
            return 1,1
        if name=='target':
            return k,10-k
        return 10-k,k
    a,b=likelihood(focal,q)
    c,d=likelihood(companion,other)
    return Fraction(a*c,a*c+b*d)


def simulated(row,change=False):
    p=posterior(row['cell'])
    kind,role,q,r,companion,focal,style,rule,shown,code,truth=row['cell']
    if change and q==1 and role=='objective':
        p=1-p
    prob=float(min(max(p,Fraction(1,1000)),Fraction(999,1000)))
    if code:
        prob=1-prob
    candidates=[dict(token=k,bytes=list(k.encode()),logprob=math.log(v)) for k,v in [('P',prob),('Q',1-prob)]]
    # Resolve exact ties by returning P irrespective of mapping.
    chosen=candidates[int(prob<.5)]
    top=[dict(chosen,top_logprobs=candidates)]
    return dict(row,result=dict(status='completed',model='fixture',effort='none',text=chosen['token'],logprobs=top))


def exercise(panels_by_name,change):
    with tempfile.TemporaryDirectory() as folder:
        paths=[]
        for name,rows in panels_by_name.items():
            path=Path(folder)/(name+'.jsonl')
            path.write_bytes(panels.encoded(simulated(row,change) for row in reversed(rows)))
            paths.append(path)
        report=analyze.run(paths)
        assert report['gate']==dict(score=True,behavior=True)
        for channel in ('score','normalized','behavior'):
            get=report[channel]['estimates']
            assert report[channel]['directional_pattern']==change
            assert report[channel]['carrier_and_order_agreement']==change
            for c in ('objective','notice'):
                sign=1 if change and c=='objective' else -1
                amount=dict(score=math.log(81),normalized=.8,behavior=1)[channel]
                for label in ('','/heldout8','/other24'):
                    assert np.allclose(get[f'{c}/r1/withheld/target_minus_alternative'+label]['mean_bounds'],sign*amount)
            assert np.allclose(get['role_gap/r5/withheld/target_minus_alternative']['mean_bounds'],0)
        return len(get)


def only_ambiguity(panels_by_name):
    row=simulated(panels_by_name['role_pilot'][0])
    r=row['result']
    rec=r['logprobs'][0]
    original=analyze.readout(row)['score'][0]
    rec['top_logprobs']=[dict(t) for t in rec['top_logprobs'] if t['token']==r['text']]
    assert analyze.readout(row)['score'][0]<=original<=analyze.readout(row)['score'][1]
    rec['top_logprobs'].append(dict(token='\\xe2\\x80',bytes=[226,128],logprob=-30))
    assert analyze.readout(row)['aligned']
    rec['top_logprobs'][-1].update(token='P')
    assert not analyze.readout(row)['aligned']
    r['status']='truncated'
    assert analyze.readout(row)['behavior']==(0,1)
    failed=[simulated(x) for x in panels_by_name['role_pilot']]
    for record in failed:
        record['result']['status']='truncated'
        record['measurement']=analyze.readout(record)
    assert analyze.technical(failed)['gate']==dict(score=False,behavior=False)


def verify(existing=None):
    for entry in (panels.ROOT/'initial.sha256').read_text().splitlines():
        digest,name=entry.split('  ',1)
        assert panels.sha((panels.ROOT/name).read_bytes())==digest
    generated=panels.produce()
    for name,items in generated.items():
        assert items==panels.load(name)
    messages=set()
    paired=defaultdict(dict)
    for name,items in generated.items():
        for r in items:
            assert Fraction(r['truth'])==posterior(r['cell'])
            assert r['message_sha256'] not in messages
            messages.add(r['message_sha256'])
            if r['split']=='dev' and r['cell'][0]=='main':
                cell=r['cell']
                paired[r['unit'],*cell[2:]][cell[1]]=r['messages'][1]['content'].splitlines()
    for pair in paired.values():
        a,b=pair['objective'],pair['notice']
        edits=[(x,y) for x,y in zip(a,b,strict=True) if x!=y]
        assert len(edits)==1 and ' is designated as ' in edits[0][0]
        assert edits[0][0].split(' is designated as ')[0]==edits[0][1].split(' is designated as ')[0]
    previous=set()
    if existing:
        for folder in ('worlds','house'):
            for file in sorted((existing/folder/'manifests').glob('*.jsonl')):
                for line in file.read_bytes().splitlines():
                    previous.add(panels.stimuli.canonical(json.loads(line)['messages']))
        assert len(previous)>=11658 and not previous.intersection(messages)
    for change in (False,True):
        n=exercise(generated,change)
    only_ambiguity(generated)
    return dict(unique_prompts=len(messages),independent_posteriors=len(messages),exact_role_only_pairs=len(paired),
                original_prompt_count=len(previous) if previous else None,
                overlaps=len(previous & messages) if previous else None,metrics_per_channel=n,
                identity_control='pass',injected_reversal='pass',censoring='pass',api_calls=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--existing',type=Path)
    print(json.dumps(verify(p.parse_args().existing),indent=2))
