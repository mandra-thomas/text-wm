"""Create a numeric projection from a local pilot, or verify it without private files."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import first_extension as first

HERE=Path(__file__).resolve().parent


def project(root):
    sys.path.insert(0,str(root/'house'))
    import measure
    rows=first.pilot(root/'receipts/deepseek-flash/none/pilot_score.jsonl',root)
    frozen=measure.scoregate(rows,'pilot_score')
    assert not frozen['pass'] and frozen['aligned']==frozen['exact']==95
    observations=[]
    for i,r in enumerate(rows):
        result=r['result']
        current=first.position(result)
        old=measure.first(r)
        same=old['aligned'] and old['seen']=={'Yes':current['yes_logprob'],'No':current['no_logprob']}
        assert same==(result['status']=='completed')
        u=result['usage']
        observations.append(dict(index=i,family=int(r['family'].split('-')[1]),hist=r['hist'],readout=r['readout'],
            completion_tokens=u['completion_tokens'],reasoning_tokens=u['completion_tokens_details']['reasoning_tokens'],
            cut_at_limit=result['status']=='truncated',unchanged_exact=bool(same),
            first_candidate=result['logprobs'][0]['token'] in ('Yes','No'),**current))
    return dict(pilot_sha256=first.PILOT,validation_sha256=first.PIN,original_gate_passed=False,
                frozen={k:frozen[k] for k in ['aligned','exact','settled_success','settled_failure','use_evidence']},
                revised=first.summary(rows),observations=observations)


def verify(data):
    first.require(data['pilot_sha256']==first.PILOT and data['validation_sha256']==first.PIN)
    first.require(data['original_gate_passed'] is False)
    rows=data['observations']
    first.require(len(rows)==96 and [x['index'] for x in rows]==list(range(96)))
    first.require({(x['family'],x['hist'],x['readout']) for x in rows}==
                  {(f,h,p) for f in range(12) for h in ('H0','Hn','Hf','Hs') for p in ('s','f')})
    cut=[x for x in rows if x['cut_at_limit']]
    first.require(len(cut)==1 and cut[0]['completion_tokens']==32 and not cut[0]['first_candidate'])
    first.require(all(x['reasoning_tokens']==0 and x['unchanged_exact']!=x['cut_at_limit'] for x in rows))
    for x in rows:
        y,n=x['yes_logprob'],x['no_logprob']
        first.require(x['odds']==y-n and abs(x['mass']-min(1.,math.exp(y)+math.exp(n)))<1.e-12)
        first.require(0<=x['max_disagreement']<1.e-9)
    for stage in ('frozen','revised'):
        usable=[r for r in rows if stage=='revised' or not r['cut_at_limit']]
        q={(r['family'],r['hist'],r['readout']):r['odds'] for r in usable}
        def contrast(f,h,p):
            return q.get((f,h,p))
        def direction(a,b,p):
            return sum((f,a,p) in q and (f,b,p) in q and q[f,a,p]-q[f,b,p]>1 for f in range(12))
        evidence=0
        for f in range(12):
            a,b,c,d=[contrast(f,h,p) for h in ('H0','Hn') for p in ('s','f')]
            evidence+=int(None not in (a,b,c,d) and a-b>c-d)
        result=data[stage]
        first.require((result['exact'],result['settled_success'],result['settled_failure'],result['use_evidence'])==
                      (len(q),direction('Hs','Hf','s'),direction('Hf','Hs','f'),evidence))
    first.require(data['revised']['median_mass_lower']==statistics.median(x['mass'] for x in rows))
    return dict(unchanged=95,recovered_first_positions=1,original_gate_passed=False,
                validation_evidence_included=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path)
    args=parser.parse_args()
    path=HERE/'pilot_audit.json'
    data=project(args.project.resolve()) if args.project else json.loads(path.read_bytes())
    print(json.dumps(verify(data),sort_keys=True))
    if args.project:
        path.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
