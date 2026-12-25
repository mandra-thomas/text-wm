"""Reconcile two fixed, first-position technical screens without any provider calls."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
MODELS=('deepseek-flash','deepseek-v4-pro')


def classify(entry):
    raw=bytes(entry['bytes'])
    spelling=entry['token']
    if raw==spelling.encode('utf-8'):
        return 'exact'
    if raw in (b'Yes',b'No') or spelling in ('Yes','No'):
        return 'candidate_mismatch'
    try:
        raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        if exc.reason!='unexpected end of data':
            return 'other'
        if spelling.lower()==''.join('\\x%02x'%x for x in raw):
            return 'escaped_incomplete_utf8' if len(raw)==2 and len(spelling)==8 else 'other_escape'
    return 'other'


def project(root):
    sys.path.insert(0,str(root/'house'))
    import measure
    path=root/'house/manifests/smoke_score.jsonl'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    payload={'manifest_sha256':digest,'panels':{}}
    for model in MODELS:
        file=root/'receipts'/model/'none/smoke_score.jsonl'
        rows=measure.checked([('smoke_score',file)])
        assert len(rows)==12
        data=[]
        for row in rows:
            result=row['result']
            assert result['model']==model and result['effort']=='none'
            assert result['status']=='completed' and result['settings']['top_logprobs']==20
            first=result['logprobs'][0]
            assert classify(first)=='exact' and result['text'].startswith(first['token'])
            top=first['top_logprobs']
            assert len({bytes(t['bytes']) for t in top})==len(top)==20
            assert all(-9999<t['logprob']<=0 for t in top)
            audit=Counter(classify(t) for t in top)
            seen={t['token']:t['logprob'] for t in top if t['token'] in ('Yes','No') and classify(t)=='exact'}
            assert len(seen)==2 and abs(first['logprob']-seen[first['token']])<1e-9
            mass=math.fsum(math.exp(t['logprob']) for t in top)
            assert mass<=1.0001
            frozen=measure.first(row)
            assert frozen['reason'] in ('ok','byte_mismatch')
            data.append({'other_spellings':dict(audit),'frozen':frozen['reason'],
                         'yes_logprob':seen['Yes'],'no_logprob':seen['No'],
                         'returned_mass':mass,'candidate_emission_match':True})
        payload['panels'][model]={'frozen_pass':measure.scoregate(rows,'smoke_score')['pass'],'rows':data}
    return payload


def analyze(payload):
    reports={}
    for model in MODELS:
        panel=payload['panels'][model]
        rows=panel['rows']
        assert len(rows)==12
        reported=Counter()
        align=Counter(row['frozen'] for row in rows)
        mass=[]
        discrepancies=[]
        for row in rows:
            spelling=Counter(row['other_spellings'])
            assert set(spelling)<={'exact','escaped_incomplete_utf8'} and sum(spelling.values())==20
            assert (spelling['escaped_incomplete_utf8']>0)==(row['frozen']=='byte_mismatch')
            assert row['candidate_emission_match']
            reported.update(spelling)
            y,n=row['yes_logprob'],row['no_logprob']
            assert all(-9999<v<=0 for v in (y,n))
            with localcontext() as ctx:
                ctx.prec=50
                py,pn=Decimal(str(y)).exp(),Decimal(str(n)).exp()
                odds=float((py/pn).ln())
                mass.append(float(py+pn))
                assert mass[-1]<=row['returned_mass']+1e-12<=1.00010001
                discrepancies.append(abs(odds-(y-n)))
        assert panel['frozen_pass']==(align['ok']>=10)
        reports[model]=dict(scheduled=12,completed=12,returned_alternatives=sum(reported.values()),
            verified_emissions=12,frozen_aligned=align['ok'],frozen_gate_pass=panel['frozen_pass'],
            rows_with_mismatch=align['byte_mismatch'],escaped_two_byte_alternatives=reported['escaped_incomplete_utf8'],
            validated_candidate_pairs=12,median_unconditional_candidate_mass=statistics.median(mass),
            max_abs_log_odds_difference=max(discrepancies))
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-root',type=Path,help='Optionally rebuild from authorized campaign receipts')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    if args.local_root:
        data=project(args.local_root.resolve())
        (args.out/'evidence.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    else:
        data=json.loads((HERE/'evidence.json').read_bytes())
    (args.out/'metrics.json').write_text(json.dumps(analyze(data),indent=2,sort_keys=True)+'\n')
