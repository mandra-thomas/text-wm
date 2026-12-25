"""Reduce authorized local ledger entries to public aggregate statistics without transmitting requests."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime,timezone
import json
from math import ceil
from pathlib import Path
import sqlite3


def stats(numbers):
    z=sorted(numbers)
    return dict(n=len(z),total=sum(z),mean=sum(z)/len(z),p50=z[ceil(.5*len(z))-1],p90=z[ceil(.90*len(z))-1],maximum=max(z))


def summarize(root):
    stems={k:v[1] for k,v in json.loads((root/'transport/approved.json').read_bytes()).items()}
    panels={v:k for k,v in stems.items()}
    db=sqlite3.connect((root/'state/ledger.sqlite3').as_uri()+'?mode=ro',uri=True)
    db.execute('BEGIN')
    usage=defaultdict(lambda:defaultdict(list))
    charges=defaultdict(Counter)
    for provider,model,effort,stage,pin,charge,raw in db.execute('select provider,model,effort,stage,manifest,charge,result from requests order by rowid'):
        charges[provider]['attempts']+=1
        charges[provider]['liability_nd']+=charge
        if not raw:
            charges[provider]['unsettled']+=1
            continue
        r=json.loads(raw)
        charges[provider]['estimate_nd']+=round(r.get('cost_usd',0)*1e9)
        u=r.get('usage')
        if not u or stage not in ('capability','pilot'):
            continue
        m=model+'/'+effort
        stem=panels.get(pin,'unclassified')
        for suffix in ['all',stage,stem]:
            data=usage[m+'/'+suffix]
            data['input'].append(u.get('input_tokens',u.get('prompt_tokens')))
            data['output'].append(u.get('output_tokens',u.get('completion_tokens')))
            data['reasoning'].append((u.get('output_tokens_details') or u.get('completion_tokens_details') or {}).get('reasoning_tokens',0))
            data['cached'].append((u.get('input_tokens_details') or {}).get('cached_tokens',u.get('prompt_cache_hit_tokens',0)))
            data['truncated'].append(int(r['status']=='truncated'))
    for provider,charge in db.execute('select provider,charge from legacy'):
        charges[provider]['liability_nd']+=charge
    for provider,charge in db.execute('select provider,sum(remaining) from pools group by provider'):
        charges[provider]['liability_nd']+=charge
    db.close()
    quals={}
    for provider,record in json.loads((root/'status.json').read_bytes())['providers'].items():
        for model,md in record['models'].items():
            for effort,ed in md['efforts'].items():
                quals[model+'/'+effort]=ed['qualified']
    screens={}
    for f in sorted((root/'analysis').glob('*/*/smoke_score.json')):
        d=json.loads(f.read_bytes())
        screens[f.parent.parent.name+'/'+f.parent.name]={k:d[k] for k in ('pass','scheduled','aligned','exact','alignment') if k in d}
    return dict(technical_score_screen=screens,as_of_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),qualification=quals,accounting=charges,
                distributions={k:{f:stats(x) for f,x in vals.items()} for k,vals in usage.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    print(json.dumps(summarize(p.parse_args().campaign.resolve()),indent=2,sort_keys=True))
