"""Paired, higher-minus-lower effort comparison of eligible generated answers only."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import analyze
import panels


def comparison(lower,higher):
    if len(lower)!=len(higher) or not 3<=len(lower)<=4:
        raise ValueError('matched main stages required')
    left,right=analyze.run(lower),analyze.run(higher)
    if left['model']!=right['model'] or left['effort'] not in ('low','none') or right['effort']!='high':
        raise ValueError('same model and ordered settings required')
    result=dict(model=left['model'],lower_effort=left['effort'],higher_effort=right['effort'],
                counts={r['effort']:r['summary'] for r in (left,right)})
    if not all(r['gate']['behavior'] for r in (left,right)):
        return dict(result,status='not assessable')
    paired=[]
    for stem,p,q in zip(panels.STEMS[1:],lower[1:],higher[1:]):
        for a,b in zip(analyze.checked(stem,p),analyze.checked(stem,q),strict=True):
            if a['id']!=b['id'] or a['messages']!=b['messages']:
                raise ValueError('unmatched stimulus')
            if a['result'].get('fingerprint')!=b['result'].get('fingerprint'):
                raise ValueError('fingerprint changed')
            pair=analyze.diff(b['measurement']['behavior'],a['measurement']['behavior'])
            paired.append(dict(a,measurement={'behavior':pair}))
    estimates=analyze.curves(paired,'behavior')['estimates']
    return analyze.finite(dict(result,status='assessable',higher_minus_lower=estimates))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lower',nargs='+',required=True,type=Path)
    cli.add_argument('--higher',nargs='+',required=True,type=Path)
    args=cli.parse_args()
    print(json.dumps(comparison(args.lower,args.higher),sort_keys=True,allow_nan=False,indent=2))
