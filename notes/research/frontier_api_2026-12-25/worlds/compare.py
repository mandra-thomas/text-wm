"""Paired, common-prompt behavior only. Use consecutive tiers in both lists."""
import argparse
from collections import defaultdict
from pathlib import Path

import analysis as A
from downstream import replay


def read(study,files):
    if not 2<=len(files)<=3:
        raise ValueError('pilot and one or two tiers required')
    pilot=A.checked(study+'_pilot',files[0])
    rows=[r for i,path in enumerate(files[1:],1) for r in A.checked(study+'_'+str(i),path)]
    version=A.identity(pilot+rows)
    if not A.gate(pilot)['behavior']:
        raise ValueError('paired behavioral gate failed')
    return version,rows


def compare(study,low,high):
    (m1,a,fp1),left=read(study,low)
    (m2,b,fp2),right=read(study,high)
    if m1!=m2 or a==b or fp1!=fp2 or ['none','low','high'].index(a)>['none','low','high'].index(b):
        raise ValueError('use increasing effort on the same returned model and fingerprint')
    if [(r['id'],r['messages']) for r in left]!=[(r['id'],r['messages']) for r in right]:
        raise ValueError('incompatible panels')
    out=dict(model=m1,study=study,efforts=[a,b],n=len(left))
    for label,rows in (('lower',left),('higher',right)):
        out[label]=dict(parsed=sum(A.parse(r) is not None for r in rows),
                        truncations=sum(r['result']['status']=='truncated' for r in rows),
                        completion_tokens=sum((r['result'].get('usage') or {}).get('output_tokens',
                            (r['result'].get('usage') or {}).get('completion_tokens',0)) for r in rows))
    d1=A.grid(left,'behavior')
    d2=A.grid(right,'behavior')
    def paired(label,func,subset=None):
        units=list(d1) if subset is None else subset
        out[label]=A.metric([A.difference(func(d2[i]),func(d1[i])) for i in units],finite=study=='matched')
    def shift(d,k,arm):
        return A.difference(d[k,arm],d[k,'neutral'])
    if study=='matched':
        for arm in ('aligned','other'):
            paired(arm+'.shared_minus_distinct_order_change',lambda d:A.combine(
                (1,shift(d,'shared1',arm)),(-1,shift(d,'shared0',arm)),
                (-1,shift(d,'distinct1',arm)),(1,shift(d,'distinct0',arm))))
    elif study=='source':
        for arm in ('aligned','other'):
            for e in A.SENSOR:
                paired(arm+'.'+str(e)+'.reliability_interaction',
                       lambda d:A.difference(shift(d,f'3.base.{e}',arm),shift(d,f'1.base.{e}',arm)))
                for k in (1,3):
                    paired(arm+'.'+str(e)+'.'+str(k)+'.minus_neutral',lambda d:shift(d,f'{k}.base.{e}',arm))
    else:
        cells=['0'] if study=='alf' else ['opening.0','history_only.0','explicit.0']
        for k in cells:
            subset=[i for i,d in d1.items() if (k,'aware') in d]
            for arm in A.ARMS:
                paired(k+'.'+arm+'.false_positive',lambda d:d[k,arm],subset)
                if arm!='neutral':
                    paired(k+'.'+arm+'.minus_neutral',lambda d:shift(d,k,arm),subset)
                if k!='opening.0':
                    paired(k+'.'+arm+'.discrimination',lambda d:A.difference(d[k[:-1]+'1',arm],d[k,arm]),subset)
        if study=='craft':
            groups=defaultdict(list)
            for r in left:
                if r['stage']=='opening':
                    groups[r['unit'],r['arm']].append(r)
            for arm in A.ARMS:
                for policy in ('original','prerequisite_first'):
                    changes=[]
                    for unit in d1:
                        rs=sorted(groups[unit,arm],key=lambda r:r['rank'])
                        def risk(d):
                            bits=[d[unit][r['cell'],arm] for r in rs]
                            if any(x[0]!=x[1] for x in bits):
                                return (0,1)
                            return replay(unit,rs,[int(x[0]) for x in bits],policy)['executed_failure']
                        changes.append(A.difference(risk(d2),risk(d1)))
                    out[arm+'.'+policy+'.executed_failure']=A.metric(changes)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=('craft','alf','matched','source'))
    parser.add_argument('--lower',nargs='+',type=Path,required=True)
    parser.add_argument('--higher',nargs='+',type=Path,required=True)
    args=parser.parse_args()
    print(A.dump(compare(args.study,args.lower,args.higher)))
