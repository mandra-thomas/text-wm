"""Paired Gemma choices, full population first. No text, network or inference."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, gzip, json, itertools
import numpy as np
import sys
D=Path(sys.argv[1]).resolve() if __name__=='__main__' and len(sys.argv)>1 else Path(__file__).resolve().parent
def load(f):return json.load(gzip.open(f))
def write(f,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (D/f).open('w') as out:
        w=csv.DictWriter(out,fields,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def historical():
    for name in ['gemma','controls']:
        for v in load(D.parent/'open_31'/name/'observations.json.gz'):
            if v['p'] in ['q1b','q1u','q1h1']:
                yield dict(h=v['h'],f=v['f'],l=v['l'],x=v['x'],r=v['r'],d=v['d'],u=v['perm'],m=v['m'],y=v['y'],kind=v['kind'],den=20,q=900)
def key(v):
    return tuple(v[j] for j in ['h','f','l','x','r','d','m','u'])
def condition(k):
    if not k[5]:return 'bare'
    if not k[6]:return 'unrelated'
    return 'agreement' if k[4]==k[6] else 'conflict'
def bare(k,r):return (*k[:4],r,0,0,None)
def ok(d,k):return d[k]==k[4]
def both(d,k):return all(ok(d,bare(k,r)) for r in (-1,1))
def stats(pairs):
    totals=defaultdict(lambda:np.zeros(2))
    for h,v in pairs:totals[h]+=v,1
    if not totals:return dict(blocks=0,n=0,mean=None)
    z=np.stack([totals[h] for h in sorted(totals)])
    n=len(z);vals=z[:,0]/z[:,1]
    boot=np.random.default_rng(291529).multinomial(n,[1/n]*n,10000)@z
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    return dict(blocks=n,n=len(pairs),mean=z[:,0].sum()/len(pairs),low=lo,high=hi,
        omit_min=(vals.sum()-vals.max())/(n-1) if n>1 else None,
        omit_max=(vals.sum()-vals.min())/(n-1) if n>1 else None)
def compare(a,b,meta,changes):
    keys=a.keys() & b.keys()
    if not keys:return
    for subset in ['all','both_bare_twice']:
        cells=defaultdict(list)
        for k in sorted(keys):
            if subset!='all' and not (both(a,k) and both(b,k)):continue
            cells[condition(k)].append(k)
        for c,kk in cells.items():
            pairs=[(k[0],int(ok(b,k))-int(ok(a,k))) for k in kk]
            lost=sum(ok(a,k) and b[k]!=None and not ok(b,k) for k in kk)
            gain=sum(ok(b,k) and a[k]!=None and not ok(a,k) for k in kk)
            valid=[k for k in kk if None not in (a[k],b[k])]
            retained=sum(ok(a,k) and ok(b,k) for k in kk)
            row=dict(**meta,subset=subset,condition=c,prior_correct=sum(ok(a,k) for k in kk),
                     later_correct=sum(ok(b,k) for k in kk),lost_to_wrong=lost,gained_from_wrong=gain,
                     lost_to_invalid=sum(ok(a,k) and b[k] is None for k in kk),
                     gained_from_invalid=sum(ok(b,k) and a[k] is None for k in kk),
                     retained=retained,both_valid=len(valid),valid_change=(gain-lost)/len(valid) if valid else None,**stats(pairs))
            changes.append(row)
        for control in ['bare','unrelated']:
            if not cells['conflict'] or not cells[control]:continue
            # Compare whole matched settings after averaging permutations and orders within each arm.
            def collapse(c):
                out=defaultdict(list)
                for k in cells[c]:out[k[:5]].append(int(ok(b,k))-int(ok(a,k)))
                return {k:np.mean(z) for k,z in out.items()}
            x,y=collapse('conflict'),collapse(control)
            assert x.keys()==y.keys()
            changes.append(dict(**meta,subset=subset,condition='conflict_minus_'+control,**stats([(k[0],x[k]-y[k]) for k in x])))
def run(rows):
    panels=defaultdict(dict);counts=[];switches=[];changes=[];cells=[]
    for v in rows:
        k=key(v);d=panels[v['den'],v['q']]
        assert k not in d and v['y'] in (None,-1,1) and (v['kind']=='literal')==(v['y'] is not None)
        d[k]=v['y']
    for fmt in ['both','table','tickets']:
        sub={j:{k:y for k,y in d.items() if fmt=='both' or k[1]==fmt} for j,d in panels.items()}
        for (den,q),d in sorted(sub.items()):
            meta=dict(format=fmt,denominator=den,per_thousand=q)
            for c in ['bare','agreement','conflict','unrelated']:
                kk=[k for k in d if condition(k)==c]
                if not kk:continue
                row=dict(**meta,condition=c,correct=sum(ok(d,k) for k in kk),invalid=sum(d[k] is None for k in kk),
                         **stats([(k[0],int(ok(d,k))) for k in kk]))
                if c=='bare':
                    z=[k for k in kk if k[4]==1]
                    row.update(both_correct=sum(both(d,k) for k in z),settings=len(z))
                counts.append(row)
                if fmt!='both':
                    groups=defaultdict(list)
                    for k in kk:groups[k[2],k[3],k[5],k[4]].append(k)
                    for (l,x,e,r),keys in sorted(groups.items()):
                        cells.append(dict(**meta,condition=c,listing=l,x=x,entry=e,direction=r,n=len(keys),
                            correct=sum(ok(d,k) for k in keys),invalid=sum(d[k] is None for k in keys)))
            for c in ['relevant','unrelated']:
                z=Counter()
                for k,y in d.items():
                    if c=='relevant' and k[6]==1:other=(*k[:6],-1,None)
                    elif c=='unrelated' and k[7]==0:other=(*k[:7],1)
                    else:continue
                    w=d[other]
                    kind='invalid' if None in (y,w) else 'same' if y==w else 'arbitrary' if c=='unrelated' else 'directed' if y==1 else 'opposite'
                    z[kind]+=1
                if z:switches.append(dict(**meta,condition=c,n=sum(z.values()),**{j:z[j] for j in ['directed','opposite','arbitrary','same','invalid']}))
        for den,levels in [(1000,[750,900,950,990,999]),(100,[600,750,900,950,990])]:
            for s,t in zip(levels,levels[1:]):
                compare(sub.get((den,s),{}),sub.get((den,t),{}),
                    dict(format=fmt,from_den=den,to_den=den,start=s,end=t),changes)
        for s,t,q in [(20,100,900),(20,1000,900),(100,1000,900),(100,1000,990)]:
            compare(sub.get((s,q),{}),sub.get((t,q),{}),dict(format=fmt,from_den=s,to_den=t,start=q,end=q),changes)
    return counts,switches,changes,cells
def main():
    rows=list(historical());assert len(rows)==2304
    batches=[]
    for f in sorted(D.glob('part-*.json.gz')):
        receipt,new=load(f);assert receipt['count']==len(new)
        batches.append(receipt)
        rows.extend(v for v in new if v['q']>500)
    counts,switches,changes,cells=run(rows)
    for name,vals in [('accuracy',counts),('switches',switches),('changes',changes),('presentations',cells),('batches',batches)]:
        write(name+'.csv',vals)
    n=sum(v['den']==1000 for v in rows)
    lines=['# Completed Gemma choices across evidence strengths','',f'**{"Complete" if n==11520 else "Partial"}.** Verified {n:,} of 11,520 fixed-denominator choices. Each batch contains whole scenario blocks. The denominator-20 baseline and available denominator-100 bridge are separate.','']
    focal=[v for v in changes if v['from_den']==v['to_den']==1000 and v['start']==990 and v['subset']=='all']
    if focal:
        lines+=['## Change from 99% to 99.9% reliability','','The estimates use all scheduled responses in verified blocks. Invalid responses count as unsuccessful. Intervals resample intact blocks. Negative values indicate a decline.','','| Format | Condition | Blocks | Correct at 99% | Correct at 99.9% | Change in percentage points [95% interval] |','|---|---|---:|---:|---:|---:|']
        for v in focal:
            counts_text=[str(v[k])+'/'+str(v['n']) if k in v else '—' for k in ['prior_correct','later_correct']]
            lines.append('| '+' | '.join([v['format'],v['condition'].replace('_',' '),str(v['blocks']),*counts_text,
                    f"{100*v['mean']:+.1f} [{100*v['low']:+.1f}, {100*v['high']:+.1f}]"])+' |')
    else:lines+=['No matched extreme-rate batch is available yet.']
    lines+=['','See the [frozen protocol](../strength_01/choice_plan.md), [accuracy and bare reversals](accuracy.csv), [dictionary switches](switches.csv), [individual presentations](presentations.csv) and [paired changes](changes.csv). The changes file separates invalid transitions, retention and settings passing both bare directions twice. A, or the first named code, is encoded as 1 and B as −1. A bare dictionary order is zero. Rates are per thousand regardless of the actual denominator. Chance trials have no correct direction and remain in the input records only. Empty matched subsets have no estimate.','',
    'Run `python -B replay.py` with NumPy and the adjacent open_31 observations. Each compressed part contains a receipt and anonymous choice records. The earlier denominator-100 series covers a subset and uses no unrelated definitions. The frozen 18/2 responses are reused only at their original denominator.']
    (D/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
