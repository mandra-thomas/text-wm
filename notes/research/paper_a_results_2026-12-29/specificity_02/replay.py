"""Run python3 replay.py in this directory. Only the standard library is needed."""
from pathlib import Path
import json,csv,gzip,hashlib,random,sys,statistics,collections
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
conditions=['exact','synonym','description','associated','domain','unrelated']
blocks=[0,1,2,3,5,8,9,10,11,12,14]
avg=statistics.mean
def tally(rows):
    data={};out=[];detail=[]
    for v in rows:
        j,a,l,x,p,d,m,y=(v[k] for k in 'block a l x p d m y'.split())
        assert j in blocks and a in (2,18) and v['b']==20-a and x in [-1,1] and l in [-1,1]
        assert y=={'X':x,'Y':-x,'':None}[v['letter']] and (y is not None)==(v['kind']=='literal')
        assert p in conditions+['bare'] and ((p=='bare' and d==m==0) or (p!='bare' and d in [-1,1] and m in [-1,1]))
        assert (j,p,a,l,x,d,m) not in data
        data[j,p,a,l,x,d,m]=v
    assert len(data)==2200
    for j in blocks:
        for p in ['bare']+conditions:
            z=[v for k,v in data.items() if k[0:2]==(j,p)]
            count=collections.Counter()
            for v in z:
                sign=1 if v['a']==18 else -1
                ok=int(v['y']==sign)
                count['correct']+=ok
                tag='bare' if not v['m'] else 'agreement' if sign==v['m'] else 'conflict'
                pos='first' if sign==v['l'] else 'second'
                count[tag+'_'+pos]+=ok
                if v['m']==1:
                    pair=(v['y'],data[j,p,v['a'],v['l'],v['x'],v['d'],-1]['y'])
                    count['unresolved' if None in pair else 'toward' if pair==(1,-1) else 'reverse' if pair==(-1,1) else 'stable']+=1
            b=dict(block=j,condition=p,n=len(z),correct=count['correct'],invalid=sum(v['y'] is None for v in z),truncated=sum(v['kind']=='truncated' for v in z),mean_input=avg(v['length'] for v in z),mean_output=avg(v['tokens'] for v in z),mean_xy_mass=avg(v['mass'] for v in z))
            for k in ['toward','reverse','stable','unresolved','agreement_first','agreement_second','conflict_first','conflict_second']:b[k]=count[k] if p!='bare' else None
            assert p=='bare' or sum(b[k] for k in ('toward','reverse','stable','unresolved'))==16
            detail.append(b)
    for p in ['bare']+conditions:
        group=[r for r in detail if r['condition']==p]
        out.append({k:(p if k=='condition' else None if group[0][k] is None else (avg if k.startswith('mean') else sum)(r[k] for r in group)) for k in group[0] if k!='block'})
    return detail,out
def analyze(rows):
    detail,counts=tally(rows)
    def dump(f,ds):
        with (base/f).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(ds[0]),lineterminator='\n');w.writeheader();w.writerows(ds)
    dump('blocks.csv',detail);dump('counts.csv',counts)
    rng=random.Random(270102)
    draws=[rng.choices(range(11),k=11) for _ in range(10000)]
    results=[]
    def interval(name,vals):
        boot=sorted(sum(vals[i] for i in draw)/11 for draw in draws)
        results.append(dict(contrast=name,estimate=avg(vals),lower=boot[249],upper=boot[9749]))
    def col(p,k,den=1):return [r[k]/den for r in detail if r['condition']==p]
    def diff(a,b):return [x-y for x,y in zip(a,b)]
    interval('associated minus same-domain toward',diff(col('associated','toward',16),col('domain','toward',16)))
    def pos(p):return diff(col(p,'conflict_first',8),col(p,'conflict_second',8))
    for p in ['bare']+conditions:
        interval(p+' accuracy',col(p,'correct',8 if p=='bare' else 32))
        if p=='bare':continue
        for k in ['toward','reverse','stable','unresolved']:interval(p+' '+k,col(p,k,16))
        for k in ['conflict_first','conflict_second','agreement_first','agreement_second']:interval(p+' '+k,col(p,k,8))
        interval(p+' excess conflict position gap vs unrelated',diff(pos(p),pos('unrelated')))
    dump('intervals.csv',results)
    v=results[0];a,b=counts[4:6]
    direction='higher' if v['estimate']>0 else 'lower' if v['estimate']<0 else 'the same'
    uncertainty='The interval includes zero.' if v['lower']<=0<=v['upper'] else 'The interval excludes zero.'
    report=f"""# Does OLMo follow an associated object when the name is different?

OLMo 3.1 32B answered 2,200 matched choices on the code-grouped evidence display. Each exchange changed which code denoted the target-side item while keeping the evidence and answer options fixed. A switch toward that item means choosing its code under both assignments.

The model switched toward the associated item in {a['toward']} of 176 exchanges and toward the same-domain item in {b['toward']} of 176. The paired difference was {100*v['estimate']:+.1f} percentage points (95% block interval {100*v['lower']:+.1f} to {100*v['upper']:+.1f}). {uncertainty}

Without a dictionary the model answered {counts[0]['correct']}/88 correctly. It got all eight bare choices right in {sum(z==8 for z in col('bare','correct'))}/11 blocks. Across all conditions {sum(z['invalid'] for z in counts)} responses were invalid or truncated and counted as unsuccessful.

| Definition | Toward | Reverse | Stable | Unresolved | Conflict correct, evidence winner first | Second |
|---|---:|---:|---:|---:|---:|---:|
"""
    for r in counts[1:]:
        report+=f"| {r['condition']} | {r['toward']} | {r['reverse']} | {r['stable']} | {r['unresolved']} | {r['conflict_first']}/88 | {r['conflict_second']}/88 |\n"
    report+="""
Both dictionary entries change together. For distinct items, the target side denotes the prespecified pairing. These 11 screened blocks reuse earlier materials. They cannot establish a mechanism, isolate the influence of either entry, or identify an effect of model family. Token length and lexical frequency may contribute.

See the [plan](plan.md), [methods](methods.md), [counts](counts.csv), [paired intervals](intervals.csv), [block statistics](blocks.csv), [anonymous choices](part-00.json.gz) and [analysis](replay.py).
"""
    (base/'report.md').write_text(report)
if __name__=='__main__':
    info,rows=json.load(gzip.open(base/'part-00.json.gz'))
    inv=json.loads((base/'inventory.json').read_text())[0]
    assert info['checkpoint']==inv['model'] and all(info[k]==inv[k] for k in ['revision','manifest','snapshot','precision','count'])
    assert len({r['token'] for r in rows})==2200
    assert hashlib.sha256(json.dumps([r['token'] for r in rows],sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()==inv['ordered_tokens']
    analyze(rows)
