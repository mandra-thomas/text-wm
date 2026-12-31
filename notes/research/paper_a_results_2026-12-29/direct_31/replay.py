"""Pair by original prompt ID and resample complete code blocks, including zero-coverage draws."""
from pathlib import Path
import csv,json,gzip,itertools,collections
import numpy as np

root=Path(__file__).resolve().parent
def load(f):return json.load(gzip.open(f))
def table(name,columns,rows):
    with (root/name).open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(columns.split())
        writer.writerows(rows)
short={v['id']:v for v in load(root.parent/'rule_controls/controls.json.gz') if v['variant']=='forced'}
data=root.parent/'complete_choice_31/choice'
vs=load(data/'gemma.json.gz')
batches=json.loads((root/'checks.json').read_bytes())['batches']
by_house={h:int(k.rsplit('-',1)[-1]) for k,t in batches.items() for h in t['houses']}
with (data/'final_letters.csv').open() as f:
    explicit={z['id']:z for z in csv.DictReader(f)}
assert len(by_house)==16 and len(explicit)==138
for v in vs:
    z=short[v['id']]
    item=explicit.get(v['id'])
    if item:
        assert item['output_hash']==v['output_hash'] and item['letter'] in ('X','Y') and v['choice'] is None
    assert v['kind'] in ('literal','nonliteral')
    v.update(batch=by_house[z['h']],block=z['h']//4,explicit=bool(item),stop='eos',
             final=(z['x'] if item['letter']=='X' else -z['x']) if item else v['choice'])

assert len(vs)==len(short)==1280 and {v['id'] for v in vs}==set(short)
stats=collections.defaultdict(list)
totals=collections.defaultdict(collections.Counter)
rows={}
for v in vs:
    z=short[v['id']]
    assert z['h']//4==v['block'] and v['input_hash']!=z['token']
    assert v['choice'] is None or v['choice']==v['final']
    assert (v['kind']=='literal')==(v['choice'] is not None)
    assert (v['final'] is not None)==(v['kind']=='literal' or v['explicit'])
    assert abs(np.exp(v['lp']).sum()-v['mass'])<1e-5
    k=tuple(z[t] for t in ['form','h','l','x','r','m','d'])
    assert k not in rows
    rows[k]=(z,v)
for (f,h,l,x,r,m,d),(z,v) in rows.items():
    b=v['block']
    arm='bare' if m==0 else 'agreement' if m==r else 'conflict'
    def passed(l,x):return all(rows[f,h,l,x,q,0,0][0]['y']==q for q in [-1,1])
    for cohort,n in [('first12',6),('full16',8)]:
        if v['batch']>=n:continue
        for fmt in [f,'both']:
            c=totals[cohort,fmt,arm]
            c.update(dict(n=1,short_correct=int(z['y']==r),native_correct=int(v['choice']==r),
                          final_correct=int(v['final']==r),literal=int(v['choice'] is not None),
                          explicit=int(v['explicit']),unresolved=int(v['final'] is None),
                          eos=int(v['stop']=='eos'),length=int(v['stop']=='length'),
                          native_tokens=v['tokens'],short_tokens=z['tokens']))
            for sub,keep in [('all',True),('short_bare_both',passed(l,x)),('short_bare_every',all(passed(i,j) for i,j in itertools.product([-1,1],repeat=2)))]:
                if not keep:continue
                def add(metric,value,condition=arm):
                    stats[cohort,fmt,sub,condition,metric].append((b,int(value)))
                add('immediate',z['y']==r)
                for name,field in [('literal','choice'),('final','final')]:
                    y=v[field]
                    add(name,y==r)
                    add(name+'_available',y is not None)
                    add(name+'_gain',int(y==r)-int(z['y']==r))
                    if m==1:
                        w=rows[f,h,l,x,r,-m,d][1][field]
                        add(name+'_resolved',None not in (y,w),'exchange')
                        add(name+'_switch',y==1 and w==-1,'exchange')
                        add(name+'_stable_correct',y==w==r,'exchange')
fields=list(next(iter(totals.values())))
table('counts.csv','cohort format condition '+' '.join(fields),[list(k)+[v[t] for t in fields] for k,v in sorted(totals.items())])
intervals=[];blocks=[]
for cohort in ['first12','full16']:
    ids=sorted({b for k,z in stats.items() if k[0]==cohort for b,_ in z})
    n=len(ids)
    draws=np.random.default_rng(311226).multinomial(n,[1/n]*n,10000)
    for k,z in sorted(stats.items()):
        if k[0]!=cohort:continue
        v=np.zeros((n,2),dtype=np.int64)
        for b,y in z:v[ids.index(b)]+=[y,1]
        a,t=v.sum(0);boot=draws@v;good=boot[:,1]>0
        lo,hi=np.quantile(boot[good,0]/boot[good,1],[.025,.975])
        intervals.append([*k,a,t,int(sum(v[:,1]>0)),a/t,lo,hi,int(sum(~good))])
        for b,(u,w) in zip(ids,v):
            blocks.append([*k,b,u,w,a-u,t-w,(a-u)/(t-w) if t>w else ''])
columns='cohort format subset condition endpoint '
table('intervals.csv',columns+'numerator denominator covered_blocks estimate lower upper empty_draws',intervals)
table('blocks.csv',columns+'block numerator denominator remaining_numerator remaining_denominator estimate_without_block',blocks)
