"""Offline reconstruction from categorical responses. No provider access."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import csv, gzip, json, math
import numpy as np

root = Path(__file__).resolve().parent
read = lambda p: json.load(gzip.open(p))
design = read(root.parent/'deepseek_choice_31/design.json.gz')
houses = design['order']
assert sorted(h//4 for h in houses) == list(range(16))
bindings = read(root/'bindings.json.gz')
obs = read(root/'observations.json.gz')
assert len(bindings) == 3328 and len(obs) == 4608
assert {r['id'] for r in obs} == set(bindings) | set(design['forced'])
S = (-1, 1)
forms = ('table', 'tickets')
cells = ('00', '01', '10', '11')
values = defaultdict(dict)
delivery = Counter()
for row in obs:
    k = row['id']
    p = row['panel']
    src = k if p == 'XY' else bindings[k]['source']
    assert p == 'XY' or k == p+'/'+src
    t = design['forced'][src]
    condition = ('00' if t['m'] else '0B') if p == 'XY' else ('1B' if p == 'EB' else p[1:])
    assert condition in (*cells, '0B', '1B') and bool(t['m']) == (condition in cells)
    key = (condition, t['form'], t['h'], t['l'], t['x'], t['r'], t['d'], t['m'])
    assert row['answer'] in (*S, None) and (row['answer'] is not None) == (row['kind']=='literal')
    assert row['relaxed'] in (*S, None)
    score = row['score']
    assert score is None or math.isfinite(score)
    rank = None if score is None else int(score>0)-int(score<0)
    delivery[condition,t['form'],row['status'],row['kind']]+=1
    for field,v in [('literal',row['answer']),('relaxed',row['relaxed']),('candidate',rank)]:
        assert key not in values[field]
        values[field][key] = None if v is None else t['x']*v

def write(name, rows):
    with (root/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

write('delivery.csv',[dict(cell=c,format=f,status=s,kind=k,slots=n)
    for (c,f,s,k),n in sorted(delivery.items())])
stats = defaultdict(list)
coverage=[]
scopes = ('all','strict','whole','common','common_whole')
def measure(field, f, data):
    def y(c,h,l,x,r,d=0,m=0):
        return data[c,f,h,l,x,r,d,m]
    def passes(q,h,l,x):
        a=[y(q+'B',h,l,x,r) for r in S]
        return None if None in a else a==list(S)
    def every(q,h):
        a=[passes(q,h,l,x) for l,x in product(S,S)]
        return None if None in a else all(a)
    def add(c,scope,metric,h,*args,fn=int):
        stats[field,f,c,scope,metric].append((h//4,None if None in args else int(fn(*args))))
    def pair(c,h,l,x,r,d):
        a=y(c,h,l,x,r,d,r)
        b=y(c,h,l,x,r,d,-r)
        return (None if a is None else int(a==r),None if b is None else int(b==r))
    def select(q,h,l,x):
        return dict(all=True,strict=passes(q,h,l,x),whole=every(q,h),
            common=all(passes(z,h,l,x) for z in '01'),
            common_whole=all(every(z,h) for z in '01'))
    for q in '01':
        for scope in scopes:
            selected=[(h,l,x) for h,l,x in product(houses,S,S) if select(q,h,l,x)[scope]]
            coverage.append(dict(readout=field,format=f,question=q,scope=scope,
                complete_bare_settings=sum(passes(q,h,l,x) is not None for h,l,x in product(houses,S,S)),
                selected_settings=len(selected),scenarios=len({h for h,l,x in selected})))
    for h,l,x in product(houses,S,S):
        for q in '01':
            c=q+'B'
            add(c,'all','both_directions',h,passes(q,h,l,x))
            if l==x==1:
                add(c,'all','every_presentation',h,every(q,h))
        for r in S:
            bare=[y(q+'B',h,l,x,r) for q in '01']
            for q,b in zip('01',bare):
                add(q+'B','all','accuracy',h,b,fn=lambda v:v==r)
                add(q+'B','all','paired_accuracy',h,*bare,fn=lambda a,b:(a,b)[int(q)]==r)
            add('1B-0B','all','accuracy_difference',h,*bare,fn=lambda a,b:int(b==r)-int(a==r))
        for c in (*cells,'0B','1B'):
            mapped=c in cells
            for d,m in product(S if mapped else (0,),repeat=2):
                if mapped:
                    add(c,'all','both_directions',h,*[y(c,h,l,x,r,d,m) for r in S],
                        fn=lambda a,b:(a,b)==S)
                for r in S:
                    v=y(c,h,l,x,r,d,m)
                    if x==1:
                        add(c,'all','label_invariance',h,v,y(c,h,l,-x,r,d,m),fn=lambda a,b:a==b)
                    if l==1:
                        add(c,'all','listing_change',h,v,y(c,h,-l,x,r,d,m),fn=lambda a,b:a!=b)
                    if mapped:
                        add(c,'all','name_following',h,v,fn=lambda z:z==m)
                    if field=='candidate':
                        add(c,'all','ties',h,v,fn=lambda z:z==0)
        for r,d in product(S,S):
            pairs={c:pair(c,h,l,x,r,d) for c in cells}
            for c,(a,b) in pairs.items():
                q=c[0]
                bare=y(q+'B',h,l,x,r)
                conflict=y(c,h,l,x,r,d,-r)
                for scope,ok in select(q,h,l,x).items():
                    if not ok:continue
                    def put(metric,*args,fn=int):
                        add(c,scope,metric,h,*args,fn=fn)
                    put('agreement',a)
                    put('conflict',b)
                    put('agreement_paired',a,b,fn=lambda a,b:a)
                    put('conflict_paired',a,b,fn=lambda a,b:b)
                    put('D',a,b,fn=lambda a,b:a-b)
                    put('directed_switch',a,conflict,fn=lambda a,v:a and v==-r)
                    put('both_mappings',a,b,fn=lambda a,b:a and b)
                    put('bare_for_loss',bare,b,fn=lambda t,b:t==r)
                    put('conflict_for_loss',bare,b,fn=lambda t,b:b)
                    put('L',bare,b,fn=lambda t,b:int(t==r)-b)
            # Contrasts use identical presentation support for every term.
            for cs,weights in [(('10','00'),(1,-1)),(('11','01'),(1,-1)),
                    (('01','00'),(1,-1)),(('11','10'),(1,-1)),(('11','00'),(1,-1)),
                    (('11','10','01','00'),(1,-1,-1,1))]:
                label='I' if len(cs)==4 else '-'.join(cs)
                args=sum((pairs[c] for c in cs),())
                for scope in ('all','common','common_whole'):
                    if not select('0',h,l,x)[scope]:continue
                    for i,c in enumerate(cs):
                        for j,metric in enumerate(('agreement','conflict')):
                            add(label,scope,c+'_'+metric,h,*args,fn=lambda *a:a[i*2+j])
                    add(label,scope,'penalty_contrast',h,*args,
                        fn=lambda *a:sum(w*(a[2*i]-a[2*i+1]) for i,w in enumerate(weights)))
for field,data in values.items():
    for f in forms:measure(field,f,data)
write('coverage.csv',coverage)
estimates=[]
omissions=[]
draws=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
for key,items in sorted(stats.items()):
    labels=dict(zip(('readout','format','condition','scope','metric'),key))
    num=np.zeros(16,dtype=np.int64)
    den=np.zeros_like(num)
    for block,v in items:
        if v is not None:
            num[block]+=v
            den[block]+=1
    n=int(den.sum())
    z=int(num.sum())
    totals=draws@den
    valid=totals>0
    blocks=np.count_nonzero(den)
    lo,hi=np.quantile((draws@num)[valid]/totals[valid],[.025,.975]) if blocks>1 else ('','')
    estimates.append(dict(**labels,eligible=len(items),resolved=n,missing=len(items)-n,
        numerator=z,estimate=z/n if n else '',lo=lo,hi=hi,blocks_with_data=blocks,
        empty_draws=10000-int(valid.sum())))
    for b in range(16):
        left=n-den[b]
        omissions.append(dict(**labels,omit=b,remaining=left,estimate=(z-num[b])/left if left else ''))
write('estimates.csv',estimates)
write('omissions.csv',omissions)
print('Replayed',len(obs),'coded slots and',len(estimates),'estimates')
