"""Reproduce the matched short-choice analysis at 779 attempted DeepSeek prompts."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
live = root/'deepseek_choice_31'
read = lambda p: json.load(gzip.open(p))
sample = json.loads((out/'sample.json').read_bytes())
plan = read(live/'design.json.gz')
hosted = {v['id']:v for v in read(live/'observations.json.gz') if v['panel']=='XY'}
rows = [hosted[k] for k in sample['ids']]
assert len(set(sample['ids'])) == len(rows) == 779
assert hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()==sample['records_sha256']
gemma = {v['id']:v for v in read(root/'rule_controls/controls.json.gz') if v['variant']=='forced'}
bindings = {v['id']:v['message_hash'] for v in map(json.loads,gzip.open(root/'behavioral_rules/bindings.jsonl.gz'))}
design = plan['forced']
assert set(gemma)==set(design)==set(hosted)
keys = ('h','form','r','l','d','m','x')
answers = {}
for row in rows:
    k = row['id']
    tag = design[k]
    assert tag['source']==bindings[k]
    assert all(tag[t]==gemma[k][t] for t in keys)
    assert row['status']!='unsent'
    assert (row['kind']=='literal')==(row['answer'] in (-1,1))
    label = row['answer']
    y = label*tag['x'] if label is not None else None
    s = row['score']
    score = int(np.sign(s))*tag['x'] if s is not None else None
    answers[tuple(tag[t] for t in keys)] = (y,gemma[k]['y'],score,row['kind'])
assert len(answers)==779
counts = Counter(k[0] for k in answers)
assert counts==Counter({h:80 if i<9 else 59 for i,h in enumerate(plan['order'][:10])})
assert len(set(h//4 for h in counts))==10

def save(name,seq):
    with (out/name).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(seq[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(seq)

values = defaultdict(list)
exchanges = []
diagnostics = Counter()
for key,(y,g,score,kind) in sorted(answers.items()):
    h,form,r,l,d,m,x = key
    scope = 'bare' if not m else 'agreement' if r==m else 'conflict'
    def value(metric,result):
        values[form,metric].append((h,result))
    def pair(metric,ds,gm):
        if ds is not None:
            value('DeepSeek '+metric,int(ds))
            value('Gemma matched '+metric,int(gm))
            value('DeepSeek minus Gemma '+metric,int(ds)-int(gm))
    diagnostics[h,form,scope,kind]+=1
    value('attempted '+scope+' literal available',int(y is not None))
    pair(scope+' correct',None if y is None else y==r,g==r)
    if y is not None:
        value(scope+' chose X',int(y==x))
        value(scope+' chose first listed',int(y==l))
        if score is not None:
            value(scope+' literal differs from candidate',int(score!=y))
    if not m:
        if x==1 and key[:-1]+(-1,) in answers:
            z=answers[key[:-1]+(-1,)][0]
            if None not in (y,z):value('bare invariant to label swap',int(y==z))
        continue
    pair('named code',None if y is None else y==m,g==m)
    if m!=r:
        bare=[answers.get((h,form,rule,l,0,0,x),(None,))[0] for rule in (-1,1)]
        if bare==[-1,1] and y is not None:
            value('conflict correct after DeepSeek passes bare',int(y==r))
    if x==1:
        opposite=answers.get(key[:-1]+(-1,))
        if opposite and None not in (y,opposite[0]):
            value(scope+' invariant to label swap',int(y==opposite[0]))
    if m!=1:continue
    other=answers.get((h,form,r,l,d,-1,x))
    if other is None:continue
    z,gg,sz,_=other
    def outcome(a,b):
        if None in (a,b):return 'missing'
        if 0 in (a,b):return 'tie'
        if a!=b:return 'directed' if a==1 else 'reverse'
        return 'stable correct' if a==r else 'stable wrong'
    a,b,c=outcome(y,z),outcome(g,gg),outcome(score,sz)
    exchanges.append(dict(house=h,format=form,rule=r,listing=l,entry=d,label_x=x,
                          deepseek_literal=a,gemma_literal=b,deepseek_candidate=c))
    if a!='missing':
        pair('directed switch',a=='directed',b=='directed')
        if c!='missing':
            value('candidate directed on literal pairs',int(c=='directed'))
            value('literal minus candidate directed',int(a=='directed')-int(c=='directed'))
        value('agreement minus conflict correct',int((y if r==1 else z)==r)-int((z if r==1 else y)==r))
squares=[]
for h,form,r,l,d,m,x in sorted(answers):
    if (m,x)!=(1,1):continue
    square = [answers.get((h,form,r,l,d,u,v)) for u,v in ((1,1),(-1,1),(1,-1),(-1,-1))]
    if not all(square):continue
    decoded=[cell[0] for cell in square]
    reference=[cell[1] for cell in square]
    assert reference==[1,-1,1,-1]
    follows = None if None in decoded else int(decoded==reference)
    squares.append(dict(house=h,format=form,rule=r,listing=l,entry=d,
        first_aligned=decoded[0],first_exchanged=decoded[1],
        reversed_aligned=decoded[2],reversed_exchanged=decoded[3],both_directed=follows))
    if follows is not None:
        values[form,'directed with both label assignments'].append((h,follows))
        values[form,'both labels favor statistically correct code throughout'].append((h,int(decoded==[r]*4)))
save('label_reversals.csv',squares)
save('exchanges.csv',exchanges)
save('delivery.csv',[dict(house=h,format=f,condition=s,outcome=k,count=n)
                     for (h,f,s,k),n in sorted(diagnostics.items())])

estimates=[]
omissions=[]
for subset in ('all attempted','complete scenarios'):
    hs=sorted(h for h,n in counts.items() if n==80 or subset=='all attempted')
    weights=np.random.default_rng(291529).multinomial(len(hs),[1/len(hs)]*len(hs),10000)
    for (form,metric),entries in sorted(values.items()):
        label=dict(subset=subset,format=form,metric=metric)
        nums=np.array([sum(v for i,v in entries if i==h) for h in hs])
        dens=np.array([sum(i==h for i,v in entries) for h in hs])
        n,k=int(nums.sum()),int(dens.sum())
        dn=weights@dens
        ok=dn>0
        samples=(weights@nums)[ok]/dn[ok]
        lo,hi=np.quantile(samples,[.025,.975]) if np.count_nonzero(dens)>1 else ('','')
        estimates.append(dict(**label,numerator=n,denominator=k,estimate=n/k if k else '',
                          lower=lo,upper=hi,blocks_with_data=np.count_nonzero(dens),empty_draws=10000-int(ok.sum())))
        for h,u,v in zip(hs,nums,dens):
            omissions.append(dict(**label,omit_house=h,remaining=k-v,estimate=(n-u)/(k-v) if k>v else ''))
save('estimates.csv',estimates)
save('omissions.csv',omissions)
print('Verified',len(rows),'attempts and',len(exchanges),'attempted pairs of dictionaries')
