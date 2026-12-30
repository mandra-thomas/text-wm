"""Independent check of the switch contrasts and conditional transitions."""
import json,gzip,csv,hashlib,itertools,math
from collections import Counter
from pathlib import Path
from fractions import Fraction
import numpy as np
root=Path(__file__).resolve().parent
plan=root.parent/'fresh_formats'
def read(p):return json.loads(p.read_bytes())
def load(p):return json.load(gzip.open(p))
def rows(f):return list(csv.DictReader((root/f).open()))
freeze=read(plan/'prospective.json');config=read(root/'config.json')
assert freeze['snapshot_sha256']==config['seal']
for f,h in freeze['public_files'].items():assert hashlib.sha256((plan/f).read_bytes()).hexdigest()==h
md=config['attempts']['0'];assert md['types']['stored_tensor_counts']=={'BF16':1188}
assert md['types']['parameter_counts']=={'torch.float32':1126} and md['types']['matmul']=='ieee'
assert md['gpu']=='NVIDIA H200' and md['types']['math_sdpa'] and not md['types']['training'] and not md['types']['autocast']
records=load(root/'replication.json.gz')
assert len(records)==len({r['input_hash'] for r in records})==5120
assert not {r['input_hash'] for r in records}&{r['input_hash'] for r in load(plan.parent/'checkpoint_0520/validation.json.gz')}
scores={};answers={}
for r in records:
    assert r['logit_dtype']==r['norm_dtype']=='torch.float32'
    assert r['literal'] in (0,1) and not r['truncated'] and r['position']==0
    assert r['winner']==r['first']==[3771,10784][r['literal']]
    assert abs(sum(map(math.exp,r['lp']))-r['mass'])<1e-8
    _,_,i,m,n,l,d,c,f=r['id'].split('/')
    key=int(i),int(n),l,d,f,m,c
    scores[key]=Fraction(r['lp'][0])-Fraction(r['lp'][1])
    answers[key]=r['literal']
assert len(answers)==5120
acc=np.zeros((16,6));joint=Counter()
for h,n,l,d in itertools.product(range(64),(2,18),'AB','AB'):
    switches=[];initial=[];errors=[]
    for f in ('table','tickets'):
        def gap(m,v):
            i=(h,n,l,'none' if m=='bare' else d,f,m)
            return v[i+('A',)]-v[i+('B',)]
        switches.extend([int(gap('aligned',v)>0>gap('swapped',v)) for v in [scores,answers]])
        initial.append(gap('bare',answers)*(n-10)>0)
        errors.append(gap('swapped' if n==18 else 'aligned',answers)*(n-10))
    eligible=all(initial)
    if eligible:joint[tuple(errors)]+=1
    acc[h//4]+=[*switches,int(eligible),int(eligible)*((errors[1]<0)-(errors[0]<0))]
assert joint==Counter({(-8,-8):31,(-8,0):10,(0,-8):93,(0,0):22})
assert acc.sum(0).tolist()==[463,0,498,453,156,83]
draws=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)@acc
rr,cc=(draws[:,2:4]-draws[:,:2]).T/512
for label,x in [('C',cc),('R',rr),('interaction',cc-rr),('wrong_difference',draws[:,5]/draws[:,4])]:
    row,=[v for v in rows('estimates.csv') if v['metric']==label and v['view']=='presentations' and v['unit']=='block']
    assert np.allclose(np.quantile(x,[.025,.975]),[float(row['low']),float(row['high'])])
print('Frozen files, data types, all switches, paired transitions and intervals verified.')
