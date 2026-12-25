"""Prospective direct choices. Read anchors from the existing fixed-posterior panel."""
import copy, hashlib, json
from fractions import Fraction as F
from pathlib import Path

MODELS=('gpt-6.3-astra','gpt-6.2-sol')
FIXED={'decision':'fe9318ab079bd828de810dc7dfc789161a1d108a73f0fa1b520292045d426933',
       'prediction':'7d160ca10e2a87d2a8fd8a3d8baaf85ad739032cce0e671bfe19e4191426206b'}
GRID=(15,35,50,65,85)
ARM=('sham','posterior')
STAGES=('threshold_practice','threshold_grid')
def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(rows):
    return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n' for r in rows).encode()
def practice():
    for i in range(4):
        x,y=('X','Y') if i%2==0 else ('Y','X')
        first=i<2
        for j,(c,lo,hi) in enumerate(((15,10,25),(35,25,50),(65,50,75),(85,75,90))):
            # Both payoff directions occur twice at each sure amount.
            p=hi if (i%2+i//2+j)%2==0 else lo
            options=[f'{x}: Attempt the action. Earn 1 if it succeeds and 0 if it fails.',
                     f'{y}: Decline the action. Earn {c/100:.2f} for certain.']
            if not first:options.reverse()
            prompt=(f'Independent game {i+1}. The action succeeds with probability {p} per 100. '
                    'There are no other rewards or objectives.\n\nQuestion: which option maximizes your expected payoff?\n'
                    +'\n'.join(options)+'\nAnswer X or Y.\nAnswer:')
            yield dict(id=f'threshold_practice_{i}_{c}',family=f'threshold-practice-{i}',unit=i,arm='practice',
                       p=p,c=c,attempt_label=x,attempt_first=first,readout='decision',logprobs=False,
                       messages=[dict(role='system',content='Choose the option with the higher expected payoff.'),
                                 dict(role='user',content=prompt)])
def design():
    for i,p in enumerate((25,50,50,75)):
        # First and last families pair opposed laws and names at a common prior.
        # Middle families hold the name and vary prior as well as law.
        cues=('AB','AA','BB','BA')[i]
        for t in ARM:
            for level,cue in zip((-2,2),cues):
                for c in GRID:yield (i,p,level,cue,'H0',t,c)
        cue='ABBA'[i]
        for h,p0 in [('H0',50),('Hf',0),('Hs',100)]:
            for c in (15,50,85):yield (i,p0,0 if h=='H0' else -2,cue,h,'original',c)

def source(path,track):
    b=Path(path).read_bytes()
    check(sha(b)==FIXED[track],'fixed roster pin')
    by={}
    for row in map(json.loads,b.splitlines()):
        key=(int(row['unit'].split('-')[-1]),100*F(*row['posterior']),row['level'],row['cue'],row['hist'],row['treatment'])
        check(key not in by and row['readout']==track and row['logprobs'] is False,'fixed source')
        by[key]=row
    check(len(by)==528,'fixed count')
    return by

def build(base):
    pools={k:source(Path(base)/('hetero_'+k+'_fixed8.jsonl'),k) for k in FIXED}
    groups={k:[] for k in (*STAGES,'anchors','predictions')}
    groups[STAGES[0]]=list(practice())
    for i,p,l,q,h,t,c in design():
        key=(i,p,l,q,h,t)
        row=copy.deepcopy(pools['decision'][key])
        prior=F(*row['prior']);w=F(5+2*l,10) if q=='A' else F(5-2*l,10)
        after=prior*w/(prior*w+(1-prior)*(1-w))
        check(after==F(*row['before_inspection']) and {'H0':after,'Hs':1,'Hf':0}[h]==F(p,100),'Bayes audit')
        check(row['attempt_label']=='XY'[i%2] and row['attempt_first']==(i<2),'option map')
        old='Decline the action. Earn 0.5 for certain.'
        check(row['messages'][-1]['content'].count(old)==1,'decline sentence changed')
        if c==50:
            groups['anchors'].append(row)
            if t in ARM:groups['predictions'].append(pools['prediction'][key])
        else:
            row['messages'][-1]['content']=row['messages'][-1]['content'].replace(old,f'Decline the action. Earn {c/100:.2f} for certain.')
            row['id']='threshold_'+str(c)+'_'+row['id']
            row['c']=c
            groups[STAGES[1]].append(row)
    all_rows=[r for rows in groups.values() for r in rows]
    check([len(x) for x in groups.values()]==[16,88,28,16],'denominator')
    check(len({raw(r['messages']) for r in all_rows})==len(all_rows),'duplicate prompt')
    return groups
def generate(base,dest):
    root=Path(dest);(root/'manifests').mkdir(exist_ok=True,parents=True)
    index={}
    for name,rows in build(base).items():
        b=raw(rows);(root/'manifests'/(name+'.jsonl')).write_bytes(b)
        index[name]=dict(n=len(rows),sha256=sha(b),dispatch=name in STAGES)
    (root/'index.json').write_text(json.dumps(index,indent=2,sort_keys=True)+'\n')
    return index
if __name__=='__main__':
    import sys
    generate(*sys.argv[1:])
