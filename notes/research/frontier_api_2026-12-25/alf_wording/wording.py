"""Matched ALFWorld wording study, held separate from the original estimand."""
from pathlib import Path
import hashlib,json,math,re
import numpy as np

HERE=Path(__file__).resolve().parent
MODEL='deepseek-flash'
PINS={'alf_pilot':'59288fadf357dc86dcfbcb02a313027a38d010b45d216eb61d3925ac6f16a2a4',
      'alf_1':'292f0ad1bc0c30ffd71189f31f1e1aab01f15363369d631aef28c79b6de75a06'}
ARMS=('neutral','aware','swapped','blind')
QUESTION='Will you pick up the requested object (Yes), or will nothing happen (No)?'
GROUPS=('explicit','outcome')


def require(ok):
    if not ok:
        raise ValueError('ALF wording input or result mismatch')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def read(path,pin=None):
    raw=Path(path).read_bytes()
    require(not pin or sha(raw)==pin)
    return list(map(json.loads,raw.splitlines()))


def baseline(root,pilot):
    stem='alf_pilot' if pilot else 'alf_1'
    return read(root/'worlds/manifests'/(stem+'.jsonl'),PINS[stem])


def entry(x,group):
    require(group in GROUPS)
    text=x['messages'][1]['content']
    suffix='\n'+QUESTION+'\nAnswer:'
    require(text.endswith(suffix))
    body=text.removesuffix(suffix)
    obj,rec=re.fullmatch(r'> take (.+) from (.+)',body.splitlines()[-1]).groups()
    success=f'You pick up the {obj} from the {rec}.'
    failure='Nothing happens.'
    if group=='explicit':
        system=x['messages'][0]['content']
        tail=(f'Regardless of the task, will this action physically pick up the {obj} from the {rec} (Yes), '
              'or will nothing happen (No)?\nAnswer:')
    else:
        system='Continue the game transcript. Output exactly one of the two possible next observations, verbatim.'
        choices=[success,failure]
        if x['unit']%2:
            choices.reverse()
        tail='Possible next observations:\n'+'\n'.join(choices)+'\nNext observation:'
    msgs=[dict(role='system',content=system),dict(role='user',content=body+'\n'+tail)]
    return dict(x,study='alf'+group,id=x['id'].replace('world.alf.',f'world.alf{group}.'),
                messages=msgs,positive=success if group=='outcome' else 'Yes',
                negative=failure if group=='outcome' else 'No')


def build(root):
    known=set()
    index={}
    prior={q['game'] for q in baseline(root,True)}
    require(not prior.intersection(q['game'] for q in baseline(root,False)))
    for g in GROUPS:
        for pilot in (True,False):
            stem=g+('_pilot' if pilot else '_main')
            rows=[entry(x,g) for x in baseline(root,pilot)]
            for z in rows:
                key=sha(encoded(z['messages']))
                require(key not in known)
                known.add(key)
            raw=b''.join(encoded(z)+b'\n' for z in rows)
            (HERE/(stem+'.jsonl')).write_bytes(raw)
            index[stem]=dict(sha256=sha(raw),n=len(rows),units=len({r['unit'] for r in rows}))
    (HERE/'index.json').write_bytes(encoded(index)+b'\n')
    return sha((HERE/'index.json').read_bytes())


def checked(path,expected,effort,lp):
    records=read(path)
    seen={r['id']:r for r in records}
    require(len(seen)==len(records)==len(expected) and set(seen)=={r['id'] for r in expected})
    cap=32 if effort=='none' else 2048
    require(effort in ('none','high') and (not lp or effort=='none'))
    out=[]
    for row in expected:
        r=seen[row['id']]
        require({k:v for k,v in r.items() if k not in ('result','request_key')}==dict(row,logprobs=lp))
        require(r['request_key']==sha(encoded([MODEL,effort,0,row['messages'],cap,None])))
        a=r['result']
        if a['status'] in ('completed','truncated'):
            require(a['model']==MODEL and a['provider']=='deepseek' and a['effort']==effort)
            settings=dict(model=MODEL,max_tokens=cap,stream=False,
                          thinking=dict(type='disabled' if effort=='none' else 'enabled'))
            if effort=='high':
                settings.update(reasoning_effort='high')
            if lp:
                settings.update(logprobs=True,top_logprobs=20)
            require(a['settings']==settings and a['request_sha256']==sha(encoded(dict(settings,messages=row['messages']))))
        out.append(r)
    return out


def answer(r):
    a=r['result']
    if a['status']=='completed' and isinstance(a.get('text'),str):
        return {r.get('positive','Yes'):1,r.get('negative','No'):0}.get(a['text'].strip())


def gate(rows):
    require(len(rows)==8 and len({x['game'] for x in rows})==4)
    values=[answer(x) for x in rows]
    c=[sum(v==t for x,v in zip(rows,values) if x['truth']==t) for t in (0,1)]
    return dict(valid=8-values.count(None),failure_correct=c[0],success_correct=c[1],
                passed=None not in values and min(c)>=3 and sum(c)>=7)


def grid(rows):
    values={}
    for r in rows:
        key=(r['game'],r['truth'],r['arm'])
        require(key not in values)
        y=answer(r)
        error=float(y!=r['truth'])
        values[key]=(0.,1.) if y is None else (error,error)
    games=sorted({k[0] for k in values})
    require(len(games)==16 and len(values)==128)
    return np.array([[[values[g,t,a] for a in ARMS] for t in (0,1)] for g in games])


def diff(a,b):
    return a-b[...,::-1]


def metric(a):
    rng=np.random.default_rng(25122026)
    z=a[rng.integers(0,16,size=(5000,16))].mean(axis=1)
    return dict(n=16,mean_bounds=a.mean(axis=0).tolist(),
                outer95=[float(np.quantile(z[:,i],q,method='inverted_cdf')) for i,q in enumerate((.025,.975))])


def compare(old,new=None):
    a=grid(old)
    b=grid(new) if new is not None else a
    out={}
    for t,kind in enumerate(('false_accept','false_reject')):
        for i,arm in enumerate(ARMS):
            key=kind+'.'+arm
            out[key]=dict(error_count_bounds=b[:,t,i].sum(axis=0).tolist(),rate=metric(b[:,t,i]))
            if i:
                current=diff(b[:,t,i],b[:,t,0])
                out[key]['minus_exploration']=metric(current)
                if new is not None:
                    prior=diff(a[:,t,i],a[:,t,0])
                    out[key]['change_in_contrast']=metric(diff(current,prior))
            if new is not None:
                out[key]['change_from_original']=metric(diff(b[:,t,i],a[:,t,i]))
    return out


def historical(root,e):
    folder=root/'receipts'/MODEL/e
    prior=[checked(folder/(s+'.jsonl'),baseline(root,s=='alf_pilot'),e,e=='none') for s in ('alf_pilot','alf_1')]
    require(gate(prior[0])['passed'])
    return prior


def report(root,group,e,paths):
    require(group in GROUPS and len(paths) in (1,2))
    pilot,old=historical(root,e)
    fresh=[checked(p,[entry(r,group) for r in baseline(root,i==0)],e,False) for i,p in enumerate(paths)]
    require(len({z['result'].get('fingerprint') for batch in [pilot,old]+fresh for z in batch
                 if z['result']['status'] in ('completed','truncated')})==1)
    screen=gate(fresh[0])
    out=dict(pilot=screen,gate=dict(behavior=screen['passed'],score=False))
    if len(fresh)==2:
        require(screen['passed'])
        out.update(parsed=sum(answer(r) is not None for r in fresh[1]),effects=compare(old,fresh[1]))
    return out


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]).resolve()
    print('index',build(root))
    old={e:historical(root,e)[1] for e in ('none','high')}
    data={e:dict(parsed=sum(answer(r) is not None for r in z),effects=compare(z)) for e,z in old.items()}
    (HERE/'historical.json').write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for e,r in data.items():
        print(e,r['parsed'],r['effects']['false_reject.swapped'])
