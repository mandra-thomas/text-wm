"""Analyze all 64 houses and enumerate unresolved binary outcomes as a check."""
from pathlib import Path
from collections import Counter
from itertools import product
import gzip, json, hashlib, math
import numpy as np
from formats import analyze

root=Path(__file__).resolve().parent
src=root/'observations.json.gz'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((root/'checks.json').read_text())['numerical_export_sha256']
rows=json.load(gzip.open(src))
prior=json.load(gzip.open(root.parents[1]/'deepseek_formats_1236/observations.json.gz'))
assert len(rows)==len(prior)==5120
assert all(x=={k:v for k,v in y.items() if k!='winner'} for x,y in zip(prior,rows) if x['status']!='unsent')
assert Counter(x['status'] for x in rows)==dict(completed=5118,malformed=1,uncertain_charge=1)
for x in rows:
    a,b=x['yes_logp'],x['no_logp']
    if x['status']=='uncertain_charge':
        assert x['answer'] is a is b is x['mass'] is None
        x['score']=None
    else:
        assert max(a,b)<=0 and abs(math.exp(a)+math.exp(b)-x['mass'])<1e-9
        assert (x['answer'] in (0,1))==(x['status']=='completed')
        x['score']=a-b
forgiving=[dict(x,answer=0,status='completed') if x['status']=='malformed' else x for x in rows]
results=analyze(rows)
# Independently test the primary contrast using both extreme values for
# the missing score and both assignments for each unresolved answer.
def totals(data):
    out={}
    for field in ['answer','score']:
        counts=[]
        for f in ['table','tickets']:
            cells={(x['house'],x['rule'],x['first'],x['entry'],x['arm'],x['cue']):x[field]
                   for x in data if x['form']==f and x['entry']!='none'}
            n=0
            for h,t,l,e in product(range(64),(2,18),'AB','AB'):
                a,b,c,d=[cells[h,t,l,e,m,k] for m in ['aligned','exchanged'] for k in 'AB']
                n+=int(a>b and c<d)
            counts.append(n)
        name='reply' if field=='answer' else field
        out['table/'+name+'/directed'],out['tickets/'+name+'/directed']=counts
        out[name+'/ticket_minus_table']=counts[1]-counts[0]
    out['interaction']=out['reply/ticket_minus_table']-out['score/ticket_minus_table']
    return out
trials=[]
for a,b,s in product((0,1),(0,1),(-math.inf,math.inf)):
    trials.append(totals([dict(x,answer=a,score=s) if x['status']=='uncertain_charge' else
                          dict(x,answer=b) if x['status']=='malformed' else x for x in rows]))
for k,stat in trials[0].items():
    v=results['estimates'][k]
    assert v['n']==512 and v['lower']<=min(t[k] for t in trials) and v['upper']>=max(t[k] for t in trials)
def save(name,x):
    (root/name).write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
assert json.loads((root/'bounds.json').read_bytes())==results
save('punctuation.json',analyze(forgiving))
save('extremes.json',trials)
for k in trials[0]:
    v=results['estimates'][k]
    print(k,v['lower'],v['upper'],np.round(np.array(v['interval'])*100,3),np.round(np.array([np.min(v['omitted']),np.max(v['omitted'])])*100,3))

# Sharpen the primary bounds by retaining each known card in incomplete pairs.
# Use all eight combinations of unresolved signs. No artificial score is exported.
from formats import weights
by_block=[]
for a,b,s in product((0,1),(0,1),(-math.inf,math.inf)):
    filled=[dict(x,answer=a,score=s) if x['status']=='uncertain_charge' else
            dict(x,answer=b) if x['status']=='malformed' else x for x in rows]
    cells={(x['house'],x['rule'],x['first'],x['entry'],x['form'],x['arm'],x['cue']):x for x in filled}
    block=np.zeros((16,7),dtype=int)
    for h,r,l,e in product(range(64),(2,18),'AB','AB'):
        events=[]
        for field,f in product(['answer','score'],['table','tickets']):
            def gap(m):
                u,v=(cells[h,r,l,e,f,m,c][field] for c in 'AB')
                return u-v
            events.append(int(gap('aligned')>0 and gap('exchanged')<0))
        i,j,k,l2=events
        block[h//4]+=[i,j,j-i,k,l2,l2-k,(j-i)-(l2-k)]
    assert list(block.sum(axis=0))==list(trials[len(by_block)].values())
    by_block.append(block)
arr=np.stack(by_block)
lo,hi=arr.min(0),arr.max(0)
assert np.array_equal(lo.sum(0),arr.sum(1).min(0))
assert np.array_equal(hi.sum(0),arr.sum(1).max(0))
sharp={}
for i,name in enumerate(trials[0]):
    x=lo[:,i];y=hi[:,i]
    sharp[name]=dict(opportunities=512,events=[int(x.sum()),int(y.sum())],
                     bounds=[float(x.sum()/512),float(y.sum()/512)],
                     interval=[float(np.quantile(weights@x/512,.025)),float(np.quantile(weights@y/512,.975))],
                     omitted=np.stack([(x.sum()-x)/480,(y.sum()-y)/480],axis=1).tolist(),
                     block_min=x.tolist(),block_max=y.tolist())
save('sharp.json',sharp)

# For secondary reply endpoints the bare denominators are fully observed.
# Enumerate literal completions only. No probability is substituted.
answers=[]
for a,b in product((0,1),repeat=2):
    trial=[dict(x,answer=a) if x['status']=='uncertain_charge' else
           dict(x,answer=b) if x['status']=='malformed' else x for x in rows]
    answers.append(analyze(trial)['estimates'])
secondary={}
for name in results['estimates']:
    if 'reply/' not in name or 'directed' in name or 'ticket_minus' in name:
        continue
    vs=[u[name] for u in answers]
    assert len({v['n'] for v in vs})==1
    lower=min(vs,key=lambda v:v['lower'])
    upper=max(vs,key=lambda v:v['upper'])
    secondary[name]=dict(n=lower['n'],minimum=lower['lower'],maximum=upper['upper'],
                         bounds=[lower['bounds'][0],upper['bounds'][1]],
                         blocks=lower['blocks'],assignments=[v['lower'] for v in vs],
                         interval_envelope=[min(v['interval'][0] for v in vs),
                                            max(v['interval'][1] for v in vs)])
save('reply_sensitivity.json',secondary)
