"""Reconstruction from prompt IDs and literal replies only. Run with project Python."""
import collections as co
import gzip
import hashlib
import itertools as it
import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent.parent / 'checkpoint_0520'
out = Path(__file__).with_name('check.json')
states = ('correct','incorrect','tied','unresolved')
patterns = ('YY','YN','NY','NN','Y?','N?','?Y','?N','??')
def count(items, labels):
    c=co.Counter(items)
    assert set(c) <= set(labels)
    return {s:c[s] for s in labels}

def load(model):
    path=base/(model+'-comparative.json.gz')
    payload=path.read_bytes()
    raw=json.loads(gzip.decompress(payload))
    rows=co.defaultdict(dict)
    shards=co.defaultdict(set)
    owners={}
    for r in raw:
        panel,mode,scenario,dictionary,n,listing,order,obs=r['id'].split('/')
        s=int(scenario)
        assert panel=='mode' and mode==r['mode'] and s in range(64) and r['literal'] in (0,1,None)
        assert owners.setdefault((mode,s),r['shard'])==r['shard']
        shards[r['shard']].add((mode,s))
        key=(s,int(n),listing,order,dictionary,obs)
        assert key not in rows[mode]
        rows[mode][key]=r['literal']
    assert {'short','native'} <= set(rows) <= {'short','native','worked'}
    assert {k[0] for k in rows['short']}==set(range(64))
    for mode,d in rows.items():
        expected={(s,n,listing,order,mapping,obs)
            for s,n,listing,obs in it.product({k[0] for k in d},(2,18),'AB','AB')
            for mapping,order in [('bare','none'),*it.product(('aligned','swapped'),'AB')]}
        assert set(d)==expected and set(d)<=set(rows['short'])
    return rows,shards,dict(rows=len(raw),sha256=hashlib.sha256(payload).hexdigest(),
                             literal=co.Counter(str(r['literal']) for r in raw))

def pair(d,s,n,listing,order,mapping):
    ab=''.join({1:'Y',0:'N',None:'?'}[d[s,n,listing,order,mapping,o]] for o in 'AB')
    ranked=ab if n==18 else ab[::-1]
    state='unresolved' if '?' in ab else 'correct' if ranked=='YN' else 'incorrect' if ranked=='NY' else 'tied'
    return state,ab,ranked,ab if listing=='A' else ab[::-1]

def summarize(pairs):
    return dict(total=len(pairs),status=count((p[0] for p in pairs),states),
                AB=count((p[1] for p in pairs),patterns),correct_first=count((p[2] for p in pairs),patterns),
                listed_first=count((p[3] for p in pairs),patterns))

def estimate(blocks):
    idx=sorted(blocks)
    sizes=np.array([len(blocks[b]) for b in idx])
    sums=np.array([sum(blocks[b]) for b in idx])
    weights=np.random.default_rng(291529).multinomial(len(idx),[1/len(idx)]*len(idx),size=10000)
    reps=(weights@sums)/(weights@sizes)
    return dict(mean=float(sums.sum()/sizes.sum()),ci95=np.quantile(reps,[.025,.975]).tolist(),
                blocks=idx,counts=sizes.tolist(),sums=sums.tolist())

def cohort(rows,scenarios,mode):
    bare={}
    a={}
    c={}
    for s,n,l in it.product(scenarios,(2,18),'AB'):
        bare[s,n,l]=pair(rows[mode],s,n,l,'none','bare')
        for order in 'AB':
            for mapping in ['aligned','swapped']:
                dest=a if (n==18)==(mapping=='aligned') else c
                dest[s,n,l,order]=pair(rows[mode],s,n,l,order,mapping)
    diff=co.defaultdict(list)
    for k in a:
        diff[k[0]//4].append(int(a[k][0]=='correct')-int(c[k][0]=='correct'))
    return (bare,a,c),dict(bare=summarize(list(bare.values())),agreement=summarize(list(a.values())),
                    conflict=summarize(list(c.values())),agreement_minus_conflict=estimate(diff))

def transitions(short,other,keys):
    def cross(x,y,ks):
        return {label:count((y[k][0] for k in ks if x[k][0]==label),states) for label in states}
    sb,sa,sc=short
    ob,oa,oc=other
    bkeys=sorted({k[:3] for k in keys})
    assert len(bkeys)*2==len(keys)
    def grouped(x,y):
        return count(('both' if x[k][0]==y[k][0]=='correct' else 'agreement_only' if x[k][0]=='correct'
                      else 'conflict_only' if y[k][0]=='correct' else 'neither' for k in keys),
                      ('both','agreement_only','conflict_only','neither'))
    losses=[k for k in keys if sc[k][0]!='correct']
    recoveries=[k for k in losses if oc[k][0]=='correct']
    joint=co.Counter(' '.join([sa[k][0],sc[k][0],oa[k][0],oc[k][0]]) for k in keys)
    return dict(unique_bare=len(bkeys),expanded=len(keys),bare=cross(sb,ob,bkeys),
        agreement=cross(sa,oa,keys),conflict=cross(sc,oc,keys),
        short_joint=grouped(sa,sc),comparison_joint=grouped(oa,oc),joint_transition=joint,
        short_conflict_losses=len(losses),conflict_recoveries=len(recoveries),
        recovered_with_agreement_correct=sum(oa[k][0]=='correct' for k in recoveries),
        recovered_with_bare_correct=sum(ob[k[:3]][0]=='correct' for k in recoveries),
        recovered_with_both_correct=sum(oa[k][0]==ob[k[:3]][0]=='correct' for k in recoveries),
        recovered_by_short_conflict_status=count((sc[k][0] for k in recoveries),states))

def compare(rows,mode,scenarios):
    short,result=cohort(rows,scenarios,'short')
    other,alt=cohort(rows,scenarios,mode) if mode!='short' else (short,result)
    keys=sorted(short[1])
    eligible=[k for k in keys if short[0][k[:3]][0]=='correct']
    answer={'scenarios':scenarios,'short':result,'from_short_bare_success':transitions(short,other,eligible)}
    if mode!='short':
        answer[mode]=alt
        answer['all_transitions']=transitions(short,other,keys)
        delta=co.defaultdict(list)
        for k in keys:
            delta[k[0]//4].append(sum(sign*((x[1][k][0]=='correct')-(x[2][k][0]=='correct'))
                                         for sign,x in [(1,other),(-1,short)]))
        answer['comparison_minus_short_gap']=estimate(delta)
    return answer

report={'notes':{'AB':'Yes/No in observed code A then B order. correct_first puts statistical target first. listed_first puts first listed code first.',
                 'bootstrap':'Paired strict accuracy difference. Each estimate resets NumPy default_rng to 291529, 10000 multinomial resamples, ascending block IDs, percentile 95% with linear quantiles.',
                 'transition':'Rows short, columns comparison. With short alone comparison is identical. joint_transition keys are short agreement, short conflict, comparison agreement, comparison conflict.',
                 'loss':'Short conflict other than strictly correct. Eligibility fixed by short bare strictly correct, duplicated over dictionary order in mapping comparisons only.'}}
for model in ['gemma','qwen']:
    rows,shards,meta=load(model)
    report[model]={'input':meta,'cohorts':{}}
    groups={mode:sorted(set(k[0] for k in d)) for mode,d in rows.items()}
    groups.update({shard:sorted(s for _,s in items) for shard,items in shards.items()})
    for name,scenarios in groups.items():
        mode=name.split('-')[0]
        ans=compare(rows,mode,scenarios)
        report[model]['cohorts'][name]=ans
        x=ans['from_short_bare_success']
        print(model,name,'eligible,loss,recovered',x['expanded'],x['short_conflict_losses'],x['conflict_recoveries'],'joint',x['comparison_joint'])
        for tag in dict.fromkeys(['short',mode]):
            t=ans[tag]
            e=t['agreement_minus_conflict']
            print(' ',tag,[list(t[k]['status'].values()) for k in ('bare','agreement','conflict')],e['mean'],e['ci95'])
out.write_text(json.dumps(report,indent=2)+'\n')
