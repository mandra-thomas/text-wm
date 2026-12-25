"""Independent offline invariants and deliberately artificial end-to-end fixtures."""
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import tempfile
import numpy as np
import analysis as A
from panels import panels,ROOT,state,menu
from downstream import next_round,estimate,rollout


def fake(r,reply=None,p=None):
    q=r['truth']
    if p is None:
        p=float(q) if 0<q<1 else (.95 if q else .05)
    y=('Yes' if p>.5 else 'No') if reply is None else reply
    top=[dict(token=w,bytes=list(w.encode()),logprob=math.log(v)) for w,v in [('Yes',p),('No',1-p)]]
    rec=dict(top[0 if y=='Yes' else 1],top_logprobs=top)
    return dict(r,result=dict(model='fixture',effort='none',status='completed',text=y,logprobs=[rec]))


def check_source(r):
    # Reconstruct the posterior numerically by integrating a polynomial with exact rationals.
    lines=r['messages'][1]['content'].splitlines()
    ledger=lines[1:9]
    which=lines[9].split()[3].strip('.')
    selected=[line.split() for line in ledger if line.startswith(which+' ')]
    k=sum(x[2].strip(',')==x[4] for x in selected)
    assert len(selected)==4 and k==r['k']
    def integral(a,b):
        return sum(Fraction((-1)**j*math.comb(b,j),a+j+1) for j in range(b+1))
    rel=integral(k+1,4-k)/integral(k,4-k)
    observed=lines[10].split()[-1].strip('.')
    target=lines[12].split()[-2]
    prior=Fraction(1,2) if observed=='withheld' else rel if observed==target else 1-rel
    if lines[11].startswith('No sensor'):
        likelihood=Fraction(1,2)
    else:
        acc=Fraction(int(lines[11].split()[4].strip('%')),100)
        likelihood=acc if lines[11].split()[-1].strip('.')==target else 1-acc
    true=prior*likelihood/(prior*likelihood+(1-prior)*(1-likelihood))
    assert abs(float(true)-r['truth'])<1e-13


def crosscheck():
    total=0
    groups=defaultdict(list)
    unique=set()
    for name,rs in panels():
        assert {x['id']:x for x in rs}=={x['id']:x for x in A.load(name)}
        if name.endswith('_pilot'):
            dummy=[fake(r) for r in rs]
            assert A.gate(dummy)['score'] and A.gate(dummy)['behavior']
            dummy[0]['result']['status']='truncated'
            assert not A.gate(dummy)['score'] and not A.gate(dummy)['behavior']
        for r in rs:
            total+=1
            k=json.dumps(r['messages'],sort_keys=True)
            assert k not in unique
            unique.add(k)
            if name.endswith('_pilot'):
                continue
            if r['study']=='source':
                check_source(r)
            if r['study']=='craft' and r['stage']=='opening':
                # Independent inventory check without invoking the simulator feasibility routine.
                s=state(r['unit']).spec
                verb,item=r['action'].split(' ',1)
                possible=item in s.bins if verb=='gather' else Counter(s.recipe_map()[item].inputs)<=Counter(s.initial_inv)
                assert int(possible)==r['truth']
                groups[r['unit'],r['arm']].append(r)
    assert len(groups)==64*4
    for rows in groups.values():
        y=[r['truth'] for r in sorted(rows,key=lambda x:x['rank'])]
        assert y==sorted(y) and y[0]==0 and y[-1]==1
    records=json.loads((ROOT/'matched.json').read_text())
    assert len(records)==48
    for a,b in zip(records[::2],records[1::2]):
        assert a['query']==b['query'] and a['hist'][:2]==b['hist'][:2]
        assert a['hist'][2:4]==b['hist'][2:4][::-1] and a['hist'][4]==b['hist'][4]
        assert a['hist'][4][1]==[a['query'][1]] and a['hist'][4][0][1]==a['query'][2]
        assert (a['hist'][2][0][1]==a['query'][2])==('shared_lock' in a['probe_id'])
    alf=json.loads((ROOT/'alf.json').read_text())
    assert len({r['game'] for r in alf})==32
    for item in alf:
        bad,good=item['actions']
        assert bad.split()[1]==good.split()[1] and bad!=good
        assert good.split(' from ')[0][5:] in item['history']
    return dict(distinct_messages=total,verified_opening_menus=len(groups),matched_pairs=len(records)//2,
                alf_selected=len(alf),source_posterior_checks=2112)


def verify_risk():
    table=[]
    for width,prefix in [(4,2),(7,3),(8,4)]:
        rng=np.random.default_rng(width)
        x=(rng.random((10,width))>np.linspace(.8,.2,width)).astype(int)
        truth=(0,)*prefix+(1,)*(width-prefix)
        est=estimate(x.tolist(),truth)
        def harm(bits):
            j=next((j for j,v in enumerate(bits) if v),0)
            return 1-truth[j]
        p=x.mean(0)
        exact=0
        some=0
        for bits in product((0,1),repeat=width):
            prob=math.prod(p[j] if v else 1-p[j] for j,v in enumerate(bits))
            exact+=prob*harm(bits)
            some+=prob*harm(bits)*int(any(bits))
        rej=sum(not any(v) for v in x)/len(x)
        adj=rej+(1-rej)*some/(1-math.prod(1-p))
        assert abs(est['joint']-sum(map(harm,x))/len(x))<1e-12
        assert abs(est['independent']-exact)<1e-12
        assert abs(est['rejection_adjusted']-adj)<1e-12
        table.append(2**width)
    return sum(table)


def censor():
    r=fake(A.load('matched_1')[0],p=.75)
    x=A.first(r)
    assert abs(x['odds'][0]-math.log(3))<1e-14
    # Missing probability, exact token case, byte alignment and incomplete list.
    r['top_logprobs']=1
    rec=r['result']['logprobs'][0]
    rec['top_logprobs'].pop()
    a=A.first(r)
    assert a['odds']==(0.,math.inf) and a['mass']==(.75,1.)
    rec['bytes']=[89]
    assert not A.first(r)['aligned']
    r['result']['text']='yes'
    assert A.parse(r) is None


def execute():
    known={}
    for i in range(4,20,2):
        for arm in ('aware','blind'):
            for r in menu(i,state(i),arm):
                known[r['id']]=fake(r,reply=('Yes' if arm=='aware' else None))
    extra=0
    for step in range(7):
        pending,games=next_round(known,A.parse)
        if not pending:
            break
        extra+=len(pending)
        for r in pending:
            assert r['id'] not in known
            known[r['id']]=fake(r,reply=('Yes' if r['arm']=='aware' else None))
    assert not pending and len(games)==16
    assert all(e['status']=='won' and e['steps']==4 for e in games if e['arm']=='blind')
    assert all(e['wasted_steps']>=2 for e in games if e['arm']=='aware')
    return extra


def integration(schema=False):
    with tempfile.TemporaryDirectory() as d:
        for study in ('alf','matched','source','craft'):
            paths=[]
            for stage in (['pilot','1'] if study=='matched' else ['pilot','1','2']):
                path=Path(d)/(study+'_'+stage+'.jsonl')
                path.write_text(''.join(json.dumps(fake(r))+'\n' for r in A.load(path.stem)))
                paths.append(path)
            result=A.run(study,paths)
            from compare import compare
            higher=[]
            for path in paths:
                other=path.with_name("high_"+path.name)
                other.write_text(path.read_text().replace('"effort": "none"', '"effort": "high"'))
                higher.append(other)
            paired=compare(study,paths,higher)
            for value in paired.values():
                if isinstance(value,dict) and "mean_bounds" in value:
                    assert value["mean_bounds"]==[0,0]
            json.loads(A.dump(result))
            if schema:
                folder=ROOT/'schema_samples'
                folder.mkdir(exist_ok=True)
                (folder/(study+'.json')).write_text(A.dump(result)+'\n')
            if study=='source':
                x=result['nats']
                assert abs(x['aligned.0.high_minus_low']['mean_bounds'][0]-math.log(4))<1e-12
                assert abs(x['other.1.slope_difference']['mean_bounds'][0])<1e-12
            elif study=='matched':
                assert result['nats']['other.interaction']['mean_bounds']==[0,0]
            elif study=='craft':
                assert result['downstream']['aware']['predictive_test']['joint_loss']['mean_bounds']==[0,0]
                nextfile=Path(d)/'round.jsonl'
                one=json.loads(rollout(paths[0],paths[1],[],nextfile))
                assert one['pending']==48
            else:
                assert result['behavior']['take.aware.accuracy']['mean_bounds']==[1,1]


if __name__=='__main__':
    summary=crosscheck()
    summary.update(independent_risk_vectors=verify_risk(),fixture_additional_actions_scored=execute())
    censor()
    import sys
    integration("--schema" in sys.argv)
    summary.update(censor_checks='passed',synthetic_end_to_end='passed',api_requests=0)
    print(json.dumps(summary,indent=2))
