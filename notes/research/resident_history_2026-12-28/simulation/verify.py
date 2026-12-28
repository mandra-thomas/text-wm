"""Audit locally held ALFWorld replay receipts without loading the simulator."""
from collections import Counter
from pathlib import Path
import json, sys, hashlib

def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()

def read(p):
    return json.loads(p.read_bytes())

def verify(out,stages):
    assert __debug__
    rows=read(out/'plan.json')
    assert len({r['scene'] for r in rows})==len({r['path'] for r in rows})==len(rows)==20
    summary={}
    for stage in stages:
        gate=read(out/(stage+'.json'))
        cases=read(out/('smoke_cases.json' if stage=='smoke' else 'cases.json'))
        subset=rows[:4] if stage=='smoke' else rows[4:]
        assert gate['pass'] is True and gate['count']==len(cases)==len(subset)
        assert gate['plan_sha256']==sha(canonical(rows))
        assert gate['cases_sha256']==sha(canonical(cases))
        assert gate['source_sha256']==sha(Path(__file__).with_name('simulator.py').read_bytes())
        lengths=[]
        for row,c in zip(subset,cases):
            p=out/'receipts'/(c['id']+'.json')
            assert gate['receipts'][c['id']]==sha(p.read_bytes())
            d=read(p)
            assert d['row']==row and d['case']==c and d['source_sha256']==gate['source_sha256']
            assert [c[k] for k in ('scene','id','split')]==[row[k] for k in ('scene','id','split')]
            a,b,r,t=[c[k] for k in ('target','other','location','alternative')]
            assert [a,b,r,t]==[d['aliases'][k] for k in row['plan'][:4]]
            assert a!=b and r!=t and c['win']==1 and c['loss']==0
            assert c['action']==f'go to {r}; take {a} from {r}'
            runs=d['runs']
            assert len(runs)==4
            assert len({x['trace'][x['pre']-1]['commands_sha256'] for x in runs})==1
            assert len({canonical(x['trace'][0]) for x in runs})==1
            for i,x in enumerate(runs):
                pos,alt=i<2,bool(i%2)
                assert x['positive']==pos and x['alternate']==alt
                dest=t if alt else r
                hit=pos!=alt
                trace=x['trace']
                pre=x['pre']
                lengths.append(len(trace)-1)
                assert len(trace)==pre+2 and trace[0]['command']=='reset'
                if alt:
                    assert trace[:pre]==runs[i-1]['trace'][:pre]
                assert all(not s['done'] and s['score']==0 for s in trace[1:])
                assert all(s['applicable'] for s in trace[1:-1])
                assert [s['command'] for s in trace[-4:]]==['look','inventory',f'go to {dest}',f'take {a} from {dest}']
                assert c['history']==x['history']=='\n'.join('> '+s['command']+'\n'+s['feedback'] for s in trace[-4:-2])
                fs=set(map(tuple,x['pre_facts']))
                assert trace[pre-1]['facts_sha256']==sha(canonical(sorted(fs)))
                assert not any(f[0] in ('holds','holdsany') for f in fs)
                assert ('inreceptacle',a,r if pos else t) in fs and ('inreceptacle',b,t if pos else r) in fs
                assert ('openable',dest) not in fs and ('pickupable',a) in fs
                assert x['success']==int(hit) and trace[-1]['applicable']==hit
                assert (trace[-2]['facts_sha256']!=trace[-1]['facts_sha256'])==hit
                assert trace[-1]['feedback']==(f'You pick up the {a} from the {dest}.' if hit else 'Nothing happens.')
            diff=set(map(tuple,runs[0]['pre_facts']))^set(map(tuple,runs[2]['pre_facts']))
            assert diff==set(map(tuple,d['changed']))
            assert Counter(f[0] for f in diff if not f[0].startswith('not_'))=={'inreceptacle':4,'objectatlocation':4}
            assert all(f[1] in (a,b) and f[0].removeprefix('not_') in ('inreceptacle','objectatlocation') for f in diff)
        summary[stage]=dict(scenes=len(cases),runs=len(lengths),commands=sum(lengths),minimum_commands=min(lengths),
             maximum_commands=max(lengths),distinct_target_types=len({c['target'].rsplit(' ',1)[0] for c in cases}),
             distinct_primary_location_types=len({c['location'].rsplit(' ',1)[0] for c in cases}),
             split_counts=dict(Counter(c['split'] for c in cases)))
    return summary

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),sys.argv[2:] or ['smoke','pilot']),indent=2,sort_keys=True))
