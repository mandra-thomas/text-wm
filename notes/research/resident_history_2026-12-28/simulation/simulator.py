"""Prospective ALFWorld text pilot. Supply unmodified games locally, never send them to a model."""
import collections, hashlib, json, re, itertools, sys
from pathlib import Path

def digest(s):
    return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',',':'), ensure_ascii=False)

def typename(obj):
    return obj.split('_bar_')[0]

def readings(game):
    problem = game['pddl_problem'].split('(:init')[1].split('(:goal')[0].lower()
    facts = collections.defaultdict(set)
    for x in re.findall(r'\(([^()]+)\)',problem):
        k,*args=x.split()
        facts[k].add(tuple(args))
    return facts

def plans(game):
    f=readings(game)
    rt=dict(f['receptacletype'])
    ot=dict(f['objecttype'])
    loc=dict(f['receptacleatlocation'])
    accessible={r for r in rt if (r,) not in f['openable'] and r in loc}
    objects={o:r for o,r in f['inreceptacle'] if r in accessible and (o,) in f['pickupable']
             and not any(o in pair for pair in f['inreceptacleobject'])}
    # The first real instance of each type suffices. Retain two sites per type.
    kept={}
    for o in sorted(objects):
        kept.setdefault(ot[o],o)
    objects={o:objects[o] for o in kept.values()}
    sites=collections.defaultdict(list)
    for r in sorted(accessible):
        if len(sites[rt[r]])<2: sites[rt[r]].append(r)
    accessible=set(itertools.chain.from_iterable(sites.values()))
    anchors=sorted(loc)
    allowed={o:{r for r in accessible if (rt[r],ot[o]) in f['cancontain']} for o in objects}
    for a,b in itertools.permutations(sorted(objects),2):
        if ot[a]==ot[b]: continue
        destinations=allowed[a]&allowed[b]
        for r,t in itertools.permutations(sorted(destinations),2):
            if loc[r]==loc[t]: continue
            neutral=next((z for z in anchors if loc[z] not in (loc[r],loc[t])),None)
            if not neutral: continue
            yield (a,b,r,t,neutral,objects[a],objects[b])

def verify_assets(root, manifest):
    expected={p:h for h,p in (s.split(None,1) for s in manifest.read_text().splitlines() if s and not s.startswith('#'))
              if p.startswith(('json_2.1.1/valid_seen/', 'json_2.1.1/valid_unseen/', 'logic/'))
              and p.endswith(('game.tw-pddl','initial_state.pddl','alfred.pddl','alfred.twl2'))}
    assert len(expected)==890, len(expected)
    for p,h in expected.items():
        assert digest((root/p).read_bytes())==h,p
    return sorted(p for p in expected if p.endswith('game.tw-pddl'))

def select(root, manifest):
    eligible=collections.defaultdict(list)
    for path in verify_assets(root,manifest):
        g=root/path
        game=json.loads(g.read_bytes())
        if game.get('solvable') is not True: continue
        scene=int(g.parts[-3].split('-')[-1])
        eligible[(g.parts[-4],scene//100)].append((len(game['pddl_problem']),path,scene))
    rows=[]
    used=set()
    nouns=collections.Counter()
    sites=collections.Counter()
    for wave,split in enumerate(['valid_seen','valid_unseen']+3*['valid_seen']):
        for bucket in [0,2,3,4]:
            for size,path,scene in sorted(eligible[split,bucket]):
                if scene in used: continue
                game=json.loads((root/path).read_bytes())
                def score(p):
                    a,b,r,t=map(typename,p[:4])
                    return (int(r==t),int(r in {'cabinet','drawer','garbagecan','toilet','stoveburner'}),
                            int(t in {'cabinet','drawer','garbagecan','toilet','stoveburner'}),
                            nouns[a],sites[r],nouns[b],sites[t],digest(canonical([path,p])))
                # A hidden move must never complete a native placement goal.
                # Screen simple goals here. Every transition still has its own
                # terminal-state check, including complex or implicit goals.
                kind,obj,_,site,_=Path(path).parts[-3].lower().split('-')
                def safe(p):
                    return not (kind=='pick_and_place_simple' and obj in map(typename,p[:2])
                                and site in map(typename,p[2:4]))
                p=min(filter(safe,plans(game)),key=score,default=None)
                if not p: continue
                used.add(scene)
                nouns[typename(p[0])]+=1
                sites[typename(p[2])]+=1
                idx=len(rows)
                rows.append(dict(id=f'smoke{idx+1:02d}' if wave==0 else f'pilot{idx-3:02d}',
                                 split=split,scene=scene,path=path,plan=p,game_sha256=digest((root/path).read_bytes())))
                break
            else: raise ValueError((split,bucket))
    assert len(rows)==len(used)==20
    return rows

def save(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(canonical(data)+'\n')
    tmp.replace(path)
def new_env(path):
    from textworld.envs.pddl import PddlEnv
    from textworld import EnvInfos
    env=PddlEnv(EnvInfos(admissible_commands=True,facts=True))
    env.load(str(path))
    # Fixed aliases by immutable instance ID, never current coordinates or discovery order.
    aliases={}
    count=collections.Counter()
    for k,info in sorted(env._entity_infos.items()):
        if info.type in ('object','receptacle') and '_bar_' in k:
            count[typename(k)]+=1
            info.name=aliases[k]=f'{typename(k)} {count[typename(k)]}'
    assert len(set(aliases.values()))==len(aliases)
    return env,aliases

def facts(s):
    return {(f.name,*(arg.name for arg in f.arguments)) for f in s.facts}

def snapshot(s):
    return dict(feedback=s.feedback,facts_sha256=digest(canonical(sorted(facts(s)))),
                commands_sha256=digest(canonical(s.admissible_commands)))

def held(fs):
    return sorted(f[2] for f in fs if f[0]=='holds')

def execute(env,plan,positive,alternate):
    a,b,r,t,z,sa,sb=plan
    ra,rb=(r,t) if positive else (t,r)
    s=env.reset()
    trace=[dict(command='reset',**snapshot(s))]
    assert not s.won and not held(facts(s))
    def step(command,expected=True):
        nonlocal s
        assert (command in s.admissible_commands)==expected,(command,expected,s.admissible_commands)
        old=facts(s)
        s,score,done=env.step(command)
        trace.append(dict(command=command,applicable=expected,done=done,score=score,**snapshot(s)))
        assert not done and not score,(command,score,done)
        assert bool(s['_last_action'])==expected
        if expected:
            assert s.feedback!='Nothing happens.'
        else:
            assert s.feedback=='Nothing happens.' and old==facts(s)
        return s.feedback
    at=None
    for item,source,dest in [(a,sa,ra),(b,sb,rb)]:
        if at!=source: step('go to '+source)
        step(f'take {item} from {source}')
        assert held(facts(s))==[item]
        if source!=dest: step('go to '+dest)
        step(f'move {item} to {dest}')
        assert held(facts(s))==[] and ('inreceptacle',item,dest) in facts(s)
        at=dest
    step('go to '+z)
    first=step('look')
    inv=step('inventory')
    history=f'> look\n{first}\n> inventory\n{inv}'
    assert inv=='You are not carrying anything.'
    assert not any(w in history for w in (a,b,'Your task','_bar_'))
    fs=facts(s)
    assert not held(fs)
    assert {f for f in fs if f[0]=='inreceptacle' and f[1] in (a,b)}=={('inreceptacle',a,ra),('inreceptacle',b,rb)}
    assert not any(('openable',site) in fs for site in (r,t))
    sites=dict(f[1:] for f in fs if f[0]=='receptacleatlocation')
    assert sites[z]!=sites[r] and sites[z]!=sites[t] and sites[r]!=sites[t]
    for obj,site in [(a,ra),(b,rb)]:
        assert {f[2] for f in fs if f[:2]==('objectatlocation',obj)}=={sites[site]}
    pre=len(trace)
    expected=bool(positive)!=bool(alternate)
    dest=t if alternate else r
    step('go to '+dest)
    before=facts(s)
    assert ('atlocation','agent1',sites[dest]) in before
    assert ('pickupable',a) in before and ('holdsany','agent1') not in before
    assert (('inreceptacle',a,dest) in before)==expected
    assert (f'take {b} from {dest}' in s.admissible_commands)!=expected
    step(f'take {a} from {dest}',expected)
    assert held(facts(s))==([a] if expected else [])
    return dict(positive=positive,alternate=alternate,history=history,pre=pre,trace=trace,
                pre_facts=sorted(fs),success=int(bool(held(facts(s)))))

def simulate(args):
    root,out,row=args
    dest=out/'receipts'/(row['id']+'.json')
    if dest.exists():
        receipt=json.loads(dest.read_text())
        assert receipt['row']==row and receipt['source_sha256']==digest(Path(__file__).read_bytes())
        return receipt['case']
    assert digest((root/row['path']).read_bytes())==row['game_sha256']
    env,aliases=new_env(root/row['path'])
    plan=[aliases[x] for x in row['plan']]
    a,b,r,t,z,sa,sb=plan
    runs=[]
    for positive in (True,False):
        main=execute(env,plan,positive,False)
        alt=execute(env,plan,positive,True)
        assert main['trace'][:main['pre']]==alt['trace'][:alt['pre']]
        assert main['pre_facts']==alt['pre_facts']
        runs.extend([main,alt])
    assert len({x['history'] for x in runs})==1
    assert len({x['trace'][x['pre']-1]['commands_sha256'] for x in runs})==1
    assert [x['success'] for x in runs]==[1,0,0,1]
    plus,minus=[set(tuple(f) for f in x['pre_facts']) for x in (runs[0],runs[2])]
    changed=sorted(plus^minus)
    assert all(k.removeprefix('not_') in ('inreceptacle','objectatlocation') and o in (a,b)
               for k,o,*_ in changed),changed
    case=dict(id=row['id'],scene=row['scene'],split=row['split'],history=runs[0]['history'],
              action=f'go to {r}; take {a} from {r}',target=a,other=b,location=r,alternative=t,
              win=runs[0]['success'],loss=runs[2]['success'])
    save(dest,dict(row=row,case=case,runs=runs,aliases=aliases,changed=changed,
                   source_sha256=digest(Path(__file__).read_bytes())))
    print('verified',row['id'],flush=True)
    return case

def main():
    import argparse, concurrent.futures, os, importlib.metadata as md
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('manifest',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('stage',choices=['smoke','pilot'])
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    assert __debug__ and os.environ.get('PYTHONHASHSEED')=='0'
    assert md.version('textworld')=='1.8.0' and md.version('fast-downward-textworld')=='20.6.4'
    out=args.out
    (out/'receipts').mkdir(parents=True,exist_ok=True)
    rows=json.loads(canonical(select(args.root,args.manifest)))
    design_hash=digest(canonical(rows))
    if args.stage=='smoke':
        save(out/'plan.json',rows)
        batch=rows[:4]
    else:
        gate=json.loads((out/'smoke.json').read_text())
        assert gate['pass'] is True and gate['plan_sha256']==design_hash and gate['source_sha256']==digest(Path(__file__).read_bytes())
        batch=rows[4:]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        cases=list(pool.map(simulate,[(args.root,out,r) for r in batch]))
    assert len({c['scene'] for c in cases})==len(batch)
    assert len({c['target'] for c in cases})>=4 and len({c['location'] for c in cases})>=4
    save(out/('smoke_cases.json' if args.stage=='smoke' else 'cases.json'),cases)
    save(out/(args.stage+'.json'),{'pass':True,'count':len(batch),'plan_sha256':design_hash,
          'source_sha256':digest(Path(__file__).read_bytes()),'cases_sha256':digest(canonical(cases)),
          'receipts':{r['id']:digest((out/'receipts'/(r['id']+'.json')).read_bytes()) for r in batch}})

if __name__=='__main__':
    main()
