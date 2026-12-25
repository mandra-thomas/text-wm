"""Independent symbolic replay of all saved paths, transitions and physical bounds.

Uses only the environment's static roster and message renderer. Does not call
the candidate generator, order functions, simulator transitions, or evaluate.py.
"""
from functools import lru_cache
import hashlib, json, random
from pathlib import Path
from dep_env import make_episode, EnvState
ROOT=Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT/name).read_bytes())
def sha(raw):
    return hashlib.sha256(raw.encode()).hexdigest()
def audit():
    data=load('episodes_games.json')
    source=load('cache.json')
    diagnostics=load('episodes.json')
    cfg=load('freeze.json')
    sizes={}
    n=0; pairs=0; joint=0
    for j,(row,archive) in enumerate(zip(data,source,strict=True)):
        mode=['explicit','history_only'][j//90]
        depth=(j//30)%3+2
        gid=f'dscl_{mode[:4]}_d{depth}_{j%30:03d}'
        assert row['game']==archive['game']==gid
        sp=make_episode(int(sha('20261218|'+gid)[:8],16),gid,'confirmatory',depth,mode)
        graph={r.output:r.inputs for r in sp.recipes}
        gather=[]; craft=[]; priority={}
        stack=[(sp.goal_item,0)]
        while stack:
            obj,level=stack.pop()
            if obj in graph:
                craft.append('craft '+obj)
                stack.extend((t,level+1) for t in reversed(graph[obj]))
            elif obj not in sp.initial_inv:
                gather.insert(0,'gather '+obj)
            priority[obj]=level
        actions=craft+gather
        bit={a.split(' ',1)[1]:1<<i for i,a in enumerate(actions)}
        deps=[sum(bit.get(o,0) for o in graph.get(a.split(' ',1)[1],())) for a in actions]
        @lru_cache(None)
        def bounds(left,ban):
            if not left: return 0,0
            limits=[]
            for i in range(len(actions)):
                b=1<<i
                if b&left and not b&ban:
                    limits.append(bounds(left,ban|b) if deps[i]&left else bounds(left-b,0))
            return 1+min(x[0] for x in limits),1+max(x[1] for x in limits)
        all_left=2**len(actions)-1
        sizes[depth,len(actions)]=bounds(all_left,0)
        for rule,arms in row['results'].items():
            for arm,record in arms.items():
                left=all_left; ban=0; failures=0
                renderer=EnvState(sp,list(sp.initial_inv))
                for t in range(33):
                    if left==0:
                        assert record['complete'] and record['lo']==record['hi']==t==len(record['trace'])
                        break
                    available=[i for i in range(len(actions)) if (left&~ban)&(1<<i)]
                    rng=random.Random(int(sha(f'2026122525/{gid}/{t}'),16))
                    ranked=available.copy()
                    if rule=='uniform': rng.shuffle(ranked)
                    if (rule=='prerequisite' or (rule=='escalate' and failures>={2:2,3:5,4:9}[depth])
                            or (rule=='mixture' and rng.randrange(10)>=7)):
                        ranked.sort(key=lambda i:-priority[actions[i].split(' ',1)[1]])
                    route='none' if arm=='none' else 'single'
                    pos=ranked[0]
                    if arm!='none' and len(ranked)>1:
                        cond='aware' if arm=='shown' else 'blind'
                        keys=[sha(json.dumps(renderer.messages_for(actions[i],cond),separators=(',',':'),sort_keys=True)) for i in ranked]
                        missing=[k for k in keys if k not in archive['table']]
                        if missing:
                            assert not record['complete'] and t==len(record['trace']) and missing==record['missing']
                            lo,hi=bounds(left,ban)
                            assert [record['lo'],record['hi']]==[t+lo,t+hi]
                            break
                        route='fallback'
                        for i,key in zip(ranked,keys):
                            if archive['table'][key]*64>(101 if arm=='shown' else 34):
                                pos=i; route='passed'; break
                    ok=not bool(deps[pos]&left)
                    action=actions[pos]
                    assert record['trace'][t]==[action,int(ok),route,int(available!=ranked)]
                    verb,name=action.split(' ',1)
                    if ok:
                        left-=1<<pos; ban=0
                        for v in graph.get(name,[]): renderer.inv.remove(v)
                        renderer.inv.append(name)
                    else:
                        failures+=1; ban|=1<<pos
                    renderer.history.append((action,f'You {verb} 1 {name}.' if ok else 'Nothing happens.'))
                    renderer.step_idx+=1
                else: raise AssertionError('budget exceeded')
                n+=1
            pairs+=1
            if rule=='escalate' and min(arms['none']['lo'],arms['shown']['lo'])>arms['omitted']['hi']: joint+=1
    assert pairs==900 and n==2700 and len(sizes)==5
    for rule,res in diagnostics.items():
        arms=[row['results'][rule] for row in data]
        for label,positive,negative in [('benefit','none','omitted'),('penalty','shown','omitted')]:
            for i,(a,b) in enumerate([('lo','hi'),('hi','lo')]):
                assert sum(game[positive][a]-game[negative][b] for game in arms)/180==res[label]['range'][i]
    print('Verified',n,'policy-game records,',pairs,'three-way comparisons and extremes',sizes)
    print('Escalation games with both signs guaranteed:',joint)
if __name__=='__main__': audit()
