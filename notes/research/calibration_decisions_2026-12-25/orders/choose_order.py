"""Freeze the intermediate policies on unverified development games only."""
from pathlib import Path
import hashlib, json, random
from dep_env import EnvState, make_episode
from policy import order, project, BUDGETS, TAU, CFG
ROOT=Path(__file__).resolve().parent
SEED=2026122525
BOOT=2026122526
DRAWS=20000
def digest(x):
    return hashlib.sha256(x).hexdigest()
def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True,allow_nan=False)+'\n')
def read(path):
    return json.loads(path.read_bytes())
def check(ok, msg):
    if not ok: raise ValueError(msg)
def locked_inputs():
    files=['PLAN.md','choose_order.py','upstream.sha256']
    for line in (ROOT/'upstream.sha256').read_text().splitlines():
        expected,name=line.split()
        check(digest((ROOT/name).read_bytes())==expected,name)
    return {k:digest((ROOT/k).read_bytes()) for k in files}
def roster():
    for mode in CFG['modes']:
        for depth in CFG['depths']:
            for i in range(CFG['development_per_cell']):
                game=f"{CFG['development_namespace']}-{mode}-d{depth}-{i:03d}"
                yield make_episode(int(digest(game.encode()),16),game,'order_cpu_dev',depth,mode)
def decision(public, history, game, rule, param=None):
    # The seed uses only the fixed per-game pairing identifier and turn.
    native=order(public,history,'N')
    if rule=='native': return native
    if rule in ('uniform','mixture'):
        rng=random.Random(int(digest(f'{SEED}/{game}/{len(history)}'.encode()),16))
        if rule=='uniform':
            rng.shuffle(native)
            return native
        if rng.randrange(10)<param: return native
    elif rule=='escalate':
        depth=sum(a.startswith('craft ') for a in order(public,[],'N'))
        if sum(o=='Nothing happens.' for _,o in history)<param[str(depth)]:
            return native
    else: check(rule=='prerequisite','unknown order')
    out=order(public,history,'P')
    check(sorted(out)==sorted(native),'candidate change')
    return out
def run(sp,rule,param=None):
    st=EnvState(sp,list(sp.initial_inv))
    pub=project(sp)
    while not st.done and st.step_idx<BUDGETS[sp.depth]:
        acts=decision(pub,st.history,sp.game_id,rule,param)
        st.step(acts[0])
    check(st.won,'development completion')
    return st.step_idx
def select():
    hashes=locked_inputs()
    games=list(roster())
    check(len(games)==len(set(s.game_id for s in games))==60,'development panel')
    costs={k:[run(s,k) for s in games] for k in ['native','prerequisite','uniform']}
    check(sum(costs['native'])==1016 and sum(costs['prerequisite'])==343,'development mismatch')
    mixture={str(p):[run(s,'mixture',p) for s in games] for p in range(1,10)}
    trigger={str(k):[run(s,'escalate',{str(s.depth):k}) for s in games] for k in range(1,23)}
    def best(grid,idx):
        def criterion(k):
            diff=sum(2*grid[k][i]-costs['native'][i]-costs['prerequisite'][i] for i in idx)
            return (abs(diff),int(k))
        return min(grid,key=criterion)
    p=best(mixture,range(len(games)))
    k={str(d):int(best(trigger,[i for i,s in enumerate(games) if s.depth==d])) for d in CFG['depths']}
    costs['mixture']=mixture[p]
    costs['escalate']=[run(s,'escalate',k) for s in games]
    design=dict(controls=hashes,order_seed=SEED,bootstrap_seed=BOOT,draws=DRAWS,cutoffs=TAU,
        model=CFG['model'],revision=CFG['revision'],n_per_cell=30,evaluation_seed=20261218,
        rules=dict(native=None,uniform=None,prerequisite=None,mixture=int(p),escalate=k))
    return design,dict(costs=costs,mixture_grid=mixture,failure_grid=trigger,
        strata=[[s.obs_mode,s.depth] for s in games])
if __name__=='__main__':
    design,diag=select()
    for file,data in [('freeze.json',design),('development.json',diag)]:
        target=ROOT/file
        if target.exists():
            check(read(target)==data,'freeze differs')
        else: write(target,data)
    print(design)
    print({k:sum(v)/len(v) for k,v in diag['costs'].items()})
