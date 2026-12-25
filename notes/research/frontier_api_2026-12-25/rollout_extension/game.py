"""The public DS-CL simulator with a separate generated-answer policy family."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
WORLD=HERE.parent/'worlds'
sys.path.insert(0,str(WORLD))
import dep_env as env
import proposer
if any(Path(x.__file__).resolve().parent!=WORLD.resolve() for x in (env,proposer)):
    raise ValueError('unexpected simulator module')
BUDGETS={2:14,3:22,4:32}
ARMS={'blind':'blind','aware':'aware','neutral':'neutral','blind_reverse':'blind',
      'aware_reverse':'aware','aware_last_fallback':'aware'}
SCOPE={'development':(2026122507,3,('blind',)), 'subset':(20261218,6,tuple(ARMS)),
       'full':(20261218,30,tuple(ARMS))}
STUDY='r180'


def encoded(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def specifications(scope):
    seed,n,_=SCOPE[scope]
    for mode in ('explicit','history_only'):
        for depth in (2,3,4):
            for index in range(n):
                gid=f'dscl_{mode[:4]}_d{depth}_{index:03d}'
                if scope=='development':
                    gid='api_dev_'+gid
                ep_seed=int(sha(f'{seed}|{gid}'.encode())[:8],16)
                yield env.make_episode(ep_seed,gid,'confirmatory' if scope!='development' else 'development',depth,mode)


def fresh(spec):
    return env.EnvState(spec,list(spec.initial_inv))


def menu(st):
    actions=proposer.topdown_chain_candidates(st.spec,st.history)
    if not actions or len(set(actions))!=len(actions):
        raise ValueError('empty or duplicate menu')
    return actions


def execute(st,acts,i):
    before=st.cost_to_go()
    ok,_=st.step(acts[i])
    if before-st.cost_to_go()!=int(ok) or st.step_idx>BUDGETS[st.spec.depth]:
        raise ValueError('illegal transition')
    return ok


def baseline(spec,which):
    st=fresh(spec)
    while not st.won and st.step_idx<BUDGETS[spec.depth]:
        acts=menu(st)
        i={'first':0,'last':len(acts)-1,'oracle':next(j for j,a in enumerate(acts) if st.is_feasible(a))}[which]
        execute(st,acts,i)
    if not st.won:
        raise ValueError('baseline lost')
    return st.step_idx


def choice(policy,bits):
    if policy not in ARMS or not bits or any(type(b)!=int or b not in (0,1) for b in bits):
        raise ValueError('invalid generated answer')
    order=list(range(len(bits)))
    if policy.endswith('_reverse'):
        order.reverse()
    accepted=next((j for j in order if bits[j]),None)
    if accepted is not None:
        return accepted,False
    return (order[-1] if policy=='aware_last_fallback' else order[0]),True


def row(scope,st,arm,action):
    messages=st.messages_for(action,arm)
    key=sha(encoded(messages))
    return dict(id=f'r180.{scope}.{key}',stage='game180',study='r180',unit=st.spec.game_id,
                arm=arm,action=action,step=st.step_idx,messages=messages,logprobs=False,clearance='synthetic')


def replay(scope,spec,policy,lookup):
    """Ask lookup(row) for one bit, None if pending or -1 if invalid. No provider code here."""
    st=fresh(spec)
    trace=[]
    required=[]
    while not st.won and st.step_idx<BUDGETS[spec.depth]:
        acts=menu(st)
        i,fb=0,False
        bits=[]
        if len(acts)>1:
            for a in acts:
                r=row(scope,st,ARMS[policy],a)
                bit=lookup(r)
                if bit is None:
                    required.append(r)
                bits.append(bit)
            if -1 in bits:
                return trace,'incomplete',[]
            if required:
                return trace,'pending',required
            i,fb=choice(policy,bits)
        feas=[int(st.is_feasible(a)) for a in acts]
        ok=execute(st,acts,i)
        trace.append([i,int(ok),int(fb),bits,feas])
    return trace,'won' if st.won else 'budget',[]


def generate(scope,lookup):
    pending={}
    records=[]
    for spec in specifications(scope):
        game=dict(game=spec.game_id,depth=spec.depth,mode=spec.obs_mode,first=baseline(spec,'first'),
                  oracle=baseline(spec,'oracle'),last=baseline(spec,'last'),paths={})
        for policy in SCOPE[scope][2]:
            trace,status,rows=replay(scope,spec,policy,lookup)
            game['paths'][policy]=dict(status=status,trace=trace)
            for r in rows:
                if pending.setdefault(r['id'],r)!=r:
                    raise ValueError('cross-game duplicate')
        records.append(game)
    return records,list(pending.values())


@lru_cache(None)
def physical(depth,size):
    """Independent enumeration, with the count-weighted time index bounding accumulated history bytes."""
    req=[0]*size
    for i in range(depth):
        if i+1<depth:
            req[i]|=1<<(i+1)
        if depth+i<size:
            req[i]|=1<<(depth+i)
    @lru_cache(None)
    def visit(done,failed,t):
        if done&1:
            if done.bit_count()!=size or t>BUDGETS[depth]:
                raise ValueError('illegal physical terminal state')
            return 0,0,0,0
        options=[i for i in range(size) if not ((done|failed)>>i)&1]
        child=[visit(done,failed|(1<<i),t+1) if req[i]&~done else visit(done|(1<<i),0,t+1) for i in options]
        q=len(options) if len(options)>1 else 0
        return q+min(c[0] for c in child),q+max(c[1] for c in child),q*t+max(c[2] for c in child),1+max(c[3] for c in child)
    return visit(0,0,0)


def envelope(scope):
    counts=Counter()
    spec_hashes=[]
    for spec in specifications(scope):
        from dataclasses import asdict
        spec_hashes.append(sha(encoded(asdict(spec))))
        st=fresh(spec)
        acts=menu(st)
        n=len(acts)
        for i,a in enumerate(acts[:spec.depth]):
            required=sorted(x for x in spec.recipe_map()[a[6:]].inputs if x not in spec.initial_inv)
            expected=([i+1] if i+1<spec.depth else [])+([spec.depth+i] if spec.depth+i<n else [])
            if required!=sorted(acts[k].split(' ',1)[1] for k in expected):
                raise ValueError('prerequisite graph drift')
        lo,hi,time_sum,horizon=physical(spec.depth,n)
        if baseline(spec,'first')!=horizon or baseline(spec,'last')!=baseline(spec,'oracle') or st.cost_to_go()!=n:
            raise ValueError('unmatched bound')
        policies=SCOPE[scope][2]
        # Before the first step, prompt-equivalent variants have identical draw keys.
        # At later steps assume every path can diverge. Use maxima within each arm.
        delta=0
        for a in acts:
            for response in ('Nothing happens.', 'You '+a.split()[0]+' 1 '+a.split(' ',1)[1]+'.'):
                delta=max(delta,len(encoded('> '+a+'\n'+response+'\n'))-2)
        first=set()
        for name in policies:
            arm=ARMS[name]
            share=arm in first
            first.add(arm)
            # A superset of every possible inventory, including all eventual crafts and gathered materials.
            bound=fresh(spec)
            bound.inv.extend(a.split(' ',1)[1] for a in acts)
            base=max(len(encoded(bound.messages_for(a,arm))) for a in acts)+len(encoded('\n\nHistory:\n'))-2
            if base+delta*horizon>24000:
                raise ValueError('input envelope')
            q=hi-(n if share else 0)
            counts.update(max_calls=q,gross_max_calls=hi,gross_min_calls=lo,opening=(0 if share else n),
                          max_message_bytes=base*q+delta*time_sum)
        counts.update(games=1,no_verifier_steps=horizon,optimal_steps=n)
    return dict(counts,roster_sha256=sha(encoded(spec_hashes)))
