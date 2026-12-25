"""Offline replay. Only exact original model inputs can supply a score."""
import json, math
from pathlib import Path
import numpy as np
from choose_order import (ROOT, digest, read, write, check, locked_inputs, CFG,
                          DRAWS, BOOT, TAU, BUDGETS, project, order, decision,
                          make_episode, EnvState)
INPUTS={'cache.json':'0d111c33b0b88440e6dedd2d57ba95e8972027f66b557d5350fe0619ede49c84',
        'diagonals.json':'7cc119cced00a87a736e447046c43a12042665e745743feec211e795cdfff28b',
        'freeze.json':'64afc6eff0c359c4c35237b14915b316a6bda4fc1e1ae0e9127c76367a81fa23'}
ARMS={'none':None,'omitted':'blind','shown':'aware'}
def load():
    for name,expected in INPUTS.items(): check(expected==digest((ROOT/name).read_bytes()),name)
    cfg=read(ROOT/'freeze.json')
    check(cfg['controls']==locked_inputs() and cfg['cutoffs']==TAU,'protocol or cutoff drift')
    data=read(ROOT/'cache.json')
    diag=read(ROOT/'diagonals.json')
    games=[]
    for mode in CFG['modes']:
        for d in CFG['depths']:
            for i in range(cfg['n_per_cell']):
                gid=f'dscl_{mode[:4]}_d{d}_{i:03d}'
                seed=int(digest(f"{cfg['evaluation_seed']}|{gid}".encode())[:8],16)
                games.append(make_episode(seed,gid,'confirmatory',d,mode))
    check(len(games)==len(set(s.game_id for s in games))==len(data)==len(diag)==180,'games')
    for s,x in zip(games,data):
        check(s.game_id==x['game'] and all(math.isfinite(t) and 64*t==round(64*t) for t in x['table'].values()),'source')
    return cfg['rules'],list(zip(games,[x['table'] for x in data],diag))
def key(messages):
    return digest(json.dumps(messages,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def choose(st,actions,prompt,table):
    if prompt is None or len(actions)==1: return 0, 'none' if prompt is None else 'single',[],[]
    ids=[key(st.messages_for(a,prompt)) for a in actions]
    missing=[i for i in ids if i not in table]
    if missing: return None,'missing',[],missing
    scores=[table[i] for i in ids]
    i=next((i for i,x in enumerate(scores) if x>TAU[prompt]),None)
    return (0,'fallback',scores,[]) if i is None else (i,'passed',scores,[])
def physical(st,pub,memo):
    # State merging is confined to physical enumeration. No scores are reused by this key.
    if st.done:
        check(st.won,'non-winning terminal state')
        return 0,0,0
    done=set()
    excluded=set()
    for a,obs in st.history:
        if obs=='Nothing happens.': excluded.add(a)
        else: done.add(a); excluded.clear()
    k=(tuple(sorted(st.inv)),frozenset(done),frozenset(excluded))
    if k in memo: return memo[k]
    acts=order(pub,st.history,'N')
    child=[]
    for a in acts:
        nxt=st.copy()
        nxt.step(a)
        child.append(physical(nxt,pub,memo))
    memo[k]=(1+min(x[0] for x in child),1+max(x[1] for x in child),
             (len(acts) if len(acts)>1 else 0)+max(x[2] for x in child))
    return memo[k]
def replay(sp,table,diag,rule,param,arm,memo,opening=False):
    st=EnvState(sp,list(sp.initial_inv))
    pub=project(sp)
    tr=[]
    original=diag[{'omitted':'BB','shown':'AA'}[arm]] if rule=='native' and arm!='none' else None
    while not st.done and st.step_idx<BUDGETS[sp.depth]:
        native=order(pub,st.history,'N')
        acts=decision(pub,st.history,sp.game_id,rule,param)
        check(sorted(native)==sorted(acts),'modified menu')
        idx,route,scores,missing=choose(st,acts,ARMS[arm],table)
        if missing:
            check(not opening and original is None,'missing reference')
            m,M,q=physical(st,pub,memo)
            check(st.step_idx+M<=BUDGETS[sp.depth] and m==st.cost_to_go(),'invalid continuation')
            return dict(lo=st.step_idx+m,hi=st.step_idx+M,complete=False,trace=tr,
                        missing=missing,visits_max=q-(len(acts)-len(missing)))
        a=acts[idx]
        before=st.cost_to_go()
        feas=[st.is_feasible(b) for b in acts]
        ok,_=st.step(a)
        check(feas[idx]==ok and before-st.cost_to_go()==int(ok),'action cost')
        if original:
            r=original['trace'][len(tr)]
            check(original['game_id']==sp.game_id and r['action']==a and r['ok']==ok and
                  r['cands']==acts and r['feas']==feas and (len(acts)==1 or
                  (scores==r['scores']['L'] and r['fb']==(route=='fallback'))),'native drift')
        tr.append([a,int(ok),route,int(native!=acts)])
        if opening: return dict(failed=int(not ok),action=a,via=route,changed_order=int(native!=acts))
    check(st.won and (not original or original['won'] and len(tr)==original['steps_used']),'completion failure')
    return dict(lo=len(tr),hi=len(tr),complete=True,trace=tr,missing=[],visits_max=0)
def weights(n):
    rng=np.random.default_rng(BOOT)
    ix=rng.integers(0,n,size=(DRAWS,6,n))+n*np.arange(6)[None,:,None]
    offset=n*6*np.arange(DRAWS)[:,None,None]
    return np.bincount((ix+offset).ravel(),minlength=DRAWS*6*n).reshape(DRAWS,6*n).astype(float)/(6*n)
def diff(x,y):
    return x-y[:,::-1]
def summarize(rows,opening=False):
    w=weights(30)
    rules=list(rows[0]['results'])
    x={}; summary={}
    for r in rules:
        v={}
        counts={}
        for a in ARMS:
            sub=[g['results'][r][a] for g in rows]
            if opening:
                v[a]=np.array([[s['failed']]*2 for s in sub])
                counts[a]=dict(failures=int(v[a][:,0].sum()),fallback=sum(s['via']=='fallback' for s in sub),
                               changed_order=sum(s['changed_order'] for s in sub))
            else:
                v[a]=np.array([[s['lo'],s['hi']] for s in sub])
                counts[a]=dict(complete=sum(s['complete'] for s in sub),frontier=sum(len(s['missing']) for s in sub),
                    upper_visits=sum(s['visits_max'] for s in sub),
                    changed_on_observed_path=sum(any(t[3] for t in s['trace']) for s in sub))
        v['benefit']=diff(v['none'],v['omitted'])
        v['penalty']=diff(v['shown'],v['omitted'])
        v['shown_benefit']=diff(v['none'],v['shown'])
        x[r]=v; summary[r]=dict(counts=counts)
    for r,v in x.items():
        if r!='native': v['penalty_reduction']=diff(x['native']['penalty'],v['penalty'])
        if not opening:
            summary[r]['both_scored_complete']=sum(all(g['results'][r][a]['complete'] for a in ('shown','omitted')) for g in rows)
        for k,z in v.items():
            check(np.all(z[:,0]<=z[:,1]),'inverted endpoints')
            ci=np.quantile(w@z,[.025,.975],axis=0)
            summary[r][k]=dict(range=z.mean(axis=0).tolist(),lo_ci=ci[:,0].tolist(),hi_ci=ci[:,1].tolist(),
                per_depth={str(d):z[[g['depth']==d for g in rows]].mean(axis=0).tolist() for d in [2,3,4]},
                definitely_positive=int((z[:,0]>0).sum()),definitely_negative=int((z[:,1]<0).sum()))
    return summary
def execute(rules,data,opening):
    rows=[]
    for sp,table,diag in data:
        memo={}
        out={r:{a:replay(sp,table,diag,r,param,a,memo,opening) for a in ARMS} for r,param in rules.items()}
        rows.append(dict(game=sp.game_id,depth=sp.depth,mode=sp.obs_mode,results=out))
    return rows
def main():
    rules,data=load()
    for opening,label in [(True,'opening'),(False,'episodes')]:
        rows=execute(rules,data,opening)
        results=summarize(rows,opening)
        print(label)
        for r,v in results.items():
            print(r,*[(k,np.round(v[k]['range'],3).tolist()) for k in ['none','omitted','shown','benefit','penalty']])
        if not opening:
            stats={}
            for group in (list(rules),['mixture','escalate'],['prerequisite'],['uniform']):
                s=[(g['game'],k) for g in rows for r in group for a in ARMS for k in g['results'][r][a]['missing']]
                upper=sum(g['results'][r][a]['visits_max'] for g in rows for r in group for a in ARMS)
                stats[','.join(group)]=dict(raw_frontier=len(s),unique_frontier=len(set(s)),
                    upper_visits_after_frontier_reuse=upper-len(s)+len(set(s)))
            write(ROOT/'frontier.json',stats)
            op=read(ROOT/'opening_games.json')
            for g,h in zip(rows,op,strict=True):
                for r in rules:
                    for a in ARMS:
                        t=g['results'][r][a]['trace'][0]
                        f=h['results'][r][a]
                        check(g['game']==h['game'] and t==[f['action'],1-f['failed'],f['via'],f['changed_order']],'opening drift')
        write(ROOT/(label+'.json'),results)
        (ROOT/(label+'_games.json')).write_text(json.dumps(rows,separators=(',',':'),sort_keys=True)+'\n')
if __name__=='__main__': main()
