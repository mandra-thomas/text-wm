"""New retrospective intervention. The historical simulator and original runner stay unchanged."""
from core import *
from analyze import many, endpoints, FALL
import numpy as np

def play(sp,p,scorer,stop=False):
    st=start(sp)
    tau=cutoffs(MODEL)[LETTERS[p]]
    trace=[]
    c=Counter()
    while not st.done and st.step_idx<cl.BUDGETS[sp.depth]:
        acts=menu(st)
        feas=[st.is_feasible(a) for a in acts]
        i=0
        fb=False
        scores={}
        if len(acts)>1:
            msgs=[st.messages_for(a,LETTERS[p]) for a in acts]
            if stop and any(key(m) not in scorer.table for m in msgs):break
            raw=scorer.score_group(msgs,None)
            vals=[cl.round_grid(r['L_raw']) for r in raw]
            req(len(vals)==len(acts) and all(map(math.isfinite,vals)),'nonfinite or incomplete')
            acc=[v>tau for v in vals]
            fb=not any(acc)
            i=max(range(len(acts)),key=vals.__getitem__) if fb else acc.index(True)
            scores=dict(L=vals,tau=tau,acc=acc)
            for a,ok,passed in zip(acts,feas,acc):
                name='feas' if ok else 'infeas'
                c[name+'_tot']+=1
                c[name+'_acc']+=passed
                if ok and not passed:
                    tmp=st.copy();tmp.step(a)
                    c['useful_rejected']+=tmp.cost_to_go(sp.goal_item)<st.cost_to_go(sp.goal_item)
            c['all_rejected_fallback']+=fb
        ok,_=st.step(acts[i])
        req(ok==feas[i],'feasibility drift')
        trace.append(dict(t=len(trace),cands=acts,feas=feas,chosen_idx=i,action=acts[i],ok=ok,fb=fb,scores=scores))
    return dict(game_id=sp.game_id,trace=trace,steps_used=len(trace),budget=cl.BUDGETS[sp.depth],won=st.won,
        n_fails=sum(not t['ok'] for t in trace),n_nonfinite=0,excess_steps=len(trace)-start(sp).cost_to_go(sp.goal_item),
        **{'n_'+k:c[k] for k in ['all_rejected_fallback','useful_rejected','feas_tot','feas_acc','infeas_tot','infeas_acc']})

def split(base,alt,lo,hi):
    old,new=base['trace'],alt['trace']
    idx=next((i for i,(x,y) in enumerate(zip(old,new)) if x['action']!=y['action']),None)
    req(alt['won'] or idx is not None,'missing before first difference')
    req(lo<=hi and (not alt['won'] or lo==hi==len(new)),'bad limits')
    r=Counter(changed=int(idx is not None),incomplete=int(not alt['won']),saving_lo=len(old)-hi,saving_hi=len(old)-lo)
    if idx is None:
        req(old==new,'wrong identical trajectory')
        return r
    a,b=old[idx],new[idx]
    req(old[:idx]==new[:idx] and a['fb'] and b['fb'] and a['scores']==b['scores'],'not an isolated fallback')
    r.update(position=idx+1,immediate=int(b['ok'])-int(a['ok']),rescue=int(b['ok'] and not a['ok']),harm=int(a['ok'] and not b['ok']))
    for s in ('lo','hi'):r['later_'+s]=r['saving_'+s]-r['immediate']
    for label,t in [('base',old),('new',new)]:
        post=t[idx+1:]
        r[label+'_later_seen']=len(post)
        r[label+'_repeat']=sum(x['fb'] for x in post)
        r[label+'_failed_defaults']=sum(x['fb'] and not x['ok'] for x in post)
        r[label+'_failed_passes']=sum(not x['fb'] and not x['ok'] and len(x['cands'])>1 for x in post)
        r[label+'_failed_at_split']=int(not t[idx]['ok'])
        if not t[idx]['ok'] and post:
            r[label+'_next_observed']=1
            r[label+'_recovery']=int(post[0]['ok'])
    if alt['won']:
        req(sum(x['ok'] for x in old)==sum(x['ok'] for x in new),'success invariant')
        req(r['later_lo']==sum(not x['ok'] for x in old[idx+1:])-sum(not x['ok'] for x in new[idx+1:]),'accounting error')
    return r

def report(diag,alts,data):
    req(len(diag)==len(alts)==len(data)==180,'bad panel')
    result={};mat={}
    for p,name in [('A','aware'),('B','blind')]:
        cell=p+p;alt=cell+'_fallback'
        rows=[]
        for sp,d,a,v in zip(SPEC,diag,alts,data):
            req(sp.game_id==v['game']==a[alt]['game_id']==d[cell]['game_id'],'wrong game')
            bounds=v['partial'][alt]
            lo,hi=([a[alt]['steps_used']]*2 if a[alt]['won'] else (bounds['lo'],bounds['hi']))
            req(bounds['lo']<=lo<=hi<=bounds['hi'],'outside bounds')
            rows.append(split(d[cell],a[alt],lo,hi))
        stat=Counter()
        for r in rows:stat.update(r)
        result[p]=dict(counts=stat,per_game=rows)
        for k in ('saving_lo','saving_hi','immediate','later_lo','later_hi','changed','rescue','harm'):
            mat[p+'_'+k]=np.array([r[k] for r in rows])
        mat[p+'_argmax_saving']=np.array([v['cells'][cell]['steps']-v['controls'][name+'_argmax'] for v in data])
        for side in ('lo','hi'):mat[p+'_best_minus_argmax_'+side]=mat[p+'_argmax_saving']-mat[p+'_saving_'+('hi' if side=='lo' else 'lo')]
        if all(a[alt]['won'] for a in alts):result[p]['native_stats']=endpoints([summarize(a[alt]) for a in alts])
    mat['original_gap']=np.array([v['cells']['AA']['steps']-v['cells']['BB']['steps'] for v in data])
    for k in ('immediate','argmax_saving','saving_lo','saving_hi','later_lo','later_hi'):
        other=k[:-2]+('hi' if k.endswith('lo') else 'lo') if k.endswith(('_lo','_hi')) else k
        mat['difference_'+k]=mat['A_'+k]-mat['B_'+other]
    mat['argmax_gap']=mat['original_gap']-mat['difference_argmax_saving']
    for side,opp in [('lo','hi'),('hi','lo')]:
        mat['best_gap_'+side]=mat['original_gap']-mat['difference_saving_'+opp]
        mat['best_gap_minus_argmax_'+side]=mat['best_gap_'+side]-mat['argmax_gap']
    result['paired']=many(mat)
    return result

if __name__=='__main__':
    from native import inventory, SOURCE
    tables,diag=inventory()
    rows=[{p+p+'_fallback':play(s,p,Replay(t),True) for p in 'AB'} for s,t in zip(SPEC,tables)]
    data=read(SOURCE/'replay.json')
    for a,v in zip(rows,data):
        for k,r in a.items():
            req(v['partial'][k]['complete']==r['won'] and v['partial'][k]['steps']==r['steps_used'],'stopping error')
    out=report(diag,rows,data)
    write(HERE/'fallback_results.json',out)
    for p in 'AB':print(p,out[p]['counts'])
    for k,v in out['paired'].items(): print(k,*(round(x,4) for x in (v['estimate'],*v['ci95'])))
