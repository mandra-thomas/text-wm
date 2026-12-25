"""Compute repeat rejection bounds after the first action change and check the cost identities."""
from core import *
from fallback import play,split
from analyze import many
from native import inventory,SOURCE,TAU
from divergence import first
import numpy as np
def upper(st,memo):
    if st.done:return (0,0,0)
    chosen=set();excluded=set()
    for a,o in st.history:
        if o=='Nothing happens.':excluded.add(a)
        else:chosen.add(a);excluded.clear()
    state=(tuple(sorted(st.inv)),frozenset(chosen),frozenset(excluded))
    if state not in memo:
        acts=menu(st);child=[]
        for a in acts:
            nx=st.copy();ok,_=nx.step(a)
            n,f,h=upper(nx,memo)
            child.append((n+(len(acts)>1),f+(len(acts)>1 and not ok),1+h))
        memo[state]=tuple(map(max,zip(*child)))
    return memo[state]

def run():
    tables,diag=inventory();results={}
    for p in 'AB':
        rows=[]
        for sp,tab,d in zip(SPEC,tables,diag):
            original=d[p+p]['trace'];alt=play(sp,p,Replay(tab),True)
            trace=alt['trace']
            st=start(sp)
            for t in trace:st.step(t['action'])
            i=next((j for j,(x,y) in enumerate(zip(original,trace)) if x['action']!=y['action']),None)
            r=Counter()
            if i is not None:
                n,f,h=upper(st,{})
                assert st.step_idx+h<=cl.BUDGETS[sp.depth]
                for name,z in [('original',original),('best',trace)]:
                    suffix=z[i+1:]
                    r[name+'_rejections']=sum(t['fb'] for t in suffix)
                    r[name+'_failed_defaults']=sum(t['fb'] and not t['ok'] for t in suffix)
                    r[name+'_changed_failure']=int(not z[i]['ok'])
                    r[name+'_next_known']=int(not z[i]['ok'] and len(suffix)>0)
                    r[name+'_recovered']=int(not z[i]['ok'] and bool(suffix) and suffix[0]['ok'])
                r['best_rejections_max']=r['best_rejections']+n
                r['best_failed_defaults_max']=r['best_failed_defaults']+f
                r['opening']=int(i==0)
                r['opening_rescue']=int(i==0 and trace[i]['ok'] and not original[i]['ok'])
                r['changed']=1
            rows.append(r)
        keys=sorted(set().union(*rows))
        results[p]=dict(total={k:sum(r[k] for r in rows) for k in keys},mean=many({k:[r[k] for r in rows] for k in keys}))
        print(p,results[p]['total'])
    assert results['A']['total']['best_failed_defaults_max']==319 and results['B']['total']['best_failed_defaults_max']==193
    write(HERE/'routes.json',results)
    for m in MODELS:
        q=read(HERE/'results'/m/'replay.json')
        for v in q:
            a,b=(v['cells'][p]['steps'] for p in ('AA','BB'))
            for ab in ('lo','hi'):
                for ba in ('lo','hi'):
                    x=v['partial']['AB'][ab];y=v['partial']['BA'][ba]
                    assert x-b+a-x==a-b==a-y+y-b
                    assert (a-y)-(x-b)==(a-x)-(y-b)
                    assert all(t['win']==1 for t in v['cells'].values())
    print('Four corners per model and game verified.')
if __name__=='__main__':run()
