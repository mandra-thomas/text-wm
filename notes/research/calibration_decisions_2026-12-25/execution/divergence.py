"""Find the earliest differing executed action while both histories still coincide."""
from core import *
from analyze import many
from native import inventory,TAU
import numpy as np
def choice(st,c,table):
    acts=menu(st)
    if len(acts)==1:return (acts[0],'singleton')
    is_best=c.endswith('_fallback')
    keys=[key(st.messages_for(a,LETTERS[c[0]])) for a in acts]
    if not set(keys)<=table.keys():return None
    vals=[table[k] for k in keys];cut=TAU[LETTERS[c[1]]]
    for a,v in zip(acts,vals):
        if v>cut:return (a,'pass')
    return (acts[max(range(len(acts)),key=vals.__getitem__)] if is_best else acts[0],'default')
def first(sp,a,b,table):
    st=start(sp)
    while not st.done:
        x,y=(choice(st,c,table) for c in [a,b])
        if x is None or y is None:return dict(state='unresolved',shared=st.step_idx)
        if x[0]!=y[0]:
            return dict(state='different',shared=st.step_idx,left=x[1],right=y[1],
                        left_ok=st.is_feasible(x[0]),right_ok=st.is_feasible(y[0]))
        st.step(x[0])
    return dict(state='identical',shared=st.step_idx)
def main():
    tables,diag=inventory();result={}
    for a,b in [('AB','BB'),('AA','BA'),('AA','AB'),('BA','BB'),('AA','BB'),('AA','NN'),('NN','BB'),
                ('AA_fallback','AA'),('BB_fallback','BB')]:
        rows=[first(s,a,b,t) for s,t in zip(SPEC,tables)]
        if a[0]==b[0] or a==a[::-1] and b==b[::-1]:
            req(all(r['state']!='unresolved' for r in rows),'observable common history missing')
        diffs=[r for r in rows if r['state']=='different']
        stat=dict(counts=Counter(r['state'] for r in rows),positions=Counter(str(r['shared']+1) for r in diffs),
                  routes=Counter(r['left']+'-'+r['right'] for r in diffs),
                  paired_success=Counter(str(int(r['left_ok']))+str(int(r['right_ok'])) for r in diffs),
                  resampling=many(dict(opening=[r['state']=='different' and r['shared']==0 for r in rows],
                                       ever_lo=[r['state']=='different' for r in rows],
                                       ever_hi=[r['state']!='identical' for r in rows])))
        result[a+'-'+b]=dict(summary=stat,records=rows)
        print(a,b,dict(stat['counts']),'opening',stat['positions']['1'],'success',dict(stat['paired_success']))
    write(HERE/'results'/MODEL/'divergence.json',result)
if __name__=='__main__':main()
