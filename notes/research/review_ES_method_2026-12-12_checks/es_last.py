import math, numpy as np
exec(open("es_exact.py").read().split("q=(\"take\",0,1)")[0])
def p_query_last(gen,task,hist,query,theta,ctx=False):
    w=prior(gen,task); sensed=set()
    for a,o in hist:
        w=w*P0*lik(a,o)
        if a[0]=="sense": sensed.add(a[2])
    r=factors(task,w,theta,sensed,ctx); w=w*r(query)
    return w[SUCC[query[1],query[2]-1]].sum()/w.sum()
q=("take",0,1)
for arm,ctx in (("coupled-last",False),("context-last",True)):
    out=[]
    for layout in ("early","late"):
        for name,s,k in cells[:-1]:
            h=hist(s,k,layout,filler_locked=(2,))
            out.append(round(lg(p_query_last("LR1",0,h,q,8.0,ctx))-lg(p_query_last("LR1",1,h,q,8.0,ctx)),4))
    print(arm, sorted(set(out)))
