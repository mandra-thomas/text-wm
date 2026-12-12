import numpy as np
rng=np.random.default_rng(1)
K=6; SENS=["weak","look","strong","exact"]; F={"weak":.6,"look":.3,"strong":.1,"exact":0.}
# actions: 0..23 sense (s*6+b-1), 24..35 take (g*6+b-1), 36..41 check
n=20000*5
from collections import Counter
c=Counter(); succ=Counter(); anyc=Counter()
for ep in range(n):
    task=rng.integers(0,3)
    locs=[(rng.integers(1,7) if rng.random()<.5 else 0) for _ in (0,1)]
    locks=rng.random(6)<.2
    hist=[]
    for t in range(6):
        a=rng.integers(0,42)
        if a<24:
            s=SENS[a//6]; b=a%6+1
            seen=any(locs[g]==b and rng.random()>=F[s] for g in (0,1))
            hist.append(("sense",s,b,seen))
        elif a<36:
            g=(a-24)//6; b=(a-24)%6+1
            ok=(locs[g]==b and not locks[b-1])
            # carried ignored (approx)
            # classify history of box b
            sens=[h for h in hist if h[0]=="sense" and h[2]==b]
            if sens and all(not h[3] for h in sens) and not any(h[0]=="take" and h[2]==b and h[1]==g for h in hist):
                kinds=set(h[1] for h in sens); k=len(sens)
                for s in SENS:
                    if any(h[1]==s for h in sens):
                        anyc[s]+=1
                if len(kinds)==1:
                    cell=(sens[0][1],k, "goal" if g==task else ("other" if task<2 else "neutral"))
                    c[cell]+=1; succ[cell]+=ok
            hist.append(("take",g,b,ok))
        else:
            hist.append(("check",a-35,locks[a-36]))
print("per 20000 episodes; takes of g from b whose box was sensed only with sensor s, exactly k times, all empty")
for s in SENS:
    for k in (1,2,3):
        row=[(side, c[(s,k,side)]/5, round(succ[(s,k,side)]/5,1)) for side in ("goal","other","neutral")]
        print(s,k,row)
print("any sensing by s before take (all empty):",{s:anyc[s]/5 for s in SENS})
