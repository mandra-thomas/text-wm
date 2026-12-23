"""Independent synthetic calculations for the PB implementation review. Run with the bundle's code directory on PYTHONPATH."""
import numpy as np
from numpy.testing import assert_allclose as check
import pb_analysis as a
import pb_audit as cli
import pb_inputs as src
from scipy.stats import ttest_1samp
from itertools import combinations
from tempfile import TemporaryDirectory
from pathlib import Path
import math
# Nonzero references. Columns are aligned, other and neutral. Neutral offsets vary by arm.
refs=a.references([dict(probabilities=[.75,.25,.5])])
r=math.log(9)
raw=np.array([[[[6.,3.,1.],[5.,5.,4.],[0.,1.,-2.],[4.,3.,4.]]]])
shift=a.read_shifts(raw,refs)
x=a.excess(shift,refs)
check(x[0,0,:,2], np.array([3,0,-1,1])-r)
theories={"episode":np.array([[6,0,2,0,6,2,4]]),"step":np.array([[-2,0,1,0,-2,1,-3]])}
q=a.quantities(shift,x,theories)
for role, y in zip(["named_neutral","other_neutral","named_other"],[2,-3,5]):
    for kind in ["raw","excess"]:
        check(q[kind+"."+role+".interaction"],y)
for model,v in [("episode",[-3-r,-r,-3-r,1-r,-3,-4,1]),("step",[5-r,-r,-2-r,1-r,5,-3,8])]:
    check([q["error."+model+"."+k][0,0] for k in a.COMPONENTS],v)
# First two IDs share identical data. Three items at length 1, one at length 2.
items=[dict(length=l,band=b,predictions=dict(ep10=f+3,ep10m=3,step10=t-1,step10m=-1,S=0,S5=0))
       for l,b,f,t in [(1,0,1,0),(1,0,1,0),(1,1,4,-1),(2,0,2,1)]]
parts, forecasts=a.prediction(items, a.dimensions(items))
check(forecasts["length"],[2,2,2,2])
check(forecasts["length_band"],[1,1,4,2])
loss=a.losses(np.array([[3.,3.,0.,4.]]*12),forecasts)
for k,v in [("mse.episode",7),("mse.length",2.5),("mse.step",7),("mse.zero",8.5),
            ("twice_alignment",-3),("amplitude_penalty",1.5),("gain.length",-4.5),
            ("gain.finer_over_length",-4.5),("gain.length_band",0)]:
    check(loss[k].mean(axis=1),v)
# Independent, scalar 12-seed oracle under two unequal world-specific length distributions.
pred={}; ids={}; response={}; losses={}; dims={}
for w,d in [('LR1',1),('LR9',-1)]:
    ids[w]=[0,1,2,3,4,5,1,1] if d==1 else [0,1,2,3,4,5,5,5,5]
    n=len(ids[w])
    f=[d*(i-3.) for i in range(n)]
    h=[sum(f[j] for j in range(n) if ids[w][j]==l)/ids[w].count(l) for l in ids[w]]
    pred[w]=dict(episode=f,step=[f[0]]+[i*.03 for i in range(1,n)],zero=[0]*n,length=h,length_band=h)
    response[w]=[[d*(s-6)/9 + (j+1)*(s-3)/11 for j in range(n)] for s in range(3,15)]
    losses[w]=a.losses(np.asarray(response[w]),{k:np.array(v) for k,v in pred[w].items()})
    dims[w]=dict(length=np.array(ids[w]))
family=a.family(losses,dims)["tests"]
def get(w,c,s,om=None):
    if w=="equal_world": return (get('LR1',c,s,om)+get('LR9',c,s,om))/2
    v=[(y-pred[w][c][i])**2-(y-pred[w]["episode"][i])**2 for i,y in enumerate(response[w][s]) if ids[w][i]!=om]
    return math.fsum(v)/len(v)
ps={}
for key,row in family.items():
    w,c=key.split(".")
    g=[get(w,c,s) for s in range(12)]
    check(g,row["by_seed"],atol=1e-12)
    check([math.fsum(g[:s]+g[s+1:])/11 for s in range(12)],row["leave_one_seed_out"],atol=1e-12)
    check([math.fsum(get(w,c,s,k) for s in range(12))/12 for k in range(6)],row["leave_one_length_out"],atol=1e-12)
    res=ttest_1samp(g,0)
    ps[key]=res.pvalue
    check(res.confidence_interval(1-.05/9),row["bonferroni_ci"])
for k,row in family.items():
    adj=max(min(1,len(g)*min(ps[a] for a in g)) for n in range(1,10) for g in combinations(ps,n) if k in g)
    check(adj,row["holm"])
    assert row["decision"]==("unresolved" if adj>=.05 else "win" if row["mean"]>0 else "loss")
print("Independent planted role, error, ID-weighted loss, nine scalar seed-vector and omission, interval, Holm and decision checks passed.")
with TemporaryDirectory() as p:
    out=Path(p)
    cli.prepare(out,{"test":True})
    (out/"unrelated.txt").write_text("test only")
    assert b"unrelated.txt" in cli.hashes(out)
    print("Operational caution: unrelated files in partially completed output would also be sealed.")
