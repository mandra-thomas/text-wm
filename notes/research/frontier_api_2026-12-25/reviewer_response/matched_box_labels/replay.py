"""Standalone paired analysis of box labels. Python 3.10+, NumPy."""
import csv, hashlib, itertools, sys
from pathlib import Path
import numpy as np

SOURCE=Path(__file__).with_name("observations.csv")
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else SOURCE.parent
DRAWS=np.random.default_rng(25122026).integers(8,size=(5000,8))
LEVEL={-2:.1,0:.5,2:.9}
def save(stem,rows):
    with (OUT/(stem+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def diff(a,b):
    # Components use disjoint observations, in the same family order.
    return a-b[:,::-1]
def summary(values):
    assert values.shape==(8,2) and np.all(values[:,0]<=values[:,1])
    avg=values.mean(axis=0)
    draws=np.sort(values[DRAWS].mean(axis=1),axis=0)
    return dict(zip(("lo","hi","ciL","ciU"),[round(float(x),8) for x in
        [avg[0],avg[1],draws[124,0],draws[4875,1]]]))
def load():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=="195a874c5bc3bf3b87735c1b391f97452774b40d4ebc8853dbc0558103f8f2b8"
    data={};layouts={}
    for x in csv.DictReader(SOURCE.open()):
        m,e,t=x["model"],x["effort"],x["endpoint"]
        arm,l,f,c=x["label"],int(x["level"]),int(x["family"]),x["cue"]
        assert x["status"]=="completed" and x["panel"]==t+("_core8" if arm=="label" and l else "_controls")
        layout=x["attempt_label"],x["attempt_first"]
        assert layouts.setdefault((m,t,f,l,c),layout)==layout
        positive="Yes" if t=="prediction" else x["attempt_label"]
        answer=x["answer"];v=int(answer==positive) if answer else None
        g=data.setdefault((m,e,t),{});key=arm,l,f,c
        assert key not in g
        g[key]=v
    assert len(data)==7 and all(len(g)==96 for g in data.values())
    assert sum(v is None for g in data.values() for v in g.values())==12
    return data
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data=load();results=[];contrasts=[];interactions=[];by_setting={}
    for (m,e,t),g in sorted(data.items()):
        z={};base=dict(model=m,effort=e,endpoint=t)
        for arm,l in itertools.product(("label","code"),LEVEL):
            q=LEVEL[l];cells=[];valid=0
            for c in "AB":
                answers=[g[arm,l,f,c] for f in range(8)]
                valid+=sum(v is not None for v in answers)
                cells.append(np.array([(v,v) if v is not None else (0,1) for v in answers]))
            gap=diff(*cells);value=.5+(q-.5)/2*(gap if l>=0 else gap[:,::-1])
            z[arm,l,"gap"]=gap;z[arm,l,"value"]=value
            estimates={metric+"_"+k:v for metric,a in zip(("A","B","gap","value"),[*cells,gap,value])
                       for k,v in summary(a).items()}
            results.append(dict(**base,label=arm,q=q,scheduled=16,valid=valid,unparsed=16-valid,truncated=0,**estimates))
        by_setting[m,e,t]=z
        random=diff(z["label",0,"gap"],z["code",0,"gap"])
        reversal=diff(z["label",-2,"gap"],z["code",-2,"gap"])
        for name,arr in [("Delta_B",random),("Delta_R",diff(reversal,random)),
                         ("Delta_V",diff(z["code",-2,"value"],z["label",-2,"value"]))]:
            contrasts.append(dict(**base,contrast=name,**summary(arr)))
    for (m,e,t),z in by_setting.items():
        if e!="high":continue
        low,=[other for mm,other,tt in data if (m,t)==(mm,tt) and other!=e]
        baseline=by_setting[m,low,t];gain={}
        for arm in ("label","code"):
            gain[arm]=diff(z[arm,-2,"value"],baseline[arm,-2,"value"])
        for arm,v in [*gain.items(),("label minus code",diff(gain["label"],gain["code"]))]:
            interactions.append(dict(model=m,endpoint=t,lower=low,higher=e,label=arm,**summary(v)))
    assert (len(results),len(contrasts),len(interactions))==(42,21,9)
    save("conditions",results);save("contrasts",contrasts);save("effort",interactions)
    print("Verified 672 responses, 336 matched pairs, 7 settings and 3 within-model effort comparisons.")
if __name__=="__main__":run()
