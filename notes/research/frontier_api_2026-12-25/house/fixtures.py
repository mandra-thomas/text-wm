"""Synthetic response fixtures for schema and arithmetic tests, never empirical evidence."""
import math
from analysis import run,state
from measure import dump,manifest,summarize
from pilot import ROOT
from validate_local import fixture
from verify import compare

def make(r,effort="none"):
    a=r["arm"]
    h=r["hist"]
    cue=r["cue"]
    lv=r["level"]
    if a=="provq":
        p=.9 if lv=="P" and r["readout"]=="q" else .1
    else:
        p=state(0 if lv=="m" else lv,h,cue)[1]
    if h=="H0" and a=="goal" and lv in (-2,0) and r["variant"]!="structured" and effort=="none":
        p=.9 if cue=="A" else .1
    if r["readout"]=="f":
        p=1-p
    p=max(.01,min(.99,p))
    if r["logprobs"]:
        x=fixture(r,dict(lp_yes=math.log(p),lp_no=math.log1p(-p)))
        x.pop("top_logprobs")
    else:
        label=r["attempt_label"]
        if label:
            text=label if p>.5 else ({"X":"Y","Y":"X"}[label])
        else:
            text="Yes" if p>.5 else "No"
        x=dict(r,result=dict(status="completed",text=text))
    x["result"].update(model="SYNTHETIC_FIXTURE",effort=effort)
    return x

def save(name,v):
    directory=ROOT/"schema_samples"
    directory.mkdir(exist_ok=True)
    (directory/(name+".json")).write_text(dump(dict(v,synthetic_fixture=True))+"\n")

if __name__=="__main__":
    for track in ("score","behavior"):
        for part in ("smoke","pilot"):
            name=part+"_"+track
            save(name,summarize([make(r) for r in manifest(name)],name))
        panels=["core8","controls","graded"]+(["mitigation"] if track=="behavior" else [])
        rows=[r for panel in panels for r in manifest(track+"_"+panel)]
        first=[make(r) for r in rows]
        if track=="score":
            save("verify",compare(first))
            save("score",run(first))
        else:
            other=[make(r,"high") for r in rows]
            save("behavior_effort_selectivity",run(first,other))
