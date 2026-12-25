"""Offline regression on archived LS scores. Does not query or simulate a provider."""
from decimal import Decimal
import json
import math
import subprocess
import sys
from measure import dump,first,manifest,paired,scoregate

GIT="53ed9387"
PREFIX="notes/research/LS_analysis"
MODELS=("gemma4-31b-it","llama3.1-8b","mistral-7b-v0.3","olmo2-7b-instruct","qwen3-8b","qwen3.5-9b","qwen3.8-27b")

def show(path):
    return subprocess.check_output(["git","show",f"{GIT}:{PREFIX}/{path}"])

def fixture(row,val,k=2):
    entries=sorted([dict(token=t,bytes=list(t.encode()),logprob=val["lp_"+t.lower()])
                    for t in ("Yes","No")],key=lambda v:v["logprob"],reverse=True)
    top=entries[:k]
    return dict(row,top_logprobs=k,result=dict(status="completed",text=entries[0]["token"],
        logprobs=[dict(entries[0],top_logprobs=top)]))

def lookup(row,rec):
    key="|".join("-" if row[t] is None else str(row[t]) for t in ("arm","level","hist","cue","readout"))
    return rec[row["family"]][key]

def reference(val):
    y,n=map(lambda k:Decimal(str(val[k])).exp(),("lp_yes","lp_no"))
    return float((y/n).ln()),float(y+n),float(y/(y+n))

def check(model):
    orig=json.loads(show(f"gates/{model}.json"))
    prac={v["item"]:v["scores"] for v in map(json.loads,show(f"practice/{model}/scores.jsonl").splitlines())}
    allrows=manifest("pilot_score")+manifest("pilot_remaining")
    gate=scoregate([fixture(r,lookup(r,prac)) for r in allrows],"original")["original"]
    def checks(g,p):
        for k,v in g.items():
            if isinstance(v,dict):
                checks(v,p[k])
            elif isinstance(v,(bool,str)):
                assert v==p[k],(k,v,p[k])
            elif isinstance(v,(float,int)):
                assert abs(v-p[k])<1e-10,(k,v,p[k])
    checks(gate,orig)
    # Disjoint evaluation families 88-95 are held out from all practice and core8 checks.
    held={v["item"]:v["scores"] for v in map(json.loads,show(f"evaluation/{model}/scores.jsonl").splitlines())
          if 88<=int(v["item"].split("-")[-1])<96}
    probes=[r for r in manifest("score_to96") if r["family"] in held]
    assert len(probes)==192
    deltas=[0.,0.,0.]
    identified=0
    pairs={}
    for r in probes:
        raw=lookup(r,held)
        truth=reference(raw)
        a=first(fixture(r,raw))
        b=first(fixture(r,raw,1))
        assert a["aligned"] and b["aligned"] and len(b["seen"])==1
        exact=a["odds"][0]
        meas=(exact,a["mass"][0],1/(1+math.exp(-exact)))
        deltas=[max(x,abs(y-z)) for x,y,z in zip(deltas,meas,truth)]
        assert b["odds"][0]<=truth[0]+1e-10 and b["odds"][1]>=truth[0]-1e-10
        key=tuple(r[k] for k in ("family","arm","level","cue"))
        pairs.setdefault(key,{})[r["readout"]]=(truth[0],b["odds"])
    for v in pairs.values():
        s,f=v["s"],v["f"]
        x=(s[0]-f[0])/2
        lo,hi=paired(s[1],f[1])
        assert lo-1e-10<=x<=hi+1e-10
        identified+=int(lo>0 or hi<=0)
    assert deltas[0]<1e-11 and deltas[1]<1e-5 and deltas[2]<1e-11
    return dict(original_gate_match=True,practice=len(allrows),evaluation=len(probes),
                max_abs_error=dict(zip(("log_odds","joint_mass","binary_probability"),deltas)),
                single_candidate_bounds_contain_all=True,paired_bounds_contain_all=True,
                paired=len(pairs),synthetic_one_candidate_cutoff_action_identified=identified)

if __name__=="__main__":
    print(dump(dict(source=GIT,fixture="Two recorded alternatives, then remove the less likely. No API calls.",
                    models={m:check(m) for m in MODELS})))
