"""Independent byte-oriented extraction, held-out row audit and temperature comparison."""
from collections import Counter
from decimal import Decimal,localcontext
import argparse
import hashlib
import math
from measure import checked,dump,first,sigmoid

def independent(r):
    a=r["result"]
    if a["status"]!="completed" or not a.get("logprobs"):
        return "unavailable",None
    rec=a["logprobs"][0]
    raw=rec.get("bytes")
    if raw is None:
        return "missing_first_bytes",None
    if not a["text"].encode().startswith(bytes(raw)) or bytes(raw)!=rec["token"].encode():
        return "prefix_error",None
    subset={}
    for token in [*rec.get("top_logprobs",[]),rec]:
        if token.get("bytes") is None:
            if token["token"] in ("Yes","No"):
                return "missing_candidate_bytes",None
            continue
        b=bytes(token["bytes"])
        lp=Decimal(str(token["logprob"]))
        if b in (b"Yes",b"No") and lp>Decimal(-9999):
            if token["token"].encode()!=b:
                return "candidate_error",None
            if b in subset and abs(subset[b]-lp)>Decimal(".00001"):
                return "conflict",None
            subset[b]=lp
    if len(subset)!=2:
        return "censored",None
    with localcontext() as ctx:
        ctx.prec=50
        y,n=subset[b"Yes"].exp(),subset[b"No"].exp()
        return "exact",tuple(map(float,((y/n).ln(),y+n,y/(y+n))))

def compare(batch):
    # Sample whole families by SHA order independently of response content.
    families=sorted({r["family"] for r in batch},key=lambda s:hashlib.sha256(s.encode()).digest())
    selected=families[:max(1,math.ceil(.2*len(families)))]
    statuses=Counter()
    errors=[]
    maxima=[0.]*3
    for r in batch:
        if r["family"] not in selected:
            continue
        a=first(r)
        try:
            status,val=independent(r)
        except (TypeError,KeyError,ValueError,IndexError,ArithmeticError):
            status,val="malformed",None
        statuses[status]+=1
        if status=="exact":
            result=(a["odds"][0],a["mass"][0],sigmoid(a["odds"][0]))
            distances=[abs(x-y) for x,y in zip(result,val)]
            maxima=[max(x,y) for x,y in zip(maxima,distances)]
            if len(a["seen"])!=2 or distances[0]>1e-9 or distances[1]>1.1e-4 or distances[2]>1e-9:
                errors.append(r["id"])
        elif status=="censored" and len(a["seen"])==2:
            errors.append(r["id"])
        elif status in ("prefix_error","candidate_error","malformed","conflict"):
            errors.append(r["id"])
    return dict(families=selected,counts=statuses,errors=errors,
                exact_rows_verified=bool(statuses["exact"]) and not errors,
                max_error=dict(zip(("log_odds","mass","normalized_yes"),maxima)))

def temperature(smoke,variant):
    default={str(r["messages"]):r for r in smoke}
    output=[]
    for r in variant:
        s=default[str(r["messages"])]
        if r["result"]["status"]==s["result"]["status"]=="completed":
            for key in ("model","effort"):
                if s["result"][key]!=r["result"][key]:
                    raise ValueError("mismatched temperature comparison")
            if r["result"]["settings"].get("temperature")!=.5 or "temperature" in s["result"]["settings"]:
                raise ValueError("temperature was not set as frozen")
        a,b=map(first,(s,r))
        shared=a["seen"].keys()&b["seen"].keys()
        output.append(dict(id=s["id"],default=a["odds"],temperature05=b["odds"],
            default_mass=a["mass"],temperature05_mass=b["mass"],
            delta={k:b["seen"][k]-a["seen"][k] for k in shared}))
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",nargs="+",help="MANIFEST_STEM=EXPORT.jsonl")
    p.add_argument("--temperature",help="temperature panel export. Requires smoke_score as first input")
    args=p.parse_args()
    rows=checked([s.split("=",1) for s in args.data])
    if not all(r["logprobs"] for r in rows):
        p.error("score panels only")
    out=compare(rows)
    if args.temperature:
        out["temperature"]=temperature(rows,checked([("temperature",args.temperature)]))
    print(dump(out))
    if out["errors"]:
        raise SystemExit(1)
