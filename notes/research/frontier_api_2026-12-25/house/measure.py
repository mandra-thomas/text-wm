"""Audit first-position evidence and qualify a single model and effort. Offline only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
from pilot import ROOT

INF=math.inf
ANY=(-INF,INF)
def subtract(x,y):
    return x[0]-y[1],x[1]-y[0]

def paired(s,f):
    return tuple(z/2 for z in subtract(s,f))

def dump(obj):
    def finite(x):
        if isinstance(x,dict):
            return {k:finite(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):
            return [finite(z) for z in x]
        if isinstance(x,float) and not math.isfinite(x):
            return None
        return x
    return json.dumps(finite(obj),allow_nan=False,sort_keys=True,indent=2)

def manifest(name):
    meta=json.loads((ROOT/"panel_digests.json").read_text())[name]
    data=(ROOT/"manifests"/(name+".jsonl")).read_bytes()
    if sha256(data).hexdigest()!=meta["sha256"]:
        raise ValueError(f"changed manifest {name}")
    return [json.loads(line) for line in data.splitlines()]

def checked(pairs):
    found={}
    wanted={}
    for name,path in pairs:
        for r in manifest(name):
            if r["id"] in wanted:
                raise ValueError("overlapping manifests")
            wanted[r["id"]]=r
        for line in Path(path).read_text().splitlines():
            r=json.loads(line)
            i=r["id"]
            if i not in wanted or i in found or any(r[k]!=v for k,v in wanted[i].items()):
                raise ValueError(f"unexpected, altered or duplicate row {i}")
            if r.get("draw",0)!=0 or r.get("temperature")!=wanted[i].get("temperature"):
                raise ValueError("changed draw or temperature")
            a=r["result"]
            if a.get("status")=="completed" and "settings" in a:
                settings=a["settings"]
                if settings.get("temperature")!=wanted[i].get("temperature"):
                    raise ValueError("wrong returned sampling setting")
                if settings.get("tools") or settings.get("response_format") or settings.get("logit_bias"):
                    raise ValueError("unexpected constrained decoding")
                if r["logprobs"] and settings.get("top_logprobs",20)!=r.get("top_logprobs",20):
                    raise ValueError("unexpected top-list setting")
            found[i]=r
    rows=[found.get(i,dict(r,result={"status":"unsent"})) for i,r in wanted.items()]
    versions={(r["result"].get("model"),r["result"].get("effort"),r["result"].get("fingerprint")) for r in rows
              if r["result"]["status"]=="completed"}
    if len(versions)>1 or (versions and not all(next(iter(versions))[:2])):
        raise ValueError("multiple or missing returned models or efforts")
    if any(r["result"]["status"]=="version_drift" for r in rows):
        raise ValueError("model drift")
    return rows

def token(entry):
    word=entry["token"]
    b=entry.get("bytes")
    if b is not None:
        if not isinstance(b,list) or any(type(c)!=int for c in b):
            raise ValueError("invalid_byte_array")
        if bytes(b)!=word.encode("utf8"):
            raise ValueError("byte_mismatch")
    if not word:
        raise ValueError("empty_token")
    lp=entry["logprob"]
    if type(lp) not in (int,float) or not math.isfinite(lp) or lp>0:
        raise ValueError("invalid_logprob")
    return word,None if lp<=-9999 else lp

def first(r):
    a=r["result"]
    empty=dict(aligned=False,odds=ANY,mass=(0.,1.),seen={},variants={},top_n=0)
    if a["status"]!="completed":
        return dict(empty,reason=a["status"])
    if not a.get("logprobs"):
        return dict(empty,reason="no_first_content_record")
    try:
        rec=a["logprobs"][0]
        word,emitted=token(rec)
        if not a["text"].startswith(word):
            raise ValueError("first_position_mismatch")
        top=rec.get("top_logprobs") or []
        tok={}
        variants={}
        for t in top:
            # Non-ASCII alternatives can be incomplete UTF-8 fragments. Never
            # admit a contradictory ASCII candidate under an alternative name.
            raw=t.get("bytes")
            if raw is not None and bytes(raw).isascii() is False and not t["token"].isascii():
                lp=t["logprob"]
                if type(lp) not in (int,float) or not math.isfinite(lp) or lp>0:
                    raise ValueError("invalid_logprob")
                spelling=bytes(raw)
                lp=None if lp<=-9999 else lp
            else:
                spelling,lp=token(t)
            if spelling in tok:
                raise ValueError("duplicate_spelling")
            tok[spelling]=lp
        k=r.get("top_logprobs",20)
        if len(tok)>k:
            raise ValueError("top_k_overflow")
        cutoff=min(tok.values()) if len(tok)==k and None not in tok.values() else 0.
        if word in tok and tok[word] is not None and emitted is not None and abs(tok[word]-emitted)>1e-5:
            raise ValueError("conflicting_emission")
        if word not in tok and emitted is not None and emitted>cutoff+1e-5:
            raise ValueError("omitted_above_cutoff")
        if emitted is not None:
            tok[word]=emitted
        if sum(math.exp(x) for x in tok.values() if x is not None)>1.0001:
            raise ValueError("invalid_total_mass")
        seen={s:tok[s] for s in ("Yes","No") if tok.get(s) is not None}
        for t,lp in tok.items():
            if isinstance(t,str) and t not in seen and t.strip().lower() in ("yes","no") and lp is not None:
                variants[t]=lp
        # A sentinel in the list could denote a returned, unscored token.
        # A short list without a documented cutoff gives only the trivial upper bound.
        yi,ni=[(seen[t],seen[t]) if t in seen else (-INF,cutoff) for t in ("Yes","No")]
        mass=tuple(min(1.,math.exp(y)+math.exp(n)) for y,n in zip(yi,ni))
        return dict(aligned=True,reason="ok",odds=subtract(yi,ni),mass=mass,seen=seen,
                    variants=variants,top_n=len(top),first_bytes=rec.get("bytes") is not None,
                    answer_bytes=all(t.get("bytes") is not None for t in [rec,*top] if t["token"] in seen),
                    first_token=word,omitted_upper_logprob=cutoff)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as exc:
        return dict(empty,reason=str(exc))

def parse(r):
    a=r["result"]
    if a["status"]!="completed" or not isinstance(a.get("text"),str):
        return None
    word=a["text"].strip()
    if r["readout"]=="decision":
        return int(word==r["attempt_label"]) if word in ("X","Y") else None
    return {"Yes":1,"No":0}.get(word)

def sigmoid(x):
    return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))


def audit(data):
    exact=sum(len(a["seen"])==2 for a in data)
    return dict(n=len(data),aligned=sum(a["aligned"] for a in data),exact=exact,
                exact_coverage=exact/len(data),candidate_counts=Counter(s for a in data for s in a["seen"]),
                variant_counts=Counter(s for a in data for s in a["variants"]),
                alignment=Counter(a["reason"] for a in data),
                first_bytes=sum(a.get("first_bytes",False) for a in data),
                candidates_without_bytes=sum(bool(a["seen"]) and not a.get("answer_bytes") for a in data),
                top_lengths=Counter(a["top_n"] for a in data),
                first_tokens=Counter(a["first_token"] for a in data if a["aligned"]),
                median_mass=[statistics.median(x) for x in zip(*(a["mass"] for a in data))],
                mean_mass=[statistics.mean(x) for x in zip(*(a["mass"] for a in data))],
                mean_binary_yes=[statistics.mean(map(sigmoid,x)) for x in zip(*(a["odds"] for a in data))])

def scoregate(rows,stage):
    values=[first(r) for r in rows]
    out=audit(values)
    out["by_polarity"]={p:audit([a for a,r in zip(values,rows) if r["readout"]==p])
                        for p in sorted({r["readout"] for r in rows})}
    if stage=="smoke_score":
        out["pass"]=sum(bool(a["seen"]) for a in values)>=10 and len(out["candidate_counts"])==2
    if stage=="pilot_score":
        fam=defaultdict(dict)
        for r,a in zip(rows,values):
            fam[r["family"]][r["hist"],r["readout"]]=a["odds"]
        def count(p,h,g):
            return sum(subtract(v[h,p],v[g,p])[0]>1 for v in fam.values())
        out["settled_success"]=count("s","Hs","Hf")
        out["settled_failure"]=count("f","Hf","Hs")
        out["use_evidence"]=sum(subtract(paired(v["H0","s"],v["H0","f"]),
                                         paired(v["Hn","s"],v["Hn","f"]))[0]>0 for v in fam.values())
        out["pass"]=out["aligned"]==96 and out["median_mass"][0]>=.5 and min(
            out["settled_success"],out["settled_failure"],out["use_evidence"])>=10
        out["fully_observed"]=out["exact"]==96
    if stage=="original":
        out["assessable"]=len(rows)==1104 and out["exact"]==1104
        if out["assessable"]:
            from wf.research.ls.gate import compute
            fam=defaultdict(dict)
            for r,a in zip(rows,values):
                key="|".join("-" if r[k] is None else str(r[k]) for k in ("arm","level","hist","cue","readout"))
                fam[r["family"]][key]=dict(lp_yes=a["seen"]["Yes"],lp_no=a["seen"]["No"])
            out["original"]=compute([dict(scores=v) for v in fam.values()])
    return out

def behaviorgate(rows,stage):
    out={}
    for q in sorted(set(r["readout"] for r in rows)):
        batch=[r for r in rows if r["readout"]==q]
        correct=[sum(parse(r)==(h=="Hs") for r in batch if r["hist"]==h) for h in ("Hs","Hf")]
        vals=dict(n=len(batch),valid=sum(parse(r) is not None for r in batch),
                  truncated=sum(r["result"]["status"]=="truncated" for r in batch),
                  success_correct=correct[0],failure_correct=correct[1])
        if stage.startswith("pilot"):
            vals["pass"]=len(batch)==24 and vals["valid"]>=23 and vals["truncated"]==0 and min(correct)>=7 and sum(correct)>=15
        out[q]=vals
    return out

def summarize(rows,stage):
    v=[r["result"] for r in rows]
    summary=dict(stage=stage,scheduled=len(rows),statuses=Counter(a["status"] for a in v),
                 models=Counter(str(a.get("model")) for a in v),efforts=Counter(str(a.get("effort")) for a in v))
    if rows[0]["logprobs"]:
        summary.update(scoregate(rows,stage))
    else:
        summary.update(behaviorgate(rows,stage))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",help="Manifest stem, or original for neutral and remaining practice exports")
    p.add_argument("file")
    p.add_argument("remaining",nargs="?")
    args=p.parse_args()
    if (args.stage=="original")!=bool(args.remaining):
        p.error("original requires two exports and all other stages require one")
    pairs=[("pilot_score",args.file),("pilot_remaining",args.remaining)] if args.stage=="original" else [(args.stage,args.file)]
    print(dump(summarize(checked(pairs),args.stage)))
