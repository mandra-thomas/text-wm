"""Append the original house panel after a sealed score qualification and the historical gate."""
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from . import roster

MODELS=("deepseek-flash","deepseek-v4-pro","gpt-6-luna","gpt-6.1-terra")
TERMINAL=("technical_screen_failed","score_pilot_failed","practice_incomplete_scores",
          "original_gate_failed","no_sealed_score_route","complete")
STATES=TERMINAL+("awaiting_sealed_review","awaiting_neutral_practice","original_practice",
                 "evaluation","insufficient_headroom","awaiting_core")


def require(test,reason):
    if not test:
        raise ValueError(reason)


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def write_atomic(path,data):
    path.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def publish(folder,progress,observations=None,results=None):
    files={"progress.json":encode(progress)}
    if results is not None:
        raw=b"".join((json.dumps(a,allow_nan=False,separators=(",",":"))+"\n").encode()
                     for a in observations)
        files["observations.jsonl.gz"]=gzip.compress(raw,mtime=0)
        files["results.json"]=encode(results)
    sums="".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n,b in sorted(files.items()))
    files["SHA256SUMS"]=sums.encode()
    for name,content in files.items():
        path=folder/name
        if not path.exists() or path.read_bytes()!=content:
            write_atomic(path,content)


def verify_public(folder):
    """Validate the entire publication. All text outside fixed categories must be regenerated."""
    folder=Path(folder)
    require(not folder.is_symlink(),"release symlink")
    detail=json.loads((folder/"progress.json").read_bytes())
    require(set(detail)=={"model","effort","state","neutral_scheduled","neutral_aligned","neutral_exact",
                          "neutral_truncated","practice_exact","original_evaluate","families","roster_sha256"},
            "unexpected progress field")
    require(detail["model"] in MODELS and detail["model"]==folder.name and detail["effort"]=="none",
            "model or effort")
    require(detail["state"] in STATES and detail["roster_sha256"]==roster.PIN,"invalid state or manifest")
    for key in ("neutral_scheduled","neutral_aligned","neutral_exact","neutral_truncated","practice_exact","families"):
        value=detail[key]
        limit=1104 if key=="practice_exact" else 96
        require(type(value)==int and 0<=value<=limit,"counter range")
    require(detail["neutral_exact"]<=detail["neutral_aligned"]<=detail["neutral_scheduled"],"coverage")
    require(detail["original_evaluate"] is None or type(detail["original_evaluate"])==bool,"gate value")
    allowed={"progress.json","SHA256SUMS"}
    if detail["state"]=="complete":
        require(detail["families"]==96 and detail["practice_exact"]==1104
                and detail["original_evaluate"] is True,"ungated release")
        allowed.update(["results.json","observations.jsonl.gz"])
    require({p.name for p in folder.iterdir()}==allowed,"unexpected release file")
    require(all((folder/n).is_file() and not (folder/n).is_symlink() for n in allowed),"invalid file")
    expected="".join(f"{hashlib.sha256((folder/n).read_bytes()).hexdigest()}  {n}\n"
                     for n in sorted(allowed-{"SHA256SUMS"}))
    require((folder/"SHA256SUMS").read_text()==expected,"checksum mismatch")
    require((folder/"progress.json").read_bytes()==encode(detail),"progress serialization")
    if detail["state"]=="complete":
        _verify_complete(str(folder.resolve()),expected)
    return True


@lru_cache(maxsize=8)
def _verify_complete(path,sums):
    from . import scientific
    folder=Path(path)
    raw=(folder/"observations.jsonl.gz").read_bytes()
    with gzip.open(folder/"observations.jsonl.gz","rt") as f:
        obs=[json.loads(line) for line in f]
    require(len(obs)==35280,"observation count")
    for a in obs:
        require(len(a)==9 and a[2] in ("completed","truncated","invalid","uncertain_charge","unavailable")
                and all(x is None or (type(x) in (float,int) and math.isfinite(x)) for x in a[3:]),
                "unexpected observation")
    canonical=b"".join((json.dumps(a,allow_nan=False,separators=(",",":"))+"\n").encode() for a in obs)
    require(raw==gzip.compress(canonical,mtime=0),"observation serialization")
    result=json.loads(scientific.measure.dump(scientific.analyze(obs)))
    require(result["status"] in ("full_exact","partially_identified"),"ineligible evaluation")
    require((folder/"results.json").read_bytes()==encode(result),"analysis mismatch")


def neutral(prog,record):
    info=record["panels"].get("pilot_score",{})
    gate=info.get("gate") or {}
    prog.update(neutral_scheduled=int(info.get("scheduled",0)),neutral_exact=int(gate.get("exact",0)),
                neutral_aligned=int(gate.get("aligned",0)),neutral_truncated=int(gate.get("truncated",0)))
    screen=record["panels"].get("smoke_score",{})
    if screen.get("finalized") and not (screen.get("gate") or {}).get("pass"):
        return "technical_screen_failed"
    if not info.get("finalized"):
        return "awaiting_neutral_practice"
    if not gate.get("pass"):
        return "score_pilot_failed"
    if not gate.get("fully_observed"):
        return "practice_incomplete_scores"
    return None


def validated_export(campaign,model,stem,rows):
    """Read authoritative first draws. Reused behavior without likelihoods stays unobserved."""
    import run
    path=campaign.output(model,"none",stem)
    run.export(campaign.db,rows,model,"none",path)
    data=[json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(data)==len(rows),"receipt size")
    for expected,row in zip(rows,data):
        require(row["request_key"]==run.request(expected,model,"none")[0],"key mismatch")
        r=row["result"]
        require(r["status"]!="unsent","unfinished export")
        if r["status"]=="completed":
            require((r["model"],r["effort"])==(model,"none"),"version mismatch")
            settings=r.get("settings") or {}
            require(settings.get("temperature") is None and not any(settings.get(k) for k in
                       ("response_format","tools","logit_bias","text")),"changed decoding")
            if not settings.get("top_logprobs"):
                r["logprobs"]=[]
            else:
                require(settings["top_logprobs"]==20,"changed top list")
    return data


def dispatch(campaign,model):
    """Use only the caller's Campaign and its existing SQLite reservations, worker limit and provider."""
    import run
    from official import Failure
    require(model in MODELS and run.PROVIDER[model]==campaign.provider,"provider separation")
    root=campaign.root
    p=campaign.provider
    folder=root/"release/house_extension"/model
    if (folder/"progress.json").is_file():
        old=json.loads((folder/"progress.json").read_bytes())
        if old["state"] in TERMINAL and (folder/"SHA256SUMS").is_file():
            verify_public(folder)
            return old
    record=campaign.record(model,"none")
    panels=record["panels"]
    completed=sum(bool(panels.get(f"ls_{i:03d}",{}).get("finalized")) for i in range(96))
    progress=dict(model=model,effort="none",families=completed,roster_sha256=roster.PIN,
                  practice_exact=0,original_evaluate=None)

    def update(state):
        progress["state"]=state
        publish(folder,progress)
        return progress

    stop=neutral(progress,record)
    if progress["neutral_scheduled"]:
        path=root/"analysis"/model/"none/pilot_score.json"
        if path.is_file():
            measure=json.loads(path.read_bytes())
            progress["neutral_truncated"]=measure.get("statuses",{}).get("truncated",0)
    if stop:
        return update(stop)
    seal=campaign.db.execute("SELECT evidence_digest FROM live_release WHERE provider=?",(p,)).fetchone()
    if not seal:
        return update("awaiting_sealed_review")
    proof=json.loads((root/"state"/(p+"_readiness.json")).read_bytes())
    require(run.digest(proof)==seal[0] and proof["decision"]=="admit" and proof["provider"]==p,"readiness seal")
    q=proof["proposal"]["qualification"][model]["none"]
    if not q.get("score") or not q.get("fully_observed"):
        return update("no_sealed_score_route")
    if not panels.get("score_core8",{}).get("analyzed"):
        return update("awaiting_core")
    if panels.get("pilot_remaining",{}).get("technical_error"):
        raise Failure(panels["pilot_remaining"]["technical_error"])
    if not panels.get("pilot_remaining",{}).get("finalized"):
        update("original_practice")
        campaign.panel(model,"none","pilot_remaining","main",True)
    from . import scientific
    observations=[]
    fingerprints=set()
    for name in ("pilot_score","pilot_remaining"):
        rows=scientific.measure.manifest(name)
        batch=validated_export(campaign,model,name,rows)
        fingerprints.update(r["result"].get("fingerprint") for r in batch if r["result"]["status"]=="completed")
        require(len(fingerprints)<=1,"mixed fingerprints")
        observations.extend(scientific.project(r) for r in batch)
    gate=scientific.original_gate(observations)
    progress["practice_exact"]=gate["coverage"].get("exact",0)
    if not gate["assessable"]:
        return update("practice_incomplete_scores")
    progress["original_evaluate"]=gate["original"]["evaluate"]
    if not progress["original_evaluate"]:
        return update("original_gate_failed")
    update("evaluation")
    for i in range(96):
        name=f"ls_{i:03d}"
        prior=panels.get(name,{})
        if prior.get("finalized") and not prior.get("technical_error"):
            require(prior["manifest_sha256"]==roster.pins()[name],"wrong completed manifest")
            continue
        if not campaign.left:
            raise Failure("invocation_limit")
        rows,pin=roster.manifest(root,i)
        total,_=run.balances(campaign.db,p,"main")
        if p=="openai":
            run.promotion.check(campaign.db,total)
        if total>=run.TOTAL[p]*run.UNIT:
            return update("insufficient_headroom")
        campaign.panel(model,"none",name,"main",True,dynamic=(rows,pin))
        progress["families"]+=1
        update("evaluation")
    for i in range(96):
        rows,_=roster.manifest(root,i)
        batch=validated_export(campaign,model,f"ls_{i:03d}",rows)
        fingerprints.update(r["result"].get("fingerprint") for r in batch if r["result"]["status"]=="completed")
        require(len(fingerprints)<=1,"mixed fingerprints")
        observations.extend(scientific.project(r) for r in batch)
    result=json.loads(scientific.measure.dump(scientific.analyze(observations)))
    progress["state"]="complete"
    publish(folder,progress,observations,result)
    verify_public(folder)
    return progress
