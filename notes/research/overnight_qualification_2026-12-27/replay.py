"""Reconstruct every contrast from both scored paths on the pre-existing sample."""
from collections import defaultdict
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean
import sys

from canonical_score import paired_sign_range


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_rows(root):
    study = root / "qualification_audit_2026-12-26/padding"
    location = study / "retrieved/out"
    require(read(study/"CLOSED.json")["verified"] is True, "Receipt replay is missing")
    seals=read(location/"DONE.json")
    require(set(seals)=={"receipts.jsonl","joint.csv","summary.json","detail.csv"}, "Output roster differs")
    for name,checksum in seals.items():
        require(digest(location/name)==checksum, "Changed "+name)
    path = study/"snapshot/compare.py"
    require(digest(path)=="ecc8fe26418ce85870047624957ba55d27786d7befb2a22bf02d4fccba240e9a","Unexpected comparison module")
    spec=importlib.util.spec_from_file_location("comparison",path)
    comparison=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    _, rows, old, gates = comparison.population(root/"open_cue_precision_2026-12-26/cue",
        root/"futurama_parallel_2026-12-26/cue/closed/gemma4-31b-it")
    data = comparison.verify(location/"receipts.jsonl")
    require(len(data)==3456 and set(data)=={r["id"] for r in rows},"Unexpected sample")
    raw = defaultdict(dict)
    exposure = defaultdict(int)
    for r in rows:
        d = data[r["id"]]
        y = old[r["id"]]
        require(y["n_tok"]==d["n_tok"],"Prompt length changed")
        for field, value in (("archive",y["s"]),("repeat",d["repeat"]),("explicit_mask",d["explicit0"]),("seven_pad",d["pad"])):
            exposure[field] += int(d["s"]!=value)
        key = (r["arm"], r["template"], r["family"], r["a"])
        token = (r["c"],r["pol"])
        require(token not in raw[key],"Duplicate matched record")
        raw[key][token] = (d["explicit0"],d["pad"])
    require(len(raw)==864 and all(len(v)==4 for v in raw.values()),"Incomplete group")
    return raw, dict(exposure), gates, location


def combine(raw, readout):
    result = {}
    for key,cell in raw.items():
        values = []
        for side in (0,1):
            s = cell["A","s"][side] - cell["B","s"][side]
            f = cell["B","f"][side] - cell["A","f"][side]
            values.append({"success":s,"inverted_failure":f,"paired":(s+f)/2}[readout])
        result[key] = values
    return result


def audit(root):
    if not __debug__:
        raise RuntimeError("Sealed replay requires assertions enabled")
    raw, exposure, gates, location=load_rows(root)
    result = {"different_singleton_scores":exposure,"measurements":3456,"conditions":{}}
    verified = {}
    with (location/"joint.csv").open() as source:
        for r in csv.DictReader(source):
            if (r["reference"],r["comparison"])==("explicit0","pad"):
                verified[r["arm"],r["description"],r["readout"]]=tuple(int(r[k]) for k in ("correct_before","correct_after","changed"))
    for readout in ("paired","success","inverted_failure"):
        gaps=combine(raw,readout)
        families=sorted({key[2] for key in gaps})
        for arm,name in sorted({key[:2] for key in gaps}):
            def series(rate):
                return [gaps[arm,name,f,rate] for f in families]
            conditions={}
            for rate in (2,10,18):
                points=series(rate)
                conditions[str(rate)]=dict(strict_cross=sum(a*b<0 for a,b in points),
                    ties_changed=sum((a==0)!=(b==0) for a,b in points),
                    max_shift=max(abs(a-b) for a,b in points),
                    mean_gap=[mean(pair[i] for pair in points) for i in (0,1)])
            # Same computation convention for both rules in each outcome.
            before=[]
            after=[]
            for a,b in zip(series(18),series(2)):
                before.append(a[0]>0 and b[0]<0)
                after.append(a[1]>0 and b[1]<0)
            low,high=zip(*(paired_sign_range(int(x),int(y)) for x,y in zip(before,after)))
            tally=(sum(before),sum(after),sum(x!=y for x,y in zip(before,after)))
            require(verified[arm,name,readout]==tally,"Joint mismatch")
            result["conditions"][f"{arm}/{name}/{readout}"]=dict(n=len(families),per_rule=conditions,
                original_gates=gates[arm+"/"+name],joint_zero=tally[0],joint_seven=tally[1],
                joint_changed=tally[2],joint_both=sum(low),joint_either=sum(high))
    d=result["conditions"]
    for rate in (2,10,18):
        subset=[item["per_rule"][str(rate)] for name,item in d.items() if name.endswith("/paired")]
        expected=read(location/"summary.json")["explicit0_vs_pad"][str(rate)]
        require(sum(s["strict_cross"] for s in subset)==expected["cross"] and
                sum(s["ties_changed"] for s in subset)==expected["ties"] and
                max(s["max_shift"] for s in subset)==expected["max_abs"], "Pooled result mismatch")
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),indent=2,sort_keys=True,allow_nan=False))
