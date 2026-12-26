"""CPU audit of relative versus thresholded scores in three archived practice instruments."""
import argparse
import gzip
import hashlib
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def lines(p, compressed=False):
    with (gzip.open(p,"rt") if compressed else p.open()) as stream:
        for line in stream:
            yield json.loads(line)

def summary(pairs):
    assert all(set(x)=={False,True} for x in pairs)
    pos=[x[True] for x in pairs]
    neg=[x[False] for x in pairs]
    gaps=[a-b for a,b in zip(pos,neg)]
    return dict(pairs=len(gaps),strict_wins=sum(v>0 for v in gaps),ties=sum(v==0 for v in gaps),
                strict_zero_positive=sum(v>0 for v in pos),strict_zero_negative=sum(v<0 for v in neg),
                mean_gap=mean(gaps),median_gap=median(gaps),
                auc=mean((a>b)+.5*(a==b) for a in pos for b in neg))
def putpair(groups,key,label,value):
    assert label not in groups[key]
    groups[key][label]=value
def audit(paths):
    closed=paths["cue_closed"]
    registered={name.strip("./"):digest for digest,name in [r.split() for r in (closed/"SHA256SUMS").read_text().splitlines()]}
    allgates=read(closed/"metrics.json")
    assert sha(closed/"metrics.json")==registered["metrics.json"]
    roster=[r for r in lines(paths["cue_roster"],True) if r["split"]=="practice" and r["source"]=="CUE26"]
    output={}
    for m in ["qwen3.8-27b","gemma4-31b-it"]:
        p=paths["cue_scores"]/m/"receipts.jsonl"
        assert sha(p)==registered[m+"/receipts.jsonl"]
        data={r["d"]["id"]:r["d"]["s"] for r in lines(p)}
        for arm,gate in allgates[m]["gates"].items():
            sub=[r for r in roster if r["arm"]+"/"+r["template"]==arm]
            pool=defaultdict(dict)
            vals={}
            for r in sub:
                s=data[r["id"]]
                if r["pol"]=="map":
                    putpair(pool,(r["family"],r["c"]),r["map_yes"],s)
                else:
                    vals[(r["family"],r["c"],r["h"],r["pol"])]=s if r["pol"]=="s" else -s
            result=summary(list(pool.values()))
            assert [result["strict_zero_positive"],result["strict_zero_negative"]]==gate["mapping"]
            fam=sorted({r["family"] for r in sub})
            # Average over the same cues and questions as the published noisy-history gate.
            shifts=[mean(vals[f,c,"H0",pol]-vals[f,c,"Hn",pol] for c in "AB" for pol in "sf") for f in fam]
            favors=[mean(vals[f,"A","H0",pol]-vals[f,"B","H0",pol] for pol in "sf") for f in fam]
            assert sum(v>0 for v in shifts)==gate["noisy"] and sum(v>0 for v in favors)==gate["favorable"]
            output[m+"/"+arm]=dict(registered=gate,mapping=result,
                                    noisy_history_change=shifts,favorable_gap=favors)
    parent=paths["fresh_scores"]
    done=read(parent/"DONE.json")
    assert done["status"]=="closed" and sha(parent/"receipts.jsonl")==done["sha256"]
    index={r["d"]["id"]:r["d"]["s"] for r in lines(parent/"receipts.jsonl") if "s" in r["d"]}
    for track in ["law","display"]:
        pool=defaultdict(dict)
        for r in lines(paths["fresh_roster"],True):
            if r["split"]=="practice" and r["track"]==track:
                yes=(r["before"]>.5) if track=="law" else (r["before"]<.5)
                putpair(pool,r["family"],yes,index[r["id"]])
        result=summary(list(pool.values()))
        gate=read(parent/"gates.json")[track]
        assert [result["strict_zero_negative"],result["strict_zero_positive"]]==gate["correct"]
        output["fresh_controls/"+track]=dict(registered=gate,reading=result)
    source=paths["one_box_practice"]
    assert sha(source/"receipts.jsonl")=="42d88809e3aa8ffb7f45a8510c0a4b3611221c10a8075857be6f4ee71e5bc5b8"
    pool=defaultdict(dict)
    for envelope in lines(source/"receipts.jsonl"):
        r=envelope["rows"][0]
        if r["stage"]=="choice":
            key=(r["family"],*r["id"].split("/")[-2:])
            putpair(pool,key,r["expected"]==0,r["score"])
    result=summary(list(pool.values()))
    gate=read(source/"report.json")["qualification"]["xy_control_correct_of_32"]
    assert [result["strict_zero_positive"],result["strict_zero_negative"]]==[gate["X"],gate["Y"]]
    output["one_box_choice"]=dict(registered=gate,choice=result)
    return output
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(audit({k:Path(v) for k,v in read(args.inputs).items()}),sort_keys=True,indent=2,allow_nan=False)+"\n")
