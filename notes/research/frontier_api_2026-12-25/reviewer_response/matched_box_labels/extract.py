"""Rebuild the compact input exclusively from the pinned public release in local Git."""
import collections, csv, gzip, hashlib, json, subprocess, sys
from pathlib import Path

REV="7a6d26ba158471dc0563937904c91b6bc672b195"
BASE="notes/research/frontier_api_2026-12-25"
HASH={
 "observations.jsonl.gz":"99c82c9ce023c002875633128d037fe7eef11194eeda8734f4b3760261763cf6",
 "scientific_design.json.gz":"8a574965550901d7bea0f61739831f41fbac7981cfb63f53634d483b496ae8d4",
 "matrix.json":"6a167a3f4416e297c91cdf1304e7b49fe0ed7f353daed706266c9f53b71eab26",
 "core_item_roster.json.gz":"1cb2603f98c63fb8287baaa7bebd8cb02de64648caef168352324d568f56b0de"}
def read(path):
    raw=subprocess.check_output(["git","show",f"{REV}:{BASE}/{path}"])
    if hashlib.sha256(raw).hexdigest()!=HASH[path]:
        raise ValueError(path)
    return gzip.decompress(raw) if path.endswith(".gz") else raw

def extract():
    design=json.loads(read("scientific_design.json.gz"))
    matrix=json.loads(read("matrix.json"))
    roster=json.loads(read("core_item_roster.json.gz"))
    models={k:v for p in matrix.values() for k,v in p["models"].items()}
    groups=collections.defaultdict(dict)
    for row in map(json.loads,read("observations.jsonl.gz").splitlines()):
        panel=row["panel"]
        if panel not in ("prediction_core8","prediction_controls","decision_core8","decision_controls"):
            continue
        g=groups[row["model"],row["effort"],panel]
        assert row["id"] not in g
        g[row["id"]]=row
    assert len(groups)==14
    records=[]
    for (model,effort,panel),rows in sorted(groups.items()):
        track=panel.split("_")[0]
        setting=models[model]["efforts"][effort]
        block=setting["panels"][panel]
        assert setting["qualified"][track] and block["finalized"] and block["stage"]=="main"
        assert block["units"]==8 and block["unit"]=="family"
        assert len(rows)==block["scheduled"]==block["completed"]==(96 if panel.endswith("core8") else 448)
        assert block["manifest_sha256"]==roster[panel]["manifest_sha256"]
        assert set(rows)==set(roster[panel]["ids"])==set(design[panel])
        for key,x in sorted(rows.items()):
            d=design[panel][key]
            if d["arm"] not in ("label","code") or d["hist"]!="H0":
                continue
            assert d["variant"]=="standard" and d["readout"]==track and x["status"]=="completed"
            assert x["answer"] in (("Yes","No",None) if track=="prediction" else ("X","Y",None))
            records.append(dict(model=model,effort=effort,endpoint=track,panel=panel,id=key,
                family=int(d["family"].split("-")[1]),label=d["arm"],level=d["level"],cue=d["cue"],
                attempt_label=d["attempt_label"],attempt_first=d["attempt_first"],status=x["status"],answer=x["answer"]))
    assert len(records)==672
    return records
if __name__=="__main__":
    rows=extract()
    with Path(sys.argv[1]).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
