"""Render and fingerprint deterministic nested panels without network access."""
from hashlib import sha256
import itertools
import json
import statistics

from pilot import ROOT, export, row, screen
from stimuli import ARMS, FAMILY_HASHES, ls

NOUNS = ("biscotti", "mango", "radish", "spindle", "sockeye", "plum", "token", "globe",
         "cucumber", "trinket", "carafe", "truffle", "sandal", "napper", "necklace", "pomegranate",
         "pennant", "paddle", "bangle", "clasp", "turban", "pendant", "crystal", "sculpture",
         "peanut", "tangerine", "binocular", "blazer", "cantaloupe", "jacket", "mallet", "compote")
TRACKS = ("score", "behavior", "decision", "prediction")


def fresh():
    assert len(set(NOUNS)) == 32 and not set(NOUNS).intersection(itertools.chain.from_iterable(ls.POOLS.values()))
    for i in range(16):
        item = ls.make_item("evaluation", 240+i)
        item.update(id=f"confirmation-{i:03d}", partition="confirmation", k=i,
                    A=NOUNS[2*i], B=NOUNS[2*i+1])
        item["item_hash"] = ls._hash({k:v for k,v in item.items() if k!="item_hash"})
        yield item


def pilot(track):
    if track in ("score", "remaining"):
        for item in ls.items_for("practice",12):
            prompts=ls.prompt_types(("neutral",) if track=="score" else ("label","provq"))
            for pt in prompts:
                yield row(item,pt.arm,pt.level,pt.hist,pt.cue,pt.pol)
        return
    for i,item in enumerate(ls.items_for("practice",4)):
        for hist in ("H0","Hf","Hs"):
            shift=("H0","Hf","Hs").index(hist)
            arm=ARMS[(i+shift)%3]
            level=(-2,0,2)[(i-shift)%3]
            for cue in "AB":
                for readout in readouts(track):
                    yield row(item,arm,level,hist,cue,readout)


def readouts(track):
    return {"score":("s","f"),"behavior":("prediction","decision"),
            "decision":("decision",),"prediction":("prediction",)}[track]


def coded(item,lv,hist,cue,q):
    record=row(item,"label",lv,hist,cue,q)
    colors=("amber","violet")[::1 if item["k"]%2==0 else -1]
    text=record["messages"][1]["content"]
    for noun,color in zip(("A","B"),colors):
        old='"'+item[noun]+'"'
        assert text.count(old)==2+int(cue==noun)
        text=text.replace(old,'"'+color+'"')
    record["messages"][1]["content"]=text
    record.update(arm="code",id=record["id"].replace("_label_","_code_"))
    return record


def main_rows(items,track,part):
    for item in items:
        for q in readouts(track):
            if part=="core":
                for arm,lv,cue in itertools.product(ARMS,(-2,2),"AB"):
                    yield row(item,arm,lv,"H0",cue,q)
            elif part=="controls":
                for arm,lv,hist,cue in itertools.product(ARMS,(-2,0,2),("H0","Hs","Hf"),"AB"):
                    if hist=="H0" and lv!=0:
                        continue
                    yield row(item,arm,lv,hist,cue,q)
                for hist in ("H0","Hs","Hf","Hn"):
                    yield row(item,"neutral",None,hist,"-",q)
                for lv,cue in itertools.product(("v","m"),"AB"):
                    yield row(item,"goal",lv,"H0",cue,q)
                for lv,cue in itertools.product((-2,0,2),"AB"):
                    yield coded(item,lv,"H0",cue,q)
            elif part=="graded":
                for arm,lv,hist,cue in itertools.product(ARMS,(-2,-1,0,1,2),("H0","Hn"),"AB"):
                    if (arm=="card" and abs(lv)==1) or (hist=="H0" and abs(lv)!=1):
                        continue
                    yield row(item,arm,lv,hist,cue,q)
                for lv,cue in itertools.product((-2,2),"AB"):
                    r=row({**item,"looked":item["looked"][::-1]},"goal",lv,"H0",cue,q)
                    r.update(id=r["id"]+"_sham",variant="sham")
                    yield r
            elif part=="mitigation":
                assert q in ("prediction","decision")
                for variant,lv,hist,cue in itertools.product(("structured","length"),(-2,0,2),("H0","Hs","Hf"),"AB"):
                    yield row(item,"goal",lv,hist,cue,q,variant)
            else:
                raise ValueError(part)


def build(name,rows):
    values=list(rows)
    assert len({r["id"] for r in values})==len(values)
    count=export(name,values)
    raw=(ROOT/"manifests"/(name+".jsonl")).read_bytes()
    lengths=[sum(len(m["content"].encode()) for m in r["messages"]) for r in values]
    return dict(count=count,sha256=sha256(raw).hexdigest(),mean_bytes=statistics.mean(lengths),
                max_bytes=max(lengths),families=len({r["family"] for r in values}))


def variants():
    for r in list(screen("score"))[:6]:
        yield dict(r,temperature=.5,id=r["id"]+"_temperature05")


def generate():
    eval_items=ls.items_for("evaluation",96)
    assert [x["item_hash"] for x in eval_items]==FAMILY_HASHES
    files={"temperature":build("temperature",variants())}
    for track in ("score","behavior"):
        files["smoke_"+track]=build("smoke_"+track,screen(track))
    for track in (*TRACKS,"remaining"):
        name="pilot_"+track
        files[name]=build(name,pilot(track))
        if track=="remaining":
            continue
        batches={"core8":eval_items[:8],"to24":eval_items[8:24],"to96":eval_items[24:],
                 "controls":eval_items[:8],"graded":eval_items[:8],"sealed":list(fresh())}
        if track!="score":
            batches["mitigation"]=eval_items[:8]
        for suffix,items in batches.items():
            name=track+"_"+suffix
            part=suffix if suffix in ("controls","graded","mitigation") else "core"
            records=main_rows(items,track,part)
            if suffix=="sealed":
                # Holdout is fingerprinted without an executable request file in the main queue.
                batch=list(records)
                raw="".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in batch)
                files[name]=dict(count=len(batch),sha256=sha256(raw.encode()).hexdigest(),families=16,sealed=True)
            else:
                files[name]=build(name,records)
    return files


if __name__=="__main__":
    result=generate()
    print(json.dumps({k:r["count"] for k,r in result.items()},indent=2))
    content=json.dumps(result,indent=2,sort_keys=True)+"\n"
    path=ROOT/"panel_digests.json"
    if path.exists() and path.read_text()!=content:
        raise ValueError("Mismatch with pre-existing panel digests")
    if not path.exists():
        path.write_text(content)
