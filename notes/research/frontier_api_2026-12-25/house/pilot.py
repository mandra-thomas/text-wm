"""Technical screens. These use only smoke items and never enter the evaluation."""
import json
from pathlib import Path
from stimuli import ls, stimulus

ROOT=Path(__file__).resolve().parent


def row(item, arm, level, hist, cue, readout, variant="standard"):
    ordinary = readout in ("s","f","q","r")
    if ordinary:
        pt=ls.PType(arm,level,hist,cue,readout)
        messages=ls.messages(item,pt)
        label,first=None,None
    else:
        data=stimulus(item,arm,level,hist,cue,readout,variant)
        messages=data["messages"]
        label,first=data["attempt_label"],data["attempt_first"]
    keys=[item["id"],arm,level,hist,cue,readout,variant]
    return dict(id="house_"+"_".join(map(str,keys)),family=item["id"],arm=arm,level=level,
                hist=hist,cue=cue,readout=readout,variant=variant,attempt_label=label,
                attempt_first=first,messages=messages,logprobs=ordinary)


def screen(track):
    first,second=ls.items_for("smoke",2)
    cells=[(first,"neutral",None,h,"-") for h in ("Hs","Hf","H0","Hn")]
    cells += [(second,"goal",-2,"H0",cue) for cue in ("A","B")]
    for item,arm,level,hist,cue in cells:
        for readout in (("s","f") if track=="score" else ("prediction","decision")):
            yield row(item,arm,level,hist,cue,readout)


def export(name, rows):
    path=ROOT/"manifests"/(name+".jsonl")
    path.parent.mkdir(exist_ok=True)
    text="".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in rows)
    if path.exists() and path.read_text()!=text:
        raise ValueError(f"Existing manifest differs: {name}")
    if not path.exists():
        path.write_text(text)
    return len(text.splitlines())


if __name__=="__main__":
    for track in ("score","behavior"):
        print(track,export("smoke_"+track,screen(track)))
