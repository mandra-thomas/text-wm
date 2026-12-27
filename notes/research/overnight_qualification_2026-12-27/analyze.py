"""Reanalyze held-out Qwen results and check the saved estimates from individual receipts."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from scipy.stats import binomtest


def read(path):
    return json.loads(path.read_bytes())


def require_digest(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Invalid digest on {path.name}")


def extract(root, diagnostics):
    outputs = {}
    for panel, size in (("a", 5888), ("vi", 384)):
        folder = root/panel
        done = read(folder/"DONE.json")
        assert read(folder/"verified.json") == done
        require_digest(folder/"results.json", done["results_sha256"])
        require_digest(folder/"observations.jsonl", done["journal_sha256"])
        report = read(folder/"results.json")
        rows = [json.loads(line)["rows"][0] for line in (folder/"observations.jsonl").read_bytes().splitlines()]
        assert len(rows) == size == len({r["id"] for r in rows})
        out = {"scope":report["scope"], "families":report["n_families"], "observations":size,
               "polarity_agreement":report["polarity_check"], "readouts":{}}
        for readout, published in report["readouts"].items():
            if panel=="a":
                scores=defaultdict(dict)
                for r in rows:
                    if r["crossover"] or r["stage"] not in {"success","failure"}: continue
                    key=(r["form"],r["role"],r["family"],r["target"],r["rule"],r["cue"])
                    scores[key][r["stage"]]=r["score"]
                joint=defaultdict(list)
                for form,role,family,target,rule,cue in scores:
                    if (rule,cue)!=(90,0):continue
                    def gap(rule):
                        def oriented(cue):
                            pair=scores[form,role,family,target,rule,cue]
                            return {"success":pair["success"],"inverted_failure":-pair["failure"],
                                    "paired":(pair["success"]-pair["failure"])/2}[readout]
                        return oriented(target)-oriented(1-target)
                    joint[form+"."+role].append(gap(90)>0 and gap(10)<0)
                for cell,values in joint.items():
                    assert len(values)==64 and statistics.mean(values)==published["estimates"][cell+".joint"]["mean"]
                out["readouts"][readout]=dict(published, strict_joint_by_condition={k:sum(v) for k,v in joint.items()},
                                               targets_per_condition=64)
            else:
                raw=defaultdict(dict)
                for r in rows:
                    raw[r["family"],r["named"],r["arm"]][r["question"]]=r["score"]
                def get(f,n,arm):
                    v=raw[f,n,arm]
                    return {"success":v["succeed"],"inverted_failure":-v["fail"],
                            "paired":(v["succeed"]-v["fail"])/2}[readout]
                transitions=defaultdict(int)
                diffs=[]
                for f in sorted({r["family"] for r in rows}):
                    def gap(arm):
                        return get(f,True,arm)-get(f,False,arm)
                    def sign(x):
                        return (x>0)-(x<0)
                    transitions[str((sign(gap("light_matched")),sign(gap("light_opposite"))))]+=1
                    diffs.append((gap("light_opposite")-gap("light_matched"))/2)
                assert abs(statistics.mean(diffs)-published["light_90_minus_10_score"]["mean"])<1e-10
                out["readouts"][readout]=dict(published,light_gap_sign_transitions=dict(transitions))
        outputs[panel]=out
    data=read(diagnostics)["cells"]
    outputs["practice"]={}
    for name,cell in data.items():
        wins,n=cell["wins"],cell["pairs"]
        obj=dict(wins=wins,pairs=n,auc=cell["auroc"])
        if name.startswith("vi/"):
            # Exactly one pair per family and display. Different displays share families.
            obj["exact_binomial_95_if_independent_families"]=list(binomtest(wins,n).proportion_ci())
        outputs["practice"][name]=obj
    return outputs


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for argument in ("panels","practice_diagnostics","output"):
        p.add_argument(argument,type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(extract(args.panels,args.practice_diagnostics),indent=2,sort_keys=True,allow_nan=False)+"\n")
