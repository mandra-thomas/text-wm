"""Extract checked listing-order, maintenance, native-response and numerical-report results."""
from argparse import ArgumentParser
from pathlib import Path
import json
import hashlib


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def original(path):
    mark=load(path/"replayed.json")
    r=load(path/"report.json")
    assert mark["status"]=="replayed" and mark["count"]==r["count"]
    assert digest(path/"report.json")==mark["report_sha256"]
    assert digest(path/"receipts.jsonl")==r["receipt_sha256"]==mark["journal_sha256"]
    return r


def extract(order, parent, posterior):
    out={}
    for m in ("gemma","qwen"):
        folder=order/m
        receipt=load(folder/"DONE.json")
        assert load(folder/"verified.json")["state"]=="complete"
        assert digest(folder/"results.json")==receipt["results_sha256"]
        assert digest(folder/"receipts.jsonl")==receipt["journal_sha256"]
        cells=load(folder/"results.json")
        listing={}
        for key,cell in cells.items():
            if "summary" not in cell:
                listing[key]={"status":cell["status"]}
                continue
            paired=cell["summary"]["paired"]
            mapping=cell["supplement"]["by_order_rule_question"]["both/both/both"]["answers"]["all"]
            listing[key]=dict(original_status=cell["status"],interpretation=cell["interpretation_pass"],
                mapping=mapping,practice_favorable_by_order=[v["favorable"] for v in cell["practice"]],
                patterns=paired["patterns"],mean_order_shift=paired["means"]["strong_order"],
                interval=paired["interval"],all_four=paired["means"]["correct_all"])
        maint=original(parent/m/"b/evaluation")["analysis"]
        report=original(parent/m/"iv/practice")
        rows=[json.loads(line)["rows"][0] for line in (parent/m/"iv/practice/receipts.jsonl").read_bytes().splitlines()]
        practice={}
        for thinking,label in ((False,"immediate"),(True,"deliberative")):
            group=[r for r in rows if r["thinking"]==thinking]
            valid=[r for r in group if r["valid"]]
            correct=sum(r["answer"]==r["choices"][r["expected"]] for r in valid)
            practice[label]=dict(n=len(group),valid=len(valid),correct_observed=correct,
                    best_case=correct+len(group)-len(valid),truncated=sum(r["truncated"] for r in group))
            assert len(valid)==report["qualification"]["by_mode"][label]["valid"]
        out[m]=dict(listing_order=listing,maintenance={k:v for k,v in maint["contrasts"].items() if "joint_count" in v},
                    native_practice=practice)
    numeric=load(posterior/"verified.json")
    out["qwen"]["numerical_reports"]={k:numeric[k] for k in ("pilot","extended","evaluation","ranking")}
    return out

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("listing_order_results","final_campaign_results","supplementary_numerical_results","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(extract(a.listing_order_results,a.final_campaign_results,a.supplementary_numerical_results),
                                  indent=2,sort_keys=True,allow_nan=False)+"\n")
