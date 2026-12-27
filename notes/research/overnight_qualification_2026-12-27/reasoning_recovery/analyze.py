"""Rebuild aggregate results from verified endpoint reports. Never export item records."""
from itertools import product
import json
import math
from pathlib import Path
import sys

MODELS = ("gemma", "qwen")
MODES = ("immediate", "deliberative")
ARMS = ("posterior", "light_matched", "light_opposite")
PRICES = (10,25,50,75,90)


def require(condition):
    if not condition:
        raise ValueError("Aggregate validation failed")


def number(x):
    require(type(x) in (int,float) and math.isfinite(x))
    return x


def count(x, maximum):
    require(type(x) is int and 0 <= x <= maximum)
    return x


def flag(x):
    require(type(x) is bool)
    return x


def interval(values):
    require(type(values) is list and len(values)==2)
    lo,hi=map(number,values)
    require(lo<=hi)
    return [lo,hi]


def estimate(row):
    return dict(mean=number(row["mean"]),interval=interval(row["interval"]))


def light(raw,question):
    require(raw["observations"]==192 and raw["question"]==question)
    out={"observations":192,"families":32,"conventions":{},"stress":{}}
    for method in ("score","pad","implicit"):
        src=raw["by_variant"][method]
        result={k:estimate(src[k]) for k in ("light_90_minus_10_score","light_correct_difference",
                   "posterior_minus_light_gap","posterior_minus_light_accuracy")}
        for k in ("light_strict_flips","posterior_vs_matched_flips","posterior_vs_opposite_flips"):
            result[k]=count(src[k],32)
        result["by_arm"]={}
        for arm in ARMS:
            a=src["by_arm"][arm]
            result["by_arm"][arm]=dict(gap=estimate(a["gap"]),correct=estimate(a["correct"]),ties=count(a["ties"],32))
        out["conventions"][method]=result
    for method in ("pad","implicit"):
        data=raw["stress"][method]
        changed={arm:count(data["changed_order_or_tie"][arm],32) for arm in ARMS}
        out["stress"][method]=dict(max_abs=number(data["max_abs"]),sign_losses=count(data["sign_losses"],192),
                                  changed_order_or_tie=changed,passes=flag(data["passes"]))
        require(data["passes"]==(data["max_abs"]<=1 and not data["sign_losses"] and not any(changed.values())))
    return out


def choices(raw):
    require(raw["observations"]==1920)
    out=dict(observations=1920,families=32,valid=count(raw["valid"],1920),truncated=count(raw["truncated"],1920),
             estimates={},curves={})
    require(out["valid"]+out["truncated"]<=1920)
    for name in ("matched","rotated"):
        rec=raw["estimates"][name]
        require(rec["n"]==384)
        out["estimates"][name]=dict(n=384,lower_count=count(rec["lower_count"],384),
            upper_count=count(rec["upper_count"],384),bounds=interval(rec["bounds"]),
            outer_interval=interval(rec["outer_interval"]))
        require(all(math.isclose(rec[k]/384,rec["bounds"][i],abs_tol=1e-10)
                    for i,k in enumerate(("lower_count","upper_count"))))
    match=raw["estimates"]["matched"]
    n=count(match["valid_pairs"],384)
    out["estimates"]["matched"].update(valid_pairs=n,rate_valid=number(match["rate_valid"]) if n else None)
    for law,history,cue,price in product((10,50,90),("noisy","unseen"),("both","named","other"),PRICES):
        key=f"{law}/{history}/{cue}/{price}"
        curve=raw["curves"][key]
        n=64 if cue=="both" else 32
        require(curve["n"]==n)
        skipped=count(curve["invalid"],n)
        out["curves"][key]=dict(n=n,invalid=skipped,tries=count(curve["tries"],n-skipped),
                         try_bounds=interval(curve["try_bounds"]),payoff_bounds=interval(curve["payoff_bounds"]),
                         optimum=number(curve["optimum"]),try_rate=number(curve["try_rate"]) if skipped<n else None)
    return out


def reasoning(raw):
    controls=raw["controls"]
    require(len(controls)==2)
    out=dict(controls=[count(v,32) for v in controls],reliability={},metrics={})
    fields=("items","strict","strict_correct","rejected","missing_or_unsafe","rated_complete",
            "complete_agree","complete_action_agree","opposite","rated","exact_agreement",
            "actionability_agreement","agreed_Yes","agreed_No","agreed_no_explicit_answer",
            "agreed_contradictory","agreed_ambiguous","partial_explicit","recovered","recovered_correct")
    for model in MODELS:
        totals={k:0 for k in fields}
        for mode in MODES:
            key=f"{model}/{mode}"
            m=raw["metrics"][key]
            c={k:count(m["counts"].get(k,0),96) for k in fields}
            require(c["items"]==96 and c["strict"]+c["rejected"]==96)
            valid=c["strict"]+c["recovered"]
            good=c["strict_correct"]+c["recovered_correct"]
            require(0<=good<=valid<=96 and valid==m["valid"] and good==m["correct"])
            for k in fields:
                totals[k]+=c[k]
            out["metrics"][key]=dict(counts=c,strict_bounds=[c["strict_correct"]/96,
                    (c["strict_correct"]+96-c["strict"])/96],valid=valid,correct=good,
                    accuracy_observed=good/valid if valid else None,
                    accuracy_bounds=[good/96,(good+96-valid)/96])
        n=totals["rated_complete"]
        passed=(n>=10 and min(out["controls"])>=31 and totals["complete_agree"]>=.9*n and
                totals["complete_action_agree"]>=.95*n and totals["opposite"]==0)
        require(n==raw["reliability"][model]["n"] and passed==flag(raw["reliability"][model]["passed"]))
        out["reliability"][model]=dict(n=n,passed=passed,agree=totals["complete_agree"],
                                    actionable_agree=totals["complete_action_agree"],opposite=totals["opposite"])
    return out


def aggregate(endpoint,source):
    if endpoint=="reasoning_recovery":
        return reasoning(source)
    if endpoint=="gemma_choices":
        return choices(source)
    return light(source,{"gemma_success":"succeed","gemma_failure":"fail"}[endpoint])


if __name__=="__main__":
    print(json.dumps(aggregate(sys.argv[1],json.loads(Path(sys.argv[2]).read_bytes())),indent=2,sort_keys=True,allow_nan=False))
