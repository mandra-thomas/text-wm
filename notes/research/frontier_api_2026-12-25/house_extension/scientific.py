"""Replay full paired historical analysis or partial identification from numeric projections."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'house'))
import analysis as policy
import measure
import original_analysis as old
from wf.research.ls import build,gate,world
from verify import independent


def key(r):
    return "|".join("-" if r[k] is None else str(r[k]) for k in ("arm","level","hist","cue","readout"))


def project(row):
    result=row["result"]
    state=result["status"]
    if state not in ("completed","truncated","invalid","uncertain_charge"):
        state="unavailable"
    first=measure.first(row)
    seen=first["seen"]
    if len(seen)==2:
        code,triple=independent(row)
        if code!="exact" or abs(triple[0]-first["odds"][0])>1e-9 or abs(triple[1]-first["mass"][0])>1.1e-4:
            raise ValueError("independent score extraction")
    lo,hi=first["odds"]
    return [row["family"],key(row),state,seen.get("Yes"),seen.get("No"),
            lo if math.isfinite(lo) else None,hi if math.isfinite(hi) else None,*first["mass"]]


def decode(observations,part):
    n=12 if part=="practice" else 96
    expected={x.key for x in build.prompt_types(build.PARTITION_ARMS[part])}
    item_ids=[i["id"] for i in build.items_for(part,n)]
    all_scores={i:{} for i in item_ids}
    intervals={i:{} for i in item_ids}
    counts=Counter()
    for family,k,state,y,no,lo,hi,m0,m1 in observations:
        if family not in intervals or k not in expected or k in intervals[family]:
            raise ValueError("foreign or duplicate observation")
        counts[state]+=1
        if not 0<=m0<=m1<=1:
            raise ValueError("bad mass")
        bounds=(-math.inf if lo is None else lo,math.inf if hi is None else hi)
        if bounds[0]>bounds[1]:
            raise ValueError("inverted interval")
        intervals[family][k]=bounds
        if y is not None and no is not None:
            if state!="completed" or not all(math.isfinite(z) and z<=0 for z in (y,no)):
                raise ValueError("invalid exact score")
            if not math.isclose(y-no,bounds[0],abs_tol=1e-12) or bounds[0]!=bounds[1]:
                raise ValueError("invalid exact odds")
            all_scores[family][k]=dict(lp_yes=y,lp_no=no)
            counts["exact"]+=1
        elif y is not None or no is not None:
            counts["one_candidate"]+=1
        else:
            counts["no_candidate"]+=1
    if any(set(v)!=expected for v in intervals.values()):
        raise ValueError("incomplete denominator")
    counts["scheduled"]=n*len(expected)
    return [dict(item=i,scores=all_scores[i]) for i in item_ids],intervals,dict(counts)


def original_gate(practice):
    records,_,counts=decode(practice,"practice")
    result=dict(coverage=counts,assessable=counts.get("exact",0)==1104)
    if result["assessable"]:
        result["original"]=gate.compute(records)
    return result


def summarize(intervals,polarity):
    """Linear item contrasts retain all families, including unbounded contributions."""
    def score(scores,arm,law,hist,cue):
        stem=f"{arm}|{law}|{hist}|{cue}|"
        return measure.paired(scores[stem+"s"],scores[stem+"f"]) if polarity else scores[stem+"s"]
    def difference(scores,arm,law,hist):
        return measure.subtract(score(scores,arm,law,hist,"A"),score(scores,arm,law,hist,"B"))
    def mean(z):
        return policy.average(list(z))
    def slope(scores,arm):
        levels=[(h,l,world.level_contrast(l)) for h in world.UNCERTAIN for l in world.LEVEL_ORDER]
        xbar=sum(x for h,l,x in levels)/len(levels)
        den=sum((x-xbar)**2 for h,l,x in levels)
        items=[policy.scale(difference(scores,arm,l,h),(x-xbar)/den) for h,l,x in levels]
        return tuple(map(sum,zip(*items)))
    primary=defaultdict(dict)
    split=defaultdict(dict)
    action=defaultdict(dict)
    ranking=defaultdict(dict)
    for family,s in intervals.items():
        def contrast(arm,law,hist):
            return difference(s,arm,law,hist)
        for k in s:
            arm,law,hist,cue,readout=k.split("|")
            if readout=="s" and cue in ("A","B"):
                split[k[:-2]][family]=measure.subtract(score(s,arm,law,hist,cue),
                                                         score(s,"neutral","-",hist,"-"))
        a=slope(s,"goal")
        label=slope(s,"label")
        announce=mean(contrast("goal",world.VERBAL,h) for h in world.UNCERTAIN)
        informative=mean(contrast("goal",2,h) for h in world.UNCERTAIN)
        fail=mean(contrast("goal",l,"Hf") for l in world.LEVEL_ORDER)
        success=mean(contrast("goal",l,"Hs") for l in world.LEVEL_ORDER)
        card=mean(measure.subtract(contrast("goal",l,"Hf"),contrast("card",l,"Hf")) for l in build.THREE_LEVELS)
        values=(a,measure.subtract(a,label),announce,measure.subtract(informative,announce),fail,success,card)
        for k,v in zip(old.PRIMARY,values):
            primary[k][family]=v
        for arm in ("goal","label","card"):
            for law in (-2,2):
                k=arm+"/"+str(law)
                action[k][family]=[(score(s,arm,law,"H0",cue),policy.state(law,"H0",cue)[2]) for cue in ("A","B")]
                ranking[k][family]=policy.strict(policy.scale(contrast(arm,law,"H0"),1 if law>0 else -1))
    policies={}
    for k,data in action.items():
        res=policy.policies(data,k.split("/")[0])
        res["strict_value"]=policy.summary(policy.evaluate(data,0))
        res["correct_order"]=policy.summary(ranking[k])
        for direction in ("increasing","decreasing"):
            for result in res[direction]["held_out"].values():
                result.pop("cutoffs",None)
        policies[k]=res
    return ({k:policy.summary(v) for k,v in primary.items()},policies,
            {k:policy.summary(v) for k,v in split.items()})


def analyze(rows):
    practice=[x for x in rows if x[0].startswith("practice-")]
    evaluation=[x for x in rows if x[0].startswith("evaluation-")]
    if len(practice)+len(evaluation)!=len(rows):
        raise ValueError("unknown partition")
    qualification=original_gate(practice)
    if not qualification.get("original",{}).get("evaluate"):
        if evaluation:
            raise ValueError("evaluation after failed gate")
        return dict(qualification=qualification,status="original_gate_not_met")
    original=qualification["original"]
    records,intervals,coverage=decode(evaluation,"evaluation")
    pol=original["readout"]=="polarity_avg"
    prim,policies,split=summarize(intervals,pol)
    result=dict(qualification=qualification,coverage=coverage,linear_bounds=prim,decision_bounds=policies,
                cue_minus_neutral=split)
    if coverage.get("exact",0)==34176:
        exact=old.analyse_model(records,original,build.items_for("evaluation",96))
        for k in old.PRIMARY:
            if not math.isclose(prim[k]["bounds"][0],exact["estimands"][k]["estimate"],abs_tol=1e-9):
                raise ValueError("independent contrast reconstruction")
        result.update(status="full_exact",registered=exact)
    else:
        result.update(status="partially_identified",registered="not assessable")
    return result


if __name__=="__main__":
    with gzip.open(sys.argv[1],"rt") as f:
        data=[json.loads(line) for line in f]
    print(measure.dump(analyze(data)))
