"""From text-wm-pilot run python3 /path/to/verify.py. No weights or project imports."""
import csv, hashlib, io, json, subprocess
from collections import Counter
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
from itertools import product

if not __debug__: raise RuntimeError("Run without -O so checks execute")
OUT = Path(__file__).resolve().parent
ARCH = "75cd1c9b5123e684eb5de72ee7760681b519a401:notes/research/linguistic_presentation_2026-12-25/archived/"
RAW = "53ed938770a03bed451658777fa12f51c3a43f18:notes/research/LS_analysis/"
MODELS = ("gemma4-31b-it","qwen3.8-27b")
DIRS = {"s":"success","f":"inverted_failure","S":"paired"}
N = 96
sources = {}
def get(path):
    blob = subprocess.check_output(["git","show",path])
    sources[path] = hashlib.sha256(blob).hexdigest()
    return blob
def files(prefix, manifest):
    checks = {p:h for h,p in (line.split() for line in get(prefix+manifest).decode().splitlines())}
    def read(path):
        raw = get(prefix+path)
        assert sources[prefix+path] == checks[path], path
        return raw
    return read
def unique(items):
    items=list(items)
    obj = dict(items)
    assert len(obj) == len(items)
    return obj
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        c.writeheader()
        c.writerows(rows)
def num(q): return format(float(q),".12f")
def avg(vals): return sum(vals,D(0))/N
def indexes(vals,test): return " ".join(f"{i:03d}" for i,v in enumerate(vals) if test(v))
def csvrows(path):
    return list(csv.DictReader(io.StringIO(archive(path).decode())))
archive=files(ARCH,"SHA256SUMS")
primary=files(RAW,"SHA256SUMS_ALL")
for source in ["score.py","world.py"]:
    get(RAW.split(":")[0]+":wf/research/ls/"+source)
families=unique(((r["model"],int(r["level"]),int(r["item"])),r) for r in csvrows("families.csv")
    if r["model"] in MODELS and r["arm"]=="goal" and r["hist"]=="H0" and r["level"] in ("-2","0","2"))
assert set(families)==set(product(MODELS,[-2,0,2],range(N)))
top_table=unique((r["model"],r) for r in csvrows("top_tokens.csv") if r["model"] in MODELS and r["arm"]=="goal")
values=unique(((r["model"],int(r["level"]),r["direction"]),r) for r in csvrows("values.csv")
    if r["model"] in MODELS and r["arm"]=="goal" and r["hist"]=="H0" and r["level"] in ("-2","2"))
# Only metadata and immutable records are loaded. No previous analysis code runs.
pairs,topchecks,rawchecks,cutoffs,table,movement,discrepancies=[],[],[],[],[],[],[]
IDs=[f"evaluation-{i:03d}" for i in range(N)]
identity={}
for m in MODELS:
    path="evaluation/"+m+"/"
    done,gate,meta=[json.loads(primary(path+f+".json")) for f in ("DONE","tokenization_gate","run_meta")]
    assert done["items"]==IDs and done["model"]==m==meta["model"] and done["revision"]==meta["revision"]
    assert gate["ok"] and gate["candidate_text"]==["Yes","No"]
    tokens=dict(zip(gate["candidates"],["yes","no"]))
    data=primary(path+"scores.jsonl")
    assert done["scores_sha256"]==hashlib.sha256(data).hexdigest()
    records=unique((r["item"],r) for r in (json.loads(line,parse_float=D,object_pairs_hook=unique) for line in data.splitlines()))
    assert set(records)==set(IDs)
    counts=Counter()
    for i,ID in enumerate(IDs):
        src=records[ID]
        assert src["item_hash"]==identity.setdefault(ID,src["item_hash"])
        assert len(src["scores"])==done["n_prompts_per_item"]==356
        for level in (-2,0,2):
            row=families[m,level,i]
            for cue in "AB":
                logs={}
                for q in "sf":
                    rec=src["scores"][f"goal|{level}|H0|{cue}|{q}"]
                    yes,no=map(D,(rec["lp_yes"],rec["lp_no"]))
                    assert max(yes,no)<=rec["lp_top"]
                    top=tokens.get(rec["top"],"other")
                    if top!="other": assert rec["lp_top"]==rec["lp_"+top]
                    logs[q]=yes-no
                    if level==-2:
                        counts[top]+=1
                        topchecks.append(dict(model=m,item=ID,cue=cue,question=q,yes=yes,no=no,recorded_top=top,
                            top_id=rec["top"],top_logp=rec["lp_top"],candidate_tie=int(yes==no)))
                scores={"s":logs["s"],"f":-logs["f"],"S":(logs["s"]-logs["f"])/2}
                for k,v in scores.items(): assert D(row[k+cue])==v,(m,ID,level,k,cue,v)
                assert (D(row["s"+cue])+D(row["f"+cue]))/2==scores["S"]
                pairs.append(dict(model=m,item=ID,level=level,cue=cue,success=scores["s"],failure_before_inversion=logs["f"],
                    inverted_failure=scores["f"],paired=scores["S"]))
    for k in ["yes","no","other"]: assert counts[k]==int(top_table[m][k])
    assert sum(counts.values())==int(top_table[m]["n"])==384
    rawchecks.append(dict(model=m,revision=done["revision"],precision=meta["env"]["dtype"],items=len(records),
        source_prompts_checked=N*3*4,score_fields_checked=N*3*6,top_ids_checked=sum(counts.values()),yes=counts["yes"],
        no=counts["no"],other=counts["other"],candidate_ties=sum(r["candidate_tie"] for r in topchecks if r["model"]==m)))
    for k,label in DIRS.items():
        gaps={}
        for level,law in [(0,"random"),(2,"favorable"),(-2,"reversed")]:
            a,b=([D(families[m,level,i][k+cue]) for i in range(N)] for cue in "AB")
            gap=[x-y for x,y in zip(a,b)]
            gaps[level]=gap
            if level==0: continue
            key=dict(model=m,readout=label,assignment=law)
            # Each family contributes two equally probable cue presentations.
            # Count attempts and compute expected payoff two ways, exactly.
            sign=level//2
            pA=F(5+4*sign,10)
            pB=1-pA
            def value(na,nb):
                direct=(na*pA+nb*pB+(2*N-na-nb)*F(1,2))/(2*N)
                assert direct==F(1,2)+sign*F(1,5)*(na-nb)/N
                return direct
            positive=lambda x: sum(v>0 for v in x)
            na,nb=map(positive,(a,b))
            ta,tb=a.count(0),b.count(0)
            strict=value(na,nb)
            weak=value(na+ta,nb+tb)
            tie_values=[value(na+u,nb+v) for u,v in product([0,ta],[0,tb])]
            boundary=[]
            for t in [D("-Infinity")]+sorted(set(a+b)):
                ca,cb=(sum(x<=t for x in arr) for arr in (a,b))
                v=value(N-ca,N-cb)
                assert v==F(1,2)+F(sign*(cb-ca),5*N)
                boundary.append((t,ca,cb,v))
            best=max(x[-1] for x in boundary)
            assert boundary[0][-1]==boundary[-1][-1]==F(1,2)
            for t,ca,cb,v in boundary:
                cutoffs.append(dict(**key,threshold=t,F_A_numerator=ca,F_B_numerator=cb,denominator=N,
                    attempts_A=N-ca,attempts_B=N-cb,value_exact=str(v),value=num(v),optimal=int(v==best)))
            valid=[t for t,_,_,v in boundary if v==best]
            # Worst and best possible increasing maxima if each score can change
            # independently by 1 micro-nat. Monotonicity yields extremizing vectors.
            def perturb(d):
                newA=[x+d*sign*D("0.000001") for x in a]
                newB=[x-d*sign*D("0.000001") for x in b]
                return max([F(1,2)]+[value(sum(x>t for x in newA),sum(x>t for x in newB)) for t in set(newA+newB)])
            low,high=perturb(-1),perturb(1)
            assert low<=best<=high
            old=values[m,level,k]
            for field,v in [("zero",strict),("up",best),("delta",avg(gap)),("attempt_A",F(na,N)),("attempt_B",F(nb,N)),("correct",sum(sign*g>0 for g in gap))]:
                if abs(float(old[field])-float(v))>1e-12: discrepancies.append([key,field,old[field],str(v)])
            table.append(dict(**key,positive_A=na,positive_B=nb,ties_A=ta,ties_B=tb,strict_exact=str(strict),strict=num(strict),
                attempt_ties=num(weak),half_ties=num((strict+weak)/2),arbitrary_tie_low=num(min(tie_values)),arbitrary_tie_high=num(max(tie_values)),
                best_increasing=num(best),boundaries=len(boundary),maximizers=len(valid),first_best=valid[0],last_best=valid[-1],
                A_above_B=positive(gap),A_below_B=sum(g<0 for g in gap),A_equals_B=gap.count(0),
                min_A_minus_B=min(gap),min_abs_gap=min(map(abs,gap)),mean_A_minus_B=num(avg(gap)),
                min_gap_items=indexes(gap,lambda x:x==min(gap)),tied_A_items=indexes(a,lambda x:x==0),tied_B_items=indexes(b,lambda x:x==0),
                min_nonzero_magnitude=min(abs(x) for x in a+b if x!=0),rounding_best_low=num(low),rounding_best_high=num(high)))
        shift=[x-y for x,y in zip(gaps[-2],gaps[0])]
        movement.append(dict(model=m,readout=label,favorable=num(avg(gaps[2])),random=num(avg(gaps[0])),reversal=num(avg(gaps[-2])),
            reversed_less_random=num(avg(shift)),positive=positive(shift),negative=sum(x<0 for x in shift),exact_zero=shift.count(0),
            above_rounding=sum(x>D("0.000004") for x in shift),below_rounding=sum(x<D("-0.000004") for x in shift),
            within_rounding=sum(abs(x)<=D("0.000004") for x in shift)))
# Independently compare the twelve central estimates with the displayed three-place hypotheses.
expected=[.700,.450,.694,.496,.700,.496,.502,.500,.523,.490,.700,.321]
for r,ref in zip(table,expected,strict=True):
    if round(float(r["strict"]),3)!=ref: discrepancies.append([r["model"],r["readout"],r["assignment"],"zero",ref,r["strict"]])
    ref=.700 if r["assignment"]=="favorable" else .500
    if float(r["best_increasing"])!=ref: discrepancies.append([r["model"],r["readout"],r["assignment"],"best",ref,r["best_increasing"]])
for name,rows in [("rows",pairs),("recorded_top",topchecks),("verification",rawchecks),("boundaries",cutoffs),("summary",table),("shift",movement)]:
    write(name+".csv",rows)
(OUT/"sources.sha256").write_text("".join(f"{v}  {k}\n" for k,v in sorted(sources.items())))
(OUT/"discrepancies.json").write_text(json.dumps(discrepancies,indent=2)+"\n")
print(f"Checked {len(pairs)*2} source questions, {len(topchecks)} reversed top tokens, {len(cutoffs)} boundaries, {len(discrepancies)} numerical discrepancies.")
assert not discrepancies
