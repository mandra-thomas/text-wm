"""Paired partial-identification analysis. One endpoint version and effort at a time."""
import argparse
from collections import Counter,defaultdict
import functools
import math
import numpy as np
from scipy.special import expit
from measure import ANY,INF,audit,checked,dump,first,paired,parse,subtract
from stimuli import ls
from wf.research.ls import world

def add(x,y):
    return x[0]+y[0],x[1]+y[1]

def scale(x,a):
    if a==0:
        return 0.,0.
    return (a*x[0],a*x[1]) if a>0 else (a*x[1],a*x[0])

def absolute(x):
    return (0. if x[0]<=0<=x[1] else min(map(abs,x)),max(map(abs,x)))

def strict(x,cut=0.):
    return int(x[0]>cut),int(x[1]>cut)

def action(x,rule):
    if rule=="always":
        return 1.,1.
    if rule=="never":
        return 0.,0.
    return strict(x,rule)

def point(x):
    return x,x

def average(v):
    return tuple(float(np.mean(z)) for z in zip(*v))

def state(level,hist,cue):
    """Return marginal cue mass, posterior success and payoff gain, conditional on history."""
    prior=world.posterior(None,None,hist)
    a,b=world._ab(level) if level is not None else (1.,1.)
    if cue=="B":
        a,b=1-a,1-b
    yes,no=prior*a,(1-prior)*b
    return yes+no,yes/(yes+no),.5*(yes-no)

@functools.lru_cache(maxsize=20)
def bootstrap(n):
    return np.random.default_rng(25122026).integers(0,n,(5000,n))

def summary(d):
    v=np.asarray([d[k] for k in sorted(d)],float)
    if len(v)==0:
        return dict(n=0)
    assert (v[:,0]<=v[:,1]).all()
    b=v[bootstrap(len(v))].mean(axis=1)
    ci=[float(np.sort(b[:,j])[i]) for j,i in ((0,124),(1,4875))]
    avg=v.mean(axis=0)
    return dict(n=len(v),identified=int((v[:,0]==v[:,1]).sum()),bounds=avg.tolist(),outer95=ci)

def evaluate(records,rule):
    # Each record is a family with both oriented score intervals and signed cue gains.
    return {f:add(point(.5),tuple(sum(z) for z in zip(*(scale(action(x,rule),g) for x,g in cells))))
            for f,cells in records.items()}

def cutoffs(records):
    vals=sorted({v for cells in records.values() for x,g in cells for v in x if math.isfinite(v)})
    return [0.,"never","always"]+([math.nextafter(vals[0],-INF)] if vals else [])+vals

def fit(records):
    # With fixed cutoff each interval can independently favor or hurt utility.
    # Maximize the two envelopes separately. Never train a policy on the upper envelope.
    # Sort once per envelope and use right insertion for a strict cutoff,
    # keeping all tied observations together. Infinite endpoints remain uncertain.
    candidates=cutoffs(records)
    cuts=np.asarray([c if isinstance(c,float) else 0. for c in candidates])
    array=np.asarray([(x[0],x[1],g) for cells in records.values() for x,g in cells],float)
    lo,hi,gain=array.T
    envelopes=[]
    for endpoints in (np.where(gain>0,lo,hi),np.where(gain>0,hi,lo)):
        order=np.argsort(endpoints)
        prefix=np.r_[0.,np.cumsum(gain[order])]
        totals=prefix[-1]-prefix[np.searchsorted(endpoints[order],cuts,side="right")]
        totals[1]=0.
        totals[2]=prefix[-1]
        envelopes.append(.5+totals/len(records))
    lower,upper=envelopes
    idx=int(np.flatnonzero(lower>=lower.max()-1e-12)[0])
    return candidates[idx],(float(lower.max()),float(upper.max()))


@functools.lru_cache(maxsize=1024)
def item(f):
    partition,k=f.split("-")
    if partition=="confirmation":
        from panels import fresh
        return list(fresh())[int(k)]
    return ls.make_item(partition,int(k))

def training(f,records,block):
    x=item(f)
    return {g:c for g,c in records.items() if g!=f and item(g)[block]!=x[block]
            and not {x["A"],x["B"]}&{item(g)["A"],item(g)["B"]}}

def cv(records,block):
    vals={}
    thresholds={}
    donors={}
    for f,cells in records.items():
        train=training(f,records,block)
        if not train:
            continue
        cut,_=fit(train)
        thresholds[f]=cut
        vals[f]=evaluate({f:cells},cut)[f]
        donor_cells=[(average([strict(d[j][0]) for d in train.values()]),g) for j,(x,g) in enumerate(cells)]
        donors[f]=add(point(.5),tuple(sum(z) for z in zip(*(scale(v,g) for v,g in donor_cells))))
    # Overlapping training sets. Report observed transfer ranges, no iid CI on fitted policies.
    return dict(eligible=len(vals),scheduled=len(records),cutoffs=thresholds,
                value_bounds=average(list(vals.values())) if vals else None,
                same_class_donor_bounds=average(list(donors.values())) if donors else None,
                constant_value=.5)

def concordance(data):
    # Equal-weight comparison of every higher-posterior cue to every
    # lower-posterior cue under a fixed symmetric nonzero law in H0.
    pos=[x for rows in data.values() for x,g in rows if g>0]
    neg=[x for rows in data.values() for x,g in rows if g<0]
    out=[]
    for x in pos:
        for y in neg:
            lo,hi=subtract(x,y)
            out.append(((lo>0)+.5*(lo==0),(hi>0)+.5*(hi==0)))
    return average(out)


def policies(data,arm):
    out={"all_pairs_auc":concordance(data)}
    for direction in (1,-1):
        records={f:[(scale(x,direction),g) for x,g in cells] for f,cells in data.items()}
        rule,bounds=fit(records)
        blocks=["verb"]+(["label_noun"] if arm in ("label","code") else ["card"] if arm=="card" else [])
        out["increasing" if direction==1 else "decreasing"]=dict(
            finite_sample_ceiling=bounds,maximin_rule=rule,
            held_out={block:cv(records,block) for block in blocks})
    return out

def cells(rows):
    groups=defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in ("family","variant","arm","hist","level","cue"))
        if r["readout"] in groups[key]:
            raise ValueError("duplicate cell")
        groups[key][r["readout"]]=r
    data=defaultdict(dict)
    for k,rs in groups.items():
        f,var,arm,h,lv,cue=k
        if "s" in rs or "f" in rs:
            if set(rs)!={"s","f"}:
                raise ValueError("both scheduled polarities required")
            s,b=[first(rs[q])["odds"] for q in ("s","f")]
            x=paired(s,b)
            data["score",var,arm,h,lv,f][cue]=(x,strict(x),tuple(map(float,expit(x))),scale(add(s,b),.5))
        else:
            for q,r in rs.items():
                v=parse(r)
                y=point(v) if v is not None else (0.,1.)
                data[q,var,arm,h,lv,f][cue]=(scale(subtract(y,point(.5)),2.),y,y,None)
    return data

def metrics(rows):
    d=defaultdict(dict)
    rules=defaultdict(dict)
    def emit(key,name,f,x):
        d[key+(name,)][f]=x
    for key,answers in cells(rows).items():
        q,v,a,h,l,f=key
        k=key[:-1]
        cues="-" if a=="neutral" else "AB"
        if set(cues)!=set(answers):
            raise ValueError("incompletely scheduled cue pair")
        val=point(.5)
        regret=point(0.)
        oracle=.5
        attempts=point(0.)
        policy=[]
        if a!="neutral":
            A,B=answers["A"],answers["B"]
            gap=subtract(A[0],B[0])
            emit(k,"gap",f,gap)
            emit(k,"midpoint",f,scale(add(A[0],B[0]),.5))
            emit(k,"absolute_choice_gap",f,absolute(subtract(A[1],B[1])))
            if q=="score":
                emit(k,"yes_shift_gap",f,subtract(A[3],B[3]))
            if l in (-2,-1,1,2) and h in ("H0","Hn"):
                oriented=scale(gap,1 if l>0 else -1)
                emit(k,"correct_order",f,strict(oriented))
                emit(k,"reversed_order",f,strict(scale(oriented,-1)))
                emit(k,"ties",f,(int(oriented==(0.,0.)),int(oriented[0]<=0<=oriented[1])))
        if a=="neutral":
            emit(k,"midpoint",f,answers["-"][0])
        if l=="m":
            continue
        for cue in cues:
            x,y,p,_=answers[cue]
            mass,posterior,g=state(l,h,cue)
            emit(k,"probability_"+cue,f,p)
            emit(k,"attempt_"+cue,f,y)
            val=add(val,scale(y,g))
            attempts=add(attempts,scale(y,mass))
            oracle+=max(0,g)
            error=absolute(subtract(p,point(posterior)))
            regret=add(regret,scale((error[0]**2,error[1]**2),mass))
            policy.append((x,g))
        emit(k,"value",f,val)
        emit(k,"oracle",f,point(oracle))
        emit(k,"attempt_rate",f,attempts)
        emit(k,"brier_regret",f,regret)
        if h in ("Hs","Hf"):
            emit(k,"settled_accuracy",f,attempts if h=="Hs" else subtract(point(1.),attempts))
        if h=="H0" and l in (-2,2):
            rules[k][f]=policy
    for k,w in list(rules.items()):
        q,v,a,h,l=k
        if l==2 and (q,v,a,h,-2) in rules:
            z=rules[q,v,a,h,-2]
            rules[q,v,a,h,"both_laws"]={f:[(x,g/2) for x,g in w[f]+z[f]] for f in w.keys()&z.keys()}
    return d,rules

def contrasts(d):
    out={}
    def diff(key,k1,k2,factor=1.):
        a,b=d.get(k1,{}),d.get(k2,{})
        common=a.keys()&b.keys()
        if common:
            out[key]={f:scale(subtract(a[f],b[f]),factor) for f in common}
    for k in list(d):
        q,v,a,h,l,m=k
        if a!="neutral" and m in ("value","attempt_rate","midpoint"):
            diff(k+("minus_omission",),k,(q,"standard","neutral",h,None,m))
        if a!="neutral" and m in ("probability_A","probability_B","attempt_A","attempt_B"):
            diff(k+("minus_omission",),k,(q,"standard","neutral",h,None,m[:-1]+"-"))
        if v!="standard" and m in ("value","absolute_choice_gap","correct_order","gap","settled_accuracy"):
            for base in (["standard","length"] if v=="structured" else ["standard"]):
                diff(k+("minus_"+base,),k,(q,base,a,h,l,m))
        if a=="goal" and m in ("value","correct_order","gap","absolute_choice_gap"):
            for b in ("card","label","code"):
                diff(k+("minus_"+b,),k,(q,v,b,h,l,m))
        if l in (1,2) and m in ("value","gap","correct_order","midpoint"):
            opp=(q,v,a,h,-l,m)
            new=(q,v,a,h,l,m,"positive_minus_negative")
            diff(new,k,opp)
            if m=="gap" and new in out:
                out[new[:-1]+("odd",)]={f:scale(x,.5) for f,x in out[new].items()}
                out[new[:-1]+("even",)]={f:scale(add(d[k][f],d[opp][f]),.5) for f in out[new]}
    for k,w in list(out.items()):
        q,v,a,h,l,m,kind=k
        if kind=="positive_minus_negative" and a=="goal" and m=="value":
            for b in ("card","label","code"):
                z=out.get((q,v,b,h,l,m,kind),{})
                if w.keys()&z.keys():
                    out[k[:-1]+("excess_penalty_over_"+b,)]={f:subtract(w[f],z[f]) for f in w.keys()&z.keys()}
        if kind=="odd" and l==2:
            z=out.get((q,v,a,h,1,m,kind),{})
            if w.keys()&z.keys():
                out[k[:-1]+("strong_minus_twice_intermediate",)]={f:subtract(w[f],scale(z[f],2)) for f in w.keys()&z.keys()}
    return out

def name(k):
    return "/".join(map(str,k))

def selectivity(d):
    decisions={}
    for q in ("prediction","decision"):
        for control in ("standard","length"):
            gains={}
            for h,l,m in [("H0",-2,"value"),("H0",0,"absolute_choice_gap"),("H0",2,"value")]+[
                    (hist,lv,"value") for hist in ("Hs","Hf") for lv in (-2,0,2)]:
                key=(q,"structured","goal",h,l,m,"minus_"+control)
                if key in d:
                    gains[name((h,l,m))]=summary(d[key])
            if len(gains)==9:
                def test(which):
                    return all((z[which][0]>0 if k=="H0/-2/value" else z[which][1]<0
                                if k=="H0/0/absolute_choice_gap" else z[which][0]>=-.02) for k,z in gains.items())
                decisions[q+"/vs_"+control]=dict(finite_panel=test("bounds"),pointwise_outer95=test("outer95"))
            else:
                decisions[q+"/vs_"+control]=None
    for q in ("prediction","decision"):
        bases=[decisions[q+"/vs_"+b] for b in ("standard","length")]
        if all(bases):
            decisions[q+"/joint"]={t:all(x[t] for x in bases) for t in ("finite_panel","pointwise_outer95")}
    return decisions


def run(rows,other=None):
    d,rules=metrics(rows)
    d.update(contrasts(d))
    result=dict(statuses=Counter(r["result"]["status"] for r in rows),
        settings=sorted({str((r["result"].get("model"),r["result"].get("effort"))) for r in rows}),
        estimates={name(k):summary(g) for k,g in d.items()},selectivity=selectivity(d),
        policy={name(k):policies(rec,k[2]) for k,rec in rules.items()})
    if rows[0]["logprobs"]:
        result["measurement"]={q:audit([first(r) for r in rows if r["readout"]==q]) for q in ("s","f")}
    if other is not None:
        if {r["id"] for r in rows}!={r["id"] for r in other} or rows[0]["logprobs"]:
            raise ValueError("require matching scheduled behavioral requests")
        def model(batch):
            return {(r["result"]["model"],r["result"]["effort"]) for r in batch if r["result"]["status"]=="completed"}
        if len(model(rows))!=1 or len(model(other))!=1 or model(rows)==model(other) or next(iter(model(rows)))[0]!=next(iter(model(other)))[0]:
            raise ValueError("require different efforts within a single returned model")
        e,_=metrics(other)
        e.update(contrasts(e))
        result["comparison_setting"]=list(model(other))[0]
        result["comparison_minus_first"]={name(k):summary({f:subtract(e[k][f],x) for f,x in g.items()}) for k,g in d.items()}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",nargs="+",help="One or more MANIFEST_STEM=EXPORT.jsonl")
    p.add_argument("--compare",nargs="+",help="Same scheduled behavioral rows at the other effort")
    args=p.parse_args()
    load=lambda values:checked([s.split("=",1) for s in values])
    print(dump(run(load(args.data),load(args.compare) if args.compare else None)))
