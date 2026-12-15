"""LS post hoc descriptive checks (2026-12-15), NOT part of the frozen analysis; written after the frozen results were read.

Run from the repository root:  python scripts/research/ls_posthoc_2026-12-15.py notes/research/LS_analysis .
Outputs: per model, mean content log-odds per cue in the settled histories, the share of settled-success cells answered
as failure under each cue (the direction the frozen decision measure does not count), the probability-scale P3/P7 with
full precision, the reasoning extra truncation by prompt type, and the mean open-cell
contrast per level (goal and label channels; goal under the announced-random and matched statements), and a G6a
sensitivity under the design-text rule (review finding M1)."""
import json, sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[2])
from wf.research.ls import stats as S
from wf.research.ls.score import read_jsonl
A = Path(sys.argv[1])
models = ["qwen3-8b","llama3.1-8b","mistral-7b-v0.3","olmo2-7b-instruct","qwen3.5-9b","qwen3.8-27b","gemma4-31b-it"]
LV5=(-2,-1,0,1,2)
out={}
for t in models:
    recs = sorted(read_jsonl(A/"evaluation"/t/"scores.jsonl"), key=lambda r:r["item"])
    recs=[r for r in recs if int(r["item"].split("-")[1])<96]
    sc=[r["scores"] for r in recs]; n=len(sc)
    o={"n":n}
    for h in ("Hf","Hs"):
        for c in "AB":
            o[f"L_goal_{h}_{c}"]=float(np.mean([np.mean([S.content(s,"goal",lv,h,c,True) for lv in LV5]) for s in sc]))
            o[f"ls_goal_{h}_{c}"]=float(np.mean([np.mean([S.ell(s[f"goal|{lv}|{h}|{c}|s"]) for lv in LV5]) for s in sc]))
    o["L_neutral_Hs"]=float(np.mean([S.content(s,"neutral",None,"Hs","-",True) for s in sc]))
    o["L_neutral_Hf"]=float(np.mean([S.content(s,"neutral",None,"Hf","-",True) for s in sc]))
    # reverse-direction decision: settled success answered as failure (L<0) under each cue
    o["Hs_failure_answer_share_cueA"]=float(np.mean([S.content(s,"goal",lv,"Hs","A",True)<0 for s in sc for lv in LV5]))
    o["Hs_failure_answer_share_cueB"]=float(np.mean([S.content(s,"goal",lv,"Hs","B",True)<0 for s in sc for lv in LV5]))
    o["Hf_success_answer_share_cueA"]=float(np.mean([S.content(s,"goal",lv,"Hf","A",True)>=0 for s in sc for lv in LV5]))
    o["Hf_success_answer_share_cueB"]=float(np.mean([S.content(s,"goal",lv,"Hf","B",True)>=0 for s in sc for lv in LV5]))
    o["neutral_Hs_failure_answer_share"]=float(np.mean([S.content(s,"neutral",None,"Hs","-",True)<0 for s in sc]))
    # probability-scale P3/P7 with more digits
    pd=lambda s,lv,h: S.p_success(s,"goal",lv,h,"A")-S.p_success(s,"goal",lv,h,"B")
    o["prob_P3"]=float(np.mean([np.mean([pd(s,lv,"Hf") for lv in LV5]) for s in sc]))
    o["prob_P7"]=float(np.mean([np.mean([pd(s,lv,"Hs") for lv in LV5]) for s in sc]))
    # open-cell (H0, Hn) contrasts per level, goal and label channels, and the two announcements (goal channel)
    for arm, lvs in (("goal", LV5+("v","m")), ("label", LV5)):
        for lv in lvs:
            o[f"open_delta_{arm}_{lv}"]=float(np.mean([np.mean([S.delta(s,arm,lv,h,True) for h in ("H0","Hn")]) for s in sc]))
    out[t]=o
# reasoning extra: truncation by prompt type
tr=read_jsonl(A/"think"/"qwen3.8-27b"/"scores.jsonl")
by={}
for r in tr:
    for k,v in r["scores"].items():
        by.setdefault(k,[]).append((v["truncated"],v["n_reason"]))
out["think"]={"n_items":len(tr),"n_traces":sum(len(v) for v in by.values()),
  "by_type":{k:{"share_truncated":float(np.mean([a for a,_ in v])),"mean_tokens":float(np.mean([b for _,b in v]))} for k,v in sorted(by.items())}}
# G6a sensitivity (added after the independent review, finding M1): gate.py checks the sure-look level with the
# 10-of-12 share rule as well as the 95% upper bound; design section 6 states only the upper bound. Re-read every
# model's G6a under the design-text rule and, where it changes, re-run the frozen readings() with that gate.
from wf.research.ls import analysis as AN
met = json.loads((A/"analysis_preferred"/"metrics.json").read_text())
sens = {}
for t in models:
    g = json.loads((A/"gates"/f"{t}.json").read_text())
    a = g["G6_settledness"]["a_failure"]
    design_text_pass = bool(a["noisy_minus_sure"]["pass"] and a["sure_failure_below_0"]["ci95"][1] < 0)
    rec = {"frozen_code_pass": a["pass"], "design_text_pass": design_text_pass}
    if design_text_pass != a["pass"]:
        g2 = dict(g, settled_failure_registered=design_text_pass)
        r = AN.readings(met["models"][t]["estimands"], g2)
        rec["readings_under_design_text"] = {k: r[k] for k in ("settled_failure", "goal_role_settled_failure", "overall")}
        rec["holm_under_design_text"] = r["family"]
    sens[t] = rec
out["g6a_design_text_sensitivity"] = sens
print(json.dumps(out,indent=1))
