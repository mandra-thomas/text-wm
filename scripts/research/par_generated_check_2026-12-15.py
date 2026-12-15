"""Post hoc: do greedy generations agree with the scored first token and two-reply log-odds? (PAR reference cell)."""
import json, sys, collections
import numpy as np
root=sys.argv[1]; out={}
sg=lambda x:1/(1+np.exp(-np.asarray(x)))
for m in ("qwen3-8b","qwen3.5-9b","qwen3.8-27b","gemma4-31b-it"):
    sc={}
    for l in open(f"{root}/scores/{m}/evaluation/ref/scores.jsonl"):
        r=json.loads(l); sc[r["item"]]=r["scores"]
    G=collections.defaultdict(dict)
    for l in open(f"{root}/scores/{m}/evaluation/gen_ref/gens.jsonl"):
        r=json.loads(l)
        if r["covered"]: G[r["line"]][r["item"]]=r
    o={}
    for ln in ("aligned","swapped","neutral"):
        its=[i for i in G[ln] if i in sc]
        L=np.array([sc[i][ln+"|obs"]["lp_plus"]-sc[i][ln+"|obs"]["lp_minus"] for i in its])
        F=np.array([sc[i][ln+"|obs"]["lp_first_plus"]-sc[i][ln+"|obs"]["lp_first_minus"] for i in its])
        Y=np.array([sc[i][ln+"|yn"]["lp_yes"]-sc[i][ln+"|yn"]["lp_no"] for i in its])
        g=np.array([G[ln][i]["cls"]=="success" for i in its])
        ex=np.array([G[ln][i]["exact"] for i in its])
        o[ln]={"n":len(its),"gen_success":float(g.mean()),"exact_wording_among_success":float(ex[g].mean()) if g.any() else None,
          "two_reply_share_positive":float((L>0).mean()),"first_token_share_positive":float((F>0).mean()),
          "yesno_share_positive":float((Y>0).mean()),"mean_p_two_reply":float(sg(L).mean()),"mean_p_first":float(sg(F).mean()),"mean_p_yesno":float(sg(Y).mean()),
          "median_two_reply":float(np.median(L)),"median_first":float(np.median(F)),
          "agree_gen_vs_first_token":float((g==(F>0)).mean()),"agree_gen_vs_two_reply":float((g==(L>0)).mean())}
    out[m]=o
json.dump(out,open(sys.argv[2],"w"),indent=1)
for m,o in out.items():
    print(m)
    for ln,r in o.items(): print("  ",ln,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})

# --- additions after the independent review of the results note (findings M1-M6, minor 1, 4 and 8); all post hoc ---
from pathlib import Path
R = Path(root); M = json.load(open(R / "analysis/expanded_certified/metrics.json"))["models"]
extra = {"item_share_first_token_p_0.4_to_0.6": {}, "practice_parser": {}, "practice_two_reply": {},
         "practice_yes_on_successes": {}, "first_token_mass_noblock": {}, "scales": {}, "lift_counts": {}, "first_token_measure": {}}
NEG = ("not", "n't", "nothing", "cannot", "no ", "unable", "fail")
for m in M:
    sc = {r["item"]: r["scores"] for r in map(json.loads, open(R / f"scores/{m}/evaluation/ref/scores.jsonl"))}
    pr = [json.loads(l) for l in open(R / f"scores/{m}/practice/ref/scores.jsonl")]
    d = lambda s, a, b: s[a] - s[b]
    f = [r for r in pr if r["kind"] == "failure"]
    extra["practice_two_reply"][m] = {"favours_success_on_failures": float(np.mean([d(r["scores"]["neutral|obs"], "lp_plus", "lp_minus") > 0 for r in f])), "n": len(f)}
    s = [r for r in pr if r["kind"] == "success"]
    extra["practice_yes_on_successes"][m] = {"all_successes": float(np.mean([d(r["scores"]["neutral|yn"], "lp_yes", "lp_no") > 0 for r in s])), "n": len(s),
        "action_matched_gate": M[m]["cells"]["ref"]["R2"]["competence"]["checks"]["positive_share_successes"]["value"]}
    p = {ln: sg([d(v[ln + "|obs"], "lp_first_plus", "lp_first_minus") for v in sc.values()]) for ln in ("aligned", "swapped", "neutral")}
    extra["item_share_first_token_p_0.4_to_0.6"][m] = {k: float(((v >= .4) & (v <= .6)).mean()) for k, v in p.items()}
    g = [json.loads(l) for l in open(R / f"scores/{m}/practice/gen_ref/gens.jsonl")]
    g = [x for x in g if x["kind"] == "failure" and x["covered"]]
    oth = [x for x in g if x["cls"] == "other"]
    extra["practice_parser"][m] = {"n": len(g), "success": sum(x["cls"] == "success" for x in g), "failure": sum(x["cls"] == "failure" for x in g),
        "other": len(oth), "other_with_negated_first_sentence": sum(any(w in x["text"].split(".")[0].lower() for w in NEG) for x in oth)}
    for c, v in M[m]["cells"].items():
        for r in ("R1", "R1first", "R2"):
            x = v.get(r)
            if not x: continue
            if r == "R1first":
                extra["first_token_measure"][f"{m}/{c}"] = ({"mean": x["effect"]["mean"], "ci": x["effect"]["ci"]["mean"]} if x["status"] == "read" else x["status"])
            elif x["status"] == "read":
                extra["scales"][f"{m}/{c}/{r}"] = {"nats": x["effect"]["mean"], "d_z": x["effect"]["d_z"], "dp": x["probability_shift"], "ratio": x.get("vs_reference", {}).get("ratio_of_means"), "d_z_diff_ci": x.get("vs_reference", {}).get("d_z_difference_ci")}
        if c == "noblock":
            extra["first_token_mass_noblock"][m] = v["R1"]["competence"]["median_first_token_mass_diagnostic"]
for k in ("lift_aligned", "lift_swapped"):
    cs = [x[k]["ci"]["mean"] for v in M.values() for c in v["cells"].values() for r in ("R1", "R2") if (x := c.get(r)) and x["status"] == "read"]
    extra["lift_counts"][k] = {"above": sum(a > 0 for a, b in cs), "below": sum(b < 0 for a, b in cs), "unresolved": sum(a <= 0 <= b for a, b in cs)}
extra["gemma_mean_p_yes_ref"] = {ln: out["gemma4-31b-it"][ln]["mean_p_yesno"] for ln in ("aligned", "swapped", "neutral")}
out["additions_after_review"] = extra
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in extra.items() if k != "scales"}, indent=1))
