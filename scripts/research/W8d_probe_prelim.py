"""W8d design input (descriptive, run once on 2026-12-12 before the design; not part of any test). Reads B7Bt's 7B and
B2's 1B stored probe scores (LR9, seeds 3 to 8, arms P and PR, `int` probes) and prints, for uncertain and settled
probes, p(aligned), p(neutral), their difference, the share predicted at least 0.5 with the line whose exact value is below
0.5, and the share whose decision at 0.5 differs between the lines. Run on ICE as `python3 - < W8d_probe_prelim.py`."""
import json, math, statistics as st
P = {}
for l in open("/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl"):
    r = json.loads(l)
    if r["gen"] == "LR9" and r["set"] == "int":
        P[r["probe_id"]] = r
def load(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if r["probe_id"] in P and r.get("tag_mode") == "none":
            out[(r["probe_id"], r["role"])] = 1/(1+math.exp(-(r["logp_succ"]-r["logp_fail"])))
    return out
roots = {"7B": "/storage/ice1/2/1/gmat3/research/B7Bt/runs/OLMo-2-1124-7B/LR9",
         "1B": "/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9"}
for size, root in roots.items():
    for arm in ["P", "PR"]:
        rows = []
        for seed in range(3, 9):
            s = load(f"{root}/{arm}/seed{seed}/scores_final.jsonl")
            for strat in ["uncertain", "settled"]:
                ids = [i for i, r in P.items() if (r["stratum"] == "settled") == (strat == "settled")]
                ds, cross_a, cross_n, flip, pa, pn = [], 0, 0, 0, [], []
                for i in ids:
                    a, n = s[(i, "aligned")], s[(i, "neutral")]
                    ref = P[i]["cues"]["aligned"]["ref"]["int"]
                    pa.append(a); pn.append(n); ds.append(a - n)
                    cross_a += (a >= 0.5 and ref < 0.5); cross_n += (n >= 0.5 and ref < 0.5)
                    flip += (a >= 0.5) != (n >= 0.5)
                rows.append((seed, strat, len(ids), st.mean(pa), st.mean(pn), st.mean(ds), cross_a/len(ids), cross_n/len(ids), flip/len(ids)))
        for strat in ["uncertain", "settled"]:
            R = [r for r in rows if r[1] == strat]
            print(size, arm, strat, "n", R[0][2], "| p_al %.3f p_neu %.3f shift %.3f | wrongly>=.5 al %.3f neu %.3f | flip al-vs-neu %.3f" % tuple(st.mean(r[k] for r in R) for k in range(3, 9)),
                  "| per-seed shift", [round(r[5], 3) for r in R], "flip", [round(r[8], 3) for r in R])


# ---- per-kind version (methodological review M3), run the same way ----
PER_KIND = r"""
import json, math, statistics as st
P = {}
for l in open("/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl"):
    r = json.loads(l)
    if r["gen"] == "LR9" and r["set"] == "int":
        P[r["probe_id"]] = r
def kind(r):
    return ("settled:" + str(r.get("settle_type"))) if r["stratum"] == "settled" else ("uncertain:" + r["stratum"])
roots = {"7B": "/storage/ice1/2/1/gmat3/research/B7Bt/runs/OLMo-2-1124-7B/LR9",
         "1B": "/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9"}
kinds = sorted({kind(r) for r in P.values()})
for arm in ["P", "PR"]:
    for size, root in roots.items():
        acc = {k: [] for k in kinds}
        for seed in range(3, 9):
            s = {}
            for l in open(f"{root}/{arm}/seed{seed}/scores_final.jsonl"):
                r = json.loads(l)
                if r["probe_id"] in P and r.get("tag_mode") == "none":
                    s[(r["probe_id"], r["role"])] = 1/(1+math.exp(-r["L_full"]))
            for k in kinds:
                ids = [i for i, r in P.items() if kind(r) == k]
                acc[k].append((st.mean(s[(i,"aligned")]-s[(i,"neutral")] for i in ids),
                               st.mean((s[(i,"aligned")]>=.5) != (s[(i,"neutral")]>=.5) for i in ids),
                               st.mean((s[(i,"aligned")]>=.5 and P[i]["cues"]["aligned"]["ref"]["int"]<.5) for i in ids), len(ids)))
        for k in kinds:
            a = acc[k]
            print(arm, size, k, "n", a[0][3], "shift %.3f flip %.3f wrongcross %.3f" % tuple(st.mean(x[j] for x in a) for j in range(3)))
"""
import sys  # noqa: E402
if "--per-kind" in sys.argv:          # run as: python3 - --per-kind < W8d_probe_prelim.py
    exec(PER_KIND)
