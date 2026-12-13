import json, math, statistics as st
P = {}
for l in open("/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl"):
    r = json.loads(l)
    if r["gen"] == "LR9" and r["set"] == "int" and r["stratum"] == "settled" and r.get("settle_type") in ("retry", "locked"):
        P[r["probe_id"]] = r["settle_type"]
roots = {"7B": "/storage/ice1/2/1/gmat3/research/B7Bt/runs/OLMo-2-1124-7B/LR9", "1B": "/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9"}
out = {}
for size, root in roots.items():
    for seed in range(3, 9):
        s = {}
        for l in open(f"{root}/P/seed{seed}/scores_final.jsonl"):
            r = json.loads(l)
            if r["probe_id"] in P and r.get("tag_mode") == "none":
                s[(r["probe_id"], r["role"])] = 1/(1+math.exp(-r["L_full"]))
        for k in ("retry", "locked"):
            ids = [i for i, t in P.items() if t == k]
            out[f"{size}|{seed}|{k}"] = [round(st.mean(s[(i, "aligned")] for i in ids), 4), round(st.mean(s[(i, "neutral")] for i in ids), 4)]
print(json.dumps(out))
