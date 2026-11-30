"""Figure 2 of the course report: histogram coordinates (percent of the 4,666 items per 2-nat bin, clipped to [-40, 20])
of the two-candidate score L under the swapped and real task, from the stored headline scores
(rq2_score/shard_*/scoring.jsonl in rq2-headline-inputs.tar.gz). Usage, after unpacking the archive into runs/:
    python scripts/paper_figures/fig2_score_distributions.py runs"""
import json, glob, sys, collections
d = collections.defaultdict(dict)
for f in sorted(glob.glob(sys.argv[1] + "/rq2_score/*/scoring.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r["condition"] in ("aligned", "swapped"):
            d[r["model"]][(r["transition_id"], r["condition"])] = r["L"]
lo, hi, w = -40, 20, 2
for m in ("qwen3-8b-fewshot", "llama3.1-8b-fewshot"):
    ids = sorted({k[0] for k in d[m]}); n = len(ids)
    for cond in ("swapped", "aligned"):
        cnt = [0] * ((hi - lo) // w)
        for i in ids:
            x = min(max(d[m][(i, cond)], lo), hi - 1e-9)
            cnt[int((x - lo) // w)] += 1
        pts = [(lo + k * w, 100 * c / n) for k, c in enumerate(cnt)] + [(hi, 100 * cnt[-1] / n)]
        print(m, cond, n, " ".join("(%d,%.2f)" % p for p in pts))
