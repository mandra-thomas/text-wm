"""Post hoc: recompute the inference-rule sensitivity of PA-SB without the key collision in analysis.stats
(the per-condition loop for c in ("stated","inference") overwrites goal_registered|inference|{fail,succ} and
goal_unregistered|inference|{fail,succ} written by registration_stats for the inference RULE).
Same Data, eligibility, seed and world draws as the frozen analysis; only registration_stats is bootstrapped.
Check: the pair-rule values must match metrics.json exactly."""
import json, sys
import numpy as np
from wf.research import x1
from wf.research.sb import analysis as A

root, metrics_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
M = json.load(open(metrics_path))
sha = open(f"{root}/items/items_eval.sha256").read().strip()
items = x1.load_items(f"{root}/items/items_eval.jsonl", sha)
res = {}
for m in ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b"):
    rows = x1._read_jsonl(__import__("pathlib").Path(f"{root}/eval/{m}/scores.jsonl"))
    D = A.Data(items, rows)
    D.elig = A.eligibility(D)
    kmask = np.isin(D.cond, [c for c, _ in A.KS])
    O_al, O_sw = D.get("O|aligned"), D.get("O|swapped")
    g, gp = O_al - O_sw, A.sigmoid(O_al) - A.sigmoid(O_sw)
    f = lambda wt: A.registration_stats(D, wt, g, gp, kmask)
    est = f(np.ones(len(D.items)))
    rng = np.random.default_rng(A.SEED)
    nw = len(D.worlds)
    reps = {k: [] for k in est}
    for _ in range(A.B):
        cnt = np.bincount(rng.integers(0, nw, nw), minlength=nw)
        s = f(cnt[D.w].astype(float))
        for k in est:
            reps[k].append(s.get(k, float("nan")))
    reps = {k: np.array(v, float) for k, v in reps.items()}
    # reproduction check against the frozen metrics (pair rule keys are not affected by the collision)
    E = M["models"][m]["estimates"]
    chk = {}
    for k in ("goal_registered|pair|fail", "goal_unregistered|pair|fail", "goal_ratio|pair|fail",
              "goal_registered|pair|succ", "goal_reg_minus_unreg|pair|fail", "goal_ratio|inference|fail",
              "goal_reg_minus_unreg|inference|fail"):
        mine = [est[k]] + A.interval(reps[k])
        theirs = [E[k]["est"]] + E[k]["ci95"]
        chk[k] = {"recomputed": mine, "metrics_json": theirs,
                  "max_abs_diff": float(np.nanmax(np.abs(np.array(mine) - np.array(theirs))))}
    sens = A.sensitivities(est, reps, D.elig)
    res[m] = {"reproduction_check": chk,
              "inference_rule": {t: sens[t] for t in ("inference|fail", "inference|succ")},
              "inference_rule_registered_effect": {t: {"est": est.get(f"goal_registered|{t}"),
                                                       "ci95": A.interval(reps[f"goal_registered|{t}"]),
                                                       "p_one_sided": A.p_one_sided(reps[f"goal_registered|{t}"], "pos")}
                                                   for t in ("inference|fail", "inference|succ")},
              "inference_rule_unregistered_effect": {t: {"est": est.get(f"goal_unregistered|{t}"),
                                                         "ci90": A.interval(reps[f"goal_unregistered|{t}"], 0.90)}
                                                     for t in ("inference|fail", "inference|succ")}}
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
