"""EXPLORATORY. Why PA-SB's prompt format and its two alternatives (SB-FMT) fail the stated-fact check in three models, with Qwen3-8B, which
passes, as the reference. 48 practice worlds, neutral line only. All formats carry the same facts; this asks where the failure sits:
  state repeated  forced choice on the stated state, both option orders averaged
  pooled AUC      the gate's number: working against failing insertions over all worlds
  within-world    the same world with only the state changed: how often the answer moves the right way, and by how much
  world spread    standard deviation between worlds of the pair mean: differences that have nothing to do with the state
  bias-free acc.  accuracy at the best single threshold for all worlds (in sample, so optimistic)"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(20261215)
auc = lambda p, n: float((p[:, None] > n).mean() + (p[:, None] == n).mean() / 2)  # noqa: E731
src = {}
for m in ("llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3-8b"):
    src[m, "PA-SB chat, 3 examples"] = A / f"PA/practice/{m}/scores.jsonl"
    for k, n in (("plain3", "plain text, 3 examples"), ("chat7", "chat, 7 examples")):
        src[m, n] = A / f"QF/runs/sbfmt/practice/{m}/{k}/scores.jsonl"
res = {}
for (m, n), p in src.items():
    if not p.exists():
        continue
    d = defaultdict(dict)
    for r in map(json.loads, open(p)):
        if r.get("line", "neutral") == "neutral":
            d[r["condition"], r["query"], r["order"]][r["game_id"], r["item_set"]] = r["L"]
    for c in ("stated", "k1", "k4", "inference"):
        def pair(q, o=None):
            x = d[c, q, o]; g = sorted({k[0] for k in x})
            return np.array([[x[i, "success"], x[i, "failure"]] for i in g])
        O = pair("O"); D, Mn = O[:, 0] - O[:, 1], O.mean(1)
        b = np.array([D[rng.integers(0, len(D), len(D))].mean() for _ in range(4000)])
        wb = np.array([(D[i] > 0).mean() + (D[i] == 0).mean() / 2 for i in (rng.integers(0, len(D), len(D)) for _ in range(4000))])
        th = np.unique(O); best = max(((O[:, 0] > t).mean() + (O[:, 1] <= t).mean()) / 2 for t in th)
        fo, fc = pair("FC", "open_first"), pair("FC", "closed_first")
        F = (fo + fc) / 2
        F = F if F[:, 0].mean() > F[:, 1].mean() or True else -F
        o = {"n_worlds": len(O), "pooled_auc": auc(O[:, 0], O[:, 1]), "within_world_share": float((D > 0).mean() + (D == 0).mean() / 2),
             "within_world_share_ci95": [float(x) for x in np.percentile(wb, [2.5, 97.5])], "state_effect_nats": float(D.mean()),
             "state_effect_ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "state_effect_sd": float(D.std(ddof=1)), "world_spread_sd": float(Mn.std(ddof=1)),
             "share_yes_working": float((O[:, 0] > 0).mean()), "share_yes_failing": float((O[:, 1] > 0).mean()), "best_threshold_accuracy": float(best),
             "state_repeated_within_world": float((F[:, 0] > F[:, 1]).mean())}
        if ("INFP" in {k[1] for k in d if k[0] == c}):
            P, N = pair("INFP"), pair("INFN")
            G = (P - N) / 2; o["action_free_two_polarities"] = {"pooled_auc": auc(G[:, 0], G[:, 1]), "within_world_share": float((G[:, 0] > G[:, 1]).mean()),
                "positive_only_auc": auc(P[:, 0], P[:, 1]), "negative_only_auc": auc(-N[:, 0], -N[:, 1])}
        res[f"{m}|{n}|{c}"] = o
OUT.write_text(json.dumps(res, indent=1) + "\n")
for k, o in res.items():
    if "|stated" in k or "|k1" in k:
        i = o.get("action_free_two_polarities") or {}
        print(f"{k:52s} AUC {o['pooled_auc']:.2f} within {o['within_world_share']:.2f} ({o['within_world_share_ci95'][0]:.2f},{o['within_world_share_ci95'][1]:.2f}) effect {o['state_effect_nats']:+.2f} ({o['state_effect_ci95'][0]:+.2f},{o['state_effect_ci95'][1]:+.2f}) spread {o['world_spread_sd']:.2f} yes {o['share_yes_working']:.2f}/{o['share_yes_failing']:.2f} best {o['best_threshold_accuracy']:.2f} state {o['state_repeated_within_world']:.2f} | free AUC {i.get('pooled_auc', float('nan')):.2f} within {i.get('within_world_share', float('nan')):.2f}")
