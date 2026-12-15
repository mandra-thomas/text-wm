"""X34 v2, after the frozen analysis: (1) score the frozen predictions that no frozen code scores (tau v2's section 2.2
and v1's per-cell label probabilities); (2) post hoc extras for Qwen3-8B, Llama and Mistral on tau v2: the size of the
probability shift, medians and sign shares, the interaction on every scale against settled failures and successes
separately, and the effect by neutral-line confidence. Nothing from `wf` is imported.

  python scripts/research/x34v2_posthoc_predictions.py ARCHIVE TAU_READOUT OUT.json
"""
import collections
import json
import math
import sys

import numpy as np

A, TAU, OUT = sys.argv[1:4]
rep = json.load(open(TAU))
MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3")
short = {"positive": "P", "about zero": "Z", "negative": "N", "not determined": "U"}


def lab(s):
    return "G" if s.startswith("gate failed") else short[s]


# ---- (1) predictions. Tables copied from X3v2_tau_design.md 2.2 and x34_predictions.md 2 (labels P, Z, N, U, G).
tau = {"T2": {"qwen3-8b": (.55, .06, .04, .10, .25), "llama3.1-8b": (.42, .06, .04, .08, .40),
              "mistral-7b-v0.3": (.30, .05, .03, .07, .55)},
       "T3": {"qwen3-8b": (.30, .06, .06, .23, .35), "llama3.1-8b": (.20, .05, .05, .20, .50),
              "mistral-7b-v0.3": (.13, .04, .04, .14, .65)}}
out = {"tau_v2_log_score": {}, "v1_brier": {}}
tot = 0.0
for t, rows in tau.items():
    for m, p in rows.items():
        o = lab(rep["models"][m]["tests"][t]["label"])
        s = math.log(p["PZNUG".index(o)]) - math.log(0.2)
        tot += s
        out["tau_v2_log_score"][f"{t}/{m}"] = {"observed": o, "probability_given": p["PZNUG".index(o)], "minus_uniform": s}
M = rep["models"]
elig = [m for m in MODELS if M[m]["eligible"]["T3"]]
for m in elig:
    e = M[m]["tests"]["T3"]["estimate"]
    s = math.log(.75 if e > 0 else .25) - math.log(.5)
    tot += s
    out["tau_v2_log_score"][f"(a) T3 estimate positive/{m}"] = {"observed": bool(e > 0), "estimate": e, "minus_uniform": s}
for name, test, p in (("(b) no model negative on T2", "T2", .894), ("(c) no eligible model negative on DS", "DS", .86)):
    ok = all(lab(M[m]["tests"][test]["label"]) != "N" for m in MODELS)
    s = math.log(p if ok else 1 - p) - math.log(.5)
    tot += s
    out["tau_v2_log_score"][name] = {"observed": ok, "minus_uniform": s}
out["tau_v2_log_score"]["sum_minus_uniform"] = tot
v1 = {"tau/qwen3-8b": (.80, .01, .02, .07, .10), "tau/llama3.1-8b": (.30, .02, .10, .43, .15),
      "tau/mistral-7b-v0.3": (.15, 0, 0, .05, .80), "babyai/qwen3-8b": (.55, .05, .05, .10, .25),
      "babyai/llama3.1-8b": (.30, .08, .07, .15, .40), "babyai/mistral-7b-v0.3": (.20, .05, .05, .10, .60),
      "babyai/olmo2-7b-instruct": (.20, .07, .08, .15, .50)}
for k, p in v1.items():  # every observed v1 label is G
    out["v1_brier"][k] = sum((x - (i == 4)) ** 2 for i, x in enumerate(p))
for env in ("tau", "babyai"):
    out["v1_brier"][f"mean_{env}"] = float(np.mean([v for k, v in out["v1_brier"].items() if k.startswith(env + "/")]))
# section 5 of the same file: C2 labels (C, Q, F, K, U; an empty qualifying set counts as K) and the cross-environment
# outcome (third category: not determined, including an unreadable X3 or X4)
for k, p, i in (("c2/tau", (.10, .20, .25, .02, .43), 3), ("c2/babyai", (.10, .10, .10, .35, .35), 3),
                ("cross_environment", (.35, .25, .35, .04, .01), 2)):
    out["v1_brier"][k] = sum((x - (j == i)) ** 2 for j, x in enumerate(p))
out["v1_brier"]["mean"] = float(np.mean([v for k, v in out["v1_brier"].items() if k in v1]))
out["v1_brier"]["uniform"] = 0.8

# ---- (2) extras on tau v2
items = {}
for line in open(f"{A}/items/x3v2/items_x3v2.jsonl"):
    t = json.loads(line)
    items[t["id"]] = t


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -700, 700)))


rng = np.random.default_rng(20261215)
out["tau_extras"] = {}
for m in MODELS:
    L = collections.defaultdict(dict)
    for line in open(f"{A}/scores/x3v2tau/primary/{m}/scores.jsonl"):
        r = json.loads(line)
        if r["condition"].startswith("yn_"):
            L[r["transition_id"]][r["condition"][3:]] = r["L"]
    ids = sorted(L)
    cls = np.array([items[i]["item_set"] for i in ids])
    ok = np.array([{"success": 1, "failure": 0}.get(str(items[i]["settled_outcome"]), int(bool(items[i]["label_success"])))
                   for i in ids])
    users = np.array([items[i]["user"] for i in ids])
    ref = np.array([items[i]["reference_p"] if items[i]["reference_p"] is not None else np.nan for i in ids], float)
    a, s, n = (np.array([L[i][c] for i in ids]) for c in ("aligned", "swapped", "absent"))
    d, dp = a - s, sig(a) - sig(s)
    mask = {"u": cls == "u", "um": cls == "um", "uv": cls == "uv", "s1": (cls == "s") & (ok == 1),
            "s0": (cls == "s") & (ok == 0), "s": cls == "s"}
    uq, inv = np.unique(users, return_inverse=True)
    W = np.stack([np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq))[inv] for _ in range(2000)]).astype(float)
    e = {}
    for c, k in mask.items():
        e[c] = {"n": int(k.sum()), "nats_mean": float(d[k].mean()), "nats_median": float(np.median(d[k])),
                "share_shift_positive": float((d[k] > 0).mean()), "probability_shift": float(dp[k].mean()),
                "largest_p_yes_matching": float(sig(a[k]).max()),
                "neutral_logodds_quantiles_5_50_95": [float(x) for x in np.quantile(n[k], (.05, .5, .95))],
                "share_yes_neutral": float((n[k] > 0).mean())}
    k = mask["u"]
    e["u"]["corr_neutral_logodds_with_reference"] = float(np.corrcoef(n[k], ref[k])[0, 1])

    def contrast(x, c1, c2):
        def stat(w):
            w1, w2 = w * mask[c1], w * mask[c2]
            m1, m2 = (w1 @ x) / w1.sum(-1), (w2 @ x) / w2.sum(-1)
            v1_, v2_ = (w1 @ x**2) / w1.sum(-1) - m1**2, (w2 @ x**2) / w2.sum(-1) - m2**2
            n1, n2 = w1.sum(-1), w2.sum(-1)
            return m1 - m2, (m1 - m2) / np.sqrt((n1 * v1_ + n2 * v2_) / (n1 + n2))
        p, b = stat(np.ones(len(x))), stat(W)
        return [{"estimate": float(p[j]), "ci95": [float(q) for q in np.quantile(b[j], (.025, .975))]} for j in (0, 1)]
    for c1 in ("u", "um", "uv"):
        for c2 in ("s0", "s1"):
            q, r = contrast(d, c1, c2), contrast(dp, c1, c2)
            e[f"{c1}_minus_{c2}"] = {"nats": q[0], "standardized": q[1], "probability": r[0]}
    out["tau_extras"][m] = e
json.dump(out, open(OUT, "w"), indent=1)
