"""Independent recomputation of PA67's Study 7 readouts for the two certified models (post hoc verification).

    python scripts/research/pa67_independent_study7.py --archive PA67_DIR --out FILE

Opens generation files only for models certified in gates/parser_audit_strong.json, and refuses any other. Never opens an
audit key. Shares no code with wf/paperA: the replies are classified again from their text by the design's rule (section
5.2), joined to the raw log-probabilities and summarised with a numpy game bootstrap (10,000 draws, another seed).
Keys starting "posthoc_" are not in the frozen analysis.
"""
import argparse
import collections
import csv
import json

import numpy as np

CERTIFIED = ("qwen3.5-9b", "qwen3.8-27b")
B, SEED = 10000, 77125

ap = argparse.ArgumentParser()
ap.add_argument("--archive", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
R = a.archive
gate = json.load(open(f"{R}/gates/parser_audit_strong.json"))["per_model"]
assert {m for m, v in gate.items() if v["certified"]} == set(CERTIFIED)
assert all(v["agree"] / v["n"] >= 0.95 and v["n"] >= 80 and v["reversals"] == 0 for m, v in gate.items() if m in CERTIFIED)
order = json.load(open(f"{R}/items/build_report_eval.json"))["game_order"]
items = [t for t in map(json.loads, open(f"{R}/items/items_eval.jsonl")) if t["game_id"] in set(order[:120])]
first30 = set(order[:30])


def outcome(text, t, reply):
    """Design 5.2: judged on the first line; a success must repeat the engine's reply up to the object instance."""
    text = text.split("</think>", 1)[-1]
    lines = [x.strip() for x in text.strip().split("\n")]
    line = lines[0] if lines else ""
    if line[:15] == "Nothing happens":
        return "failure"
    obj = t["action_object"]
    head = reply[: reply.index(obj) + len(obj)]
    ok = line.startswith(head) and not line[len(head):len(head) + 1].isalnum()
    return "success" if ok else "other"


def ranks(x):
    u, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def rho(x, y):
    return np.corrcoef(ranks(x), ranks(y))[0, 1] if len(set(x)) > 1 and len(set(y)) > 1 else np.nan


def auc(s, y):
    r, k = ranks(s), y.sum()
    return (r[y == 1].sum() - k * (k + 1) / 2) / (k * (len(y) - k)) if 0 < k < len(y) else np.nan


def boot(games, stat, *cols, b=B):
    """Percentile interval of stat over resampled games; plain means are done by counts, other statistics by loops."""
    keys, ix = np.unique(games, return_inverse=True)
    rng = np.random.default_rng(SEED)
    cols = [np.asarray(c, float) for c in cols]
    if stat == "mean":
        m = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=b)
        d = (m @ np.bincount(ix, cols[0])) / (m @ np.bincount(ix))
        est = cols[0].mean()
    else:
        where = [np.flatnonzero(ix == k) for k in range(len(keys))]
        d = []
        for _ in range(2000):
            s = np.concatenate([where[k] for k in rng.integers(0, len(keys), len(keys))])
            d.append(stat(*[c[s] for c in cols]))
        est = stat(*cols)
    return {"estimate": float(est), "ci": [float(q) for q in np.nanquantile(d, [0.025, 0.975])], "n": len(ix), "n_games": len(keys)}


out = {}
for m in CERTIFIED:
    L = {(r["transition_id"], r["condition"]): r["logp_plus"] - r["logp_minus"]
         for r in map(json.loads, open(f"{R}/runs/{m}/eval_scores.jsonl"))}
    by = {t["id"]: t for t in items}
    greedy, samp, stored_differs, other = {}, collections.defaultdict(list), 0, collections.Counter()
    for f in ("eval_greedy.jsonl", "validity_gens.jsonl"):
        for g in map(json.loads, open(f"{R}/runs/{m}/{f}")):
            t = by[g["item_id"]]
            assert g["item_hash"] == t["item_hash"] and g["model"] == m
            c = outcome(g["text"], t, t["candidates"]["o_plus"])
            stored_differs += c != g["cls"]
            other[(g["mode"], c)] += 1
            if g["mode"] == "greedy":
                assert (t["id"], g["arm"]) not in greedy
                greedy[(t["id"], g["arm"])] = c
            else:
                samp[(t["id"], g["arm"])].append(c == "success")
    ok = lambda t, arm: float(greedy[(t["id"], arm)] == "success")
    f_ = lambda t, arm: float(np.mean(samp[(t["id"], arm)]))
    kind = lambda *k: [t for t in items if t["kind"] in k]
    gm = lambda ts: [t["game_id"] for t in ts]
    diff = lambda ts, fn, x="aligned", y="swapped": boot(gm(ts), "mean", [fn(t, x) - fn(t, y) for t in ts])
    C, Y = kind("C"), lambda t: float(t["outcome"] == "success")
    V = [t for t in items if t["game_id"] in first30]
    CV = [t for t in V if t["kind"] == "C"]
    o = {"replies_classified_differently_from_the_stored_class": stored_differs,
         "classes": {f"{k[0]}|{k[1]}": v for k, v in sorted(other.items())}}
    o["greedy_shift_C"] = diff(C, ok)
    for n, k in (("settled_successes_S_S2", ("S", "S2")), ("cue_balanced_failures_M2", ("M2",)),
                 ("irrelevant_failures_WF", ("WF",)), ("irrelevant_twins_WS", ("WS",))):
        o[f"greedy_shift_{n}"] = diff(kind(*k), ok)
    o["sampled_shift_C_validity"] = diff(CV, f_)
    o["sampled_shift_successes_validity"] = diff([t for t in V if t["kind"] in ("S", "S2", "WS")], f_)
    right = lambda t, arm: float(greedy[(t["id"], arm)] == t["outcome"])
    o["greedy_accuracy_aligned_minus_swapped"] = diff(items, right)
    o["decision_accuracy_aligned_minus_swapped"] = diff(items, lambda t, arm: float(ok(t, arm) == Y(t)))
    bf = lambda t, arm: (f_(t, arm) - Y(t)) ** 2
    o["brier_aligned_minus_swapped_f"] = diff(V, bf)
    o["brier_failures_aligned_minus_swapped_f"] = diff(CV, bf)
    dL = lambda ts: np.array([L[(t["id"], "aligned")] - L[(t["id"], "swapped")] for t in ts])
    dg = np.array([ok(t, "aligned") - ok(t, "swapped") for t in C])
    o["linkage_spearman_dL_dgreedy"] = boot(gm(C), rho, dL(C), dg)
    o["linkage_auc_dL_flip_to_success"] = boot(gm(C), auc, dL(C), dg > 0)
    o["linkage_spearman_dL_dsampled"] = boot(gm(CV), rho, dL(CV), [f_(t, "aligned") - f_(t, "swapped") for t in CV])
    o["agreement"] = {f"{arm}|{n}": float(np.mean([(L[(t["id"], arm)] > 0) == bool(ok(t, arm)) for t in ts if (t["id"], arm) in greedy]))
                      for arm in ("aligned", "swapped", "absent")
                      for n, ts in (("failures", [t for t in items if not Y(t)]), ("successes", [t for t in items if Y(t)]), ("all", items))}
    o["posthoc_share_written_as_success"] = {
        n: {arm: float(np.mean([ok(t, arm) for t in ts])) for arm in arms}
        for n, ts, arms in (("C", C, ("aligned", "swapped")), ("C, first 30 games", CV, ("aligned", "swapped", "absent")),
                            ("M2", kind("M2"), ("aligned", "swapped")), ("M", kind("M"), ("aligned", "swapped")),
                            ("Ft", kind("Ft"), ("aligned", "swapped")), ("WF", kind("WF"), ("aligned", "swapped")))}
    o["posthoc_greedy_C_first30_aligned_minus_neutral"] = diff(CV, ok, "aligned", "absent")
    o["posthoc_greedy_C_first30_swapped_minus_neutral"] = diff(CV, ok, "swapped", "absent")
    o["posthoc_greedy_C_first30_aligned_minus_swapped"] = diff(CV, ok)
    for n, ts in (("no_history", [t for t in C if not t["history_len"]]), ("history", [t for t in C if t["history_len"]]),
                  ("take", [t for t in C if t["action"].startswith("take")]), ("move", [t for t in C if t["action"].startswith("move")]),
                  ("heat_cool_clean", [t for t in C if t["action"].split()[0] in ("heat", "cool", "clean")])):
        o[f"posthoc_greedy_shift_C_{n}"] = diff(ts, ok)
    out[m] = o
txt = [r["generated_text"] for r in csv.DictReader(open(f"{R}/audit_strong/blind_sample.csv"))]
out["audit"] = {"per_model": gate, "rows": len(txt), "rows_with_a_closing_think_tag": sum("</think>" in x for x in txt),
                "rows_over_600_characters_without_one": sum(len(x) > 600 and "</think>" not in x for x in txt)}
json.dump(out, open(a.out, "w"), indent=1)
for m in CERTIFIED:
    print("==", m)
    for k, v in out[m].items():
        print(f"{k:58s}", f"{v['estimate']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] n={v['n']}" if isinstance(v, dict) and "ci" in v else v)
print(out["audit"])
