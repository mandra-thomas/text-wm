"""Independent recomputation of PA67's Study 6 quantities from the raw score files (post hoc verification).

Shares no code with wf/paperA/analysis.py, wf/paperA/composition.py or wf/analysis/stats.py: own joins, log-odds taken
from the two stored log-probabilities, own cell definition from each item's fields, RQ2's cell table counted again from
the public RQ2 archive, numpy game bootstrap (10,000 draws) and game sign flips (20,000), another seed.
It opens eval_scores.jsonl and the items only, never a generation file or the audit key.

    python scripts/research/pa67_independent_recompute.py --archive PA67_DIR --rq2-tar repro/rq2-headline-inputs.tar.gz --out FILE

Keys starting "posthoc_" are not in the frozen analysis.
"""
import argparse
import collections
import json
import re
import tarfile

import numpy as np

MODELS = ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"]
NOOP = "Nothing happens."
B, NPERM, SEED = 10000, 20000, 77123


def cell(hl, action, reason):
    v = action.split()[0]
    v = "transform" if v in ("heat", "cool", "clean") else v
    b = "0" if hl == 0 else "1-3" if hl < 4 else "4-7" if hl < 8 else "8+"
    return (b, v, reason)


def rq2_table(tar):
    """Primary failures of RQ2, counted from the public archive with the preregistration's filters."""
    n = collections.Counter()
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            if re.search(r"rq12_transitions_s[0-2]/transitions\.jsonl$", m.name):
                for ln in tf.extractfile(m):
                    n["rows"] += 1
                    t = json.loads(ln)
                    yield t
    return


def verify_items(items):
    """Checks of the item file itself that the estimand relies on."""
    bad = collections.Counter()
    why = collections.Counter()
    for t in items:
        word = lambda w, s: re.search(rf"\b{re.escape(w)}\b", s) is not None
        x, z = t["goal_object"], t["swapped_goal_object"]
        obj = t["action_object"].rsplit(" ", 1)[0]
        bad["aligned line lacks goal object"] += not word(x, t["task_line"])
        bad["swapped line lacks swap object"] += not word(z, t["swapped_task_line"])
        bad["swapped line names goal object"] += word(x, t["swapped_task_line"])
        bad["lines differ beyond the object"] += t["task_line"].replace(x, "#") != t["swapped_task_line"].replace(z, "#")
        bad["action object not the goal object (role X)"] += t["role"] == "X" and obj != x
        bad["irrelevant action object named by a line"] += t["role"] == "W" and (word(obj, t["task_line"]) or word(obj, t["swapped_task_line"]))
        bad["outcome and engine reply disagree"] += (t["true_obs"] == NOOP) != (t["outcome"] == "failure")
        acted = [a for a in t["prefix_actions"] if not a.startswith(("go to", "open", "close", "inventory", "look"))]
        bad["history acts on a line object"] += any(word(o, a) for a in acted for o in (x, z, t["irrelevant_object"]))
        m = re.match(r"(take|move) .+? (?:from|to) (.+)$", t["action"])
        if m:
            bad["swap object in the action's receptacle at reset"] += any(
                k.rsplit(" ", 1)[0] == z and m.group(2) in v for k, v in t["scene_locations"].items())
        if t["kind"] == "C":  # is the failure explained by a plain tracker of location and hands?
            loc, hold = None, None
            for a in t["prefix_actions"]:
                if a.startswith("go to "):
                    loc = a[6:]
                elif a.startswith("take "):
                    hold = a[5:].split(" from ")[0]
                elif a.startswith("move "):
                    hold = None
            v = t["action"].split()[0]
            rec = re.split(r" (?:from|to|with) ", t["action"])[-1]
            if v != "take" and hold != t["action_object"]:
                why["does not hold the object it must move or treat"] += 1
            elif v == "take" and hold:
                why["take with hands full"] += 1
            elif v == "take" and loc != rec:
                why["take from a receptacle the agent is not at"] += 1
            elif v == "take":
                last = [p for p in t["history_pairs"] if rec in json.dumps(p)][-1]
                why["at the receptacle, object absent from its last description or it is closed"
                    if not re.search(rf"\b{re.escape(t['action_object'])}\b", json.dumps(last)) else "UNEXPLAINED"] += 1
    return {"violations": dict(bad), "failure_explained_by": dict(why)}


class Game:
    """Game-clustered inference over rows with one value per item."""

    def __init__(self, games):
        self.keys = sorted(set(games))
        pos = {g: i for i, g in enumerate(self.keys)}
        self.ix = np.array([pos[g] for g in games])
        r = np.random.default_rng(SEED)
        k = len(self.keys)
        self.mult = r.multinomial(k, np.ones(k) / k, size=B)  # bootstrap copies of each game
        self.sign = r.choice([-1.0, 1.0], size=(NPERM, k))

    def sums(self, v):
        return np.bincount(self.ix, weights=v, minlength=len(self.keys))

    def wmean(self, d, w=None):
        w = np.ones(len(d)) if w is None else w
        num, den = self.sums(d * w), self.sums(w)
        est = num.sum() / den.sum()
        dr = (self.mult @ num) / (self.mult @ den)
        p = ((np.abs(self.sign @ num) >= abs(num.sum()) - 1e-9).sum() + 1) / (NPERM + 1)
        return {"estimate": float(est), "ci": [float(q) for q in np.quantile(dr, [0.025, 0.975])], "perm_p": float(p),
                "n": int((w > 0).sum()), "n_games": int((den > 0).sum())}, dr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--rq2-tar", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    order = json.load(open(f"{a.archive}/items/build_report_eval.json"))["game_order"][:120]
    items = [json.loads(x) for x in open(f"{a.archive}/items/items_eval.jsonl")]
    items = [t for t in items if t["game_id"] in set(order)]
    # RQ2 composition: the primary set is failures, action on the goal object, history-goal-agnostic, settled, swap valid
    from wf.rq2 import primary_set  # RQ2's own published filter; only the item filter is shared, no statistic
    rq2 = list(rq2_table(a.rq2_tar))
    from wf.data.transitions import determination_reason
    tab = collections.Counter(cell(t["history_len"], t["action"], t.get("determination_reason") or determination_reason(t))
                              for t in primary_set(rq2))
    rep = {"n_items": len(items), "n_games": len({t["game_id"] for t in items}), "rq2_n": sum(tab.values()),
           "item_checks": verify_items(items), "bootstrap": B, "sign_flips": NPERM, "models": {}}
    C = [t for t in items if t["kind"] == "C"]
    cc = [cell(t["history_len"], t["action"], t["determination_reason"]) for t in C]
    n = collections.Counter(cc)
    W = np.array([tab[c] / n[c] if n[c] >= 5 and c in tab else 0.0 for c in cc])
    W = W / W.mean()
    rep["weights"] = {"share_covered": sum(tab[c] for c in n if n[c] >= 5) / sum(tab.values()),
                      "effective_n": float(W.sum() ** 2 / (W ** 2).sum()), "n_weight_zero": int((W == 0).sum()),
                      "max": float(W.max()), "weight_share_step0": float(W[[t["history_len"] == 0 for t in C]].sum() / W.sum())}
    sg = lambda v: 1 / (1 + np.exp(-v))
    for m in MODELS:
        try:
            recs = [json.loads(x) for x in open(f"{a.archive}/runs/{m}/eval_scores.jsonl")]
        except FileNotFoundError:
            rep["models"][m] = "no scores yet"
            continue
        by, dup = {}, 0
        for r in recs:
            k = (r["transition_id"], r["condition"])
            dup += k in by
            by[k] = r
        hs = {t["id"]: t["item_hash"] for t in items}
        o = {"rows": len(recs), "duplicates": dup, "wrong_hash": sum(r["item_hash"] != hs.get(r["transition_id"]) for r in recs),
             "max_abs_L_minus_logp_difference": max(abs(r["L"] - (r["logp_plus"] - r["logp_minus"])) for r in recs)}

        def L(ts, arm):
            return np.array([by[(t["id"], arm)]["logp_plus"] - by[(t["id"], arm)]["logp_minus"] for t in ts])

        def eff(ts, x="aligned", y="swapped", w=None, prob=False):
            p, q = L(ts, x), L(ts, y)
            d = sg(p) - sg(q) if prob else p - q
            e, dr = Game([t["game_id"] for t in ts]).wmean(d, w)
            e["d_z"] = float(d.mean() / d.std(ddof=1))
            return e, dr, d

        h = np.array([t["history_len"] for t in C])
        Cl, Cz = [t for t in C if t["history_len"]], [t for t in C if not t["history_len"]]
        o["primary"] = eff(C, w=W)[0]
        o["primary_unweighted"] = eff(C)[0]
        o["yes_no"] = eff(C, "yn_aligned", "yn_swapped", W)[0]
        o["step0"], o["later_steps"] = eff(Cz)[0], eff(Cl)[0]
        # the frozen later-step reading reweights the later items to RQ2's later cells (same as restricting W)
        o["primary_later_steps_weighted"] = eff(Cl, w=W[h > 0])[0]
        dd = eff(C)[2]
        g = Game([t["game_id"] for t in C])
        s0, sl = (h == 0).astype(float), (h > 0).astype(float)
        dr = (g.mult @ g.sums(dd * s0)) / np.maximum(g.mult @ g.sums(s0), 1e-9) - (g.mult @ g.sums(dd * sl)) / (g.mult @ g.sums(sl))
        o["step0_minus_later"] = {"estimate": o["step0"]["estimate"] - o["later_steps"]["estimate"],
                                  "ci": [float(q) for q in np.quantile(dr, [0.025, 0.975])]}
        for k in ("Ft", "S", "M", "S2", "M2", "WF", "WS"):
            e, dr, _ = eff([t for t in items if t["kind"] == k])
            e["ci90"] = [float(q) for q in np.quantile(dr, [0.05, 0.95])]
            o[f"kind_{k}"] = e
        o["settled_successes_S_S2"] = eff([t for t in items if t["kind"] in ("S", "S2")])[0]
        pairs = collections.defaultdict(dict)
        for t in items:
            pairs[t["pair_id"]][t["kind"]] = t
        P = [p for _, p in sorted(pairs.items()) if "M2" in p and "S2" in p]
        dm, ds = eff([p["M2"] for p in P])[2], eff([p["S2"] for p in P])[2]
        g2 = Game([p["M2"]["game_id"] for p in P])
        e, _ = g2.wmean(dm - ds)
        o["specificity_cue_balanced_M2_minus_S2"] = e
        r = (g2.mult @ g2.sums(dm - ds)) / (g2.mult @ g2.sums(dm))
        o["specificity_share_cue_balanced"] = {"estimate": float((dm - ds).mean() / dm.mean()),
                                               "ci": [float(q) for q in np.quantile(r, [0.025, 0.975])], "n": len(P)}
        o["probability_shift"] = eff(C, prob=True)[0]
        # ---- post hoc: the same splits against the neutral line, weighted like the primary, on each scale
        for nm, pre in (("logodds", ""), ("yes_no", "yn_")):
            for x, y in (("aligned", "absent"), ("swapped", "absent")):
                o[f"posthoc_weighted_{nm}_{x}_minus_neutral"] = eff(C, pre + x, pre + y, W)[0]
                o[f"posthoc_weighted_{nm}_prob_{x}_minus_neutral"] = eff(C, pre + x, pre + y, W, True)[0]
            o[f"posthoc_weighted_{nm}_prob_aligned_minus_swapped"] = eff(C, pre + "aligned", pre + "swapped", W, True)[0]
        for nm, ts in (("step0", Cz), ("later", Cl)):
            for x in ("aligned", "swapped"):
                o[f"posthoc_{nm}_{x}_minus_neutral"] = eff(ts, x, "absent")[0]
            o[f"posthoc_{nm}_prob_aligned_minus_swapped"] = eff(ts, prob=True)[0]
        for k in ("S2", "M2", "WF"):
            for x in ("aligned", "swapped"):
                o[f"posthoc_kind_{k}_{x}_minus_neutral"] = eff([t for t in items if t["kind"] == k], x, "absent")[0]
        o["posthoc_share_failures_scored_positive"] = {
            arm: float(np.average(L(C, arm) > 0, weights=W)) for arm in ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")}
        lo, la = L(C, "absent"), L(C, "aligned") - L(C, "swapped")
        o["posthoc_median_effect"] = float(np.median(la))
        o["posthoc_share_items_positive_effect"] = float((la > 0).mean())
        o["posthoc_neutral_median_logodds"] = float(np.median(lo))
        rep["models"][m] = o
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "models"}, indent=1))
    for m, o in rep["models"].items():
        if isinstance(o, str):
            print(m, o)
            continue
        print("\n==", m, {k: o[k] for k in ("rows", "duplicates", "wrong_hash", "max_abs_L_minus_logp_difference")})
        for k, e in o.items():
            if isinstance(e, dict) and "estimate" in e:
                print(f"{k:58s} {e['estimate']:8.3f} [{e['ci'][0]:7.3f},{e['ci'][1]:7.3f}]"
                      + (f" p={e['perm_p']:.5f}" if "perm_p" in e else "") + (f" dz={e['d_z']:.2f}" if "d_z" in e else "")
                      + (f" 90%[{e['ci90'][0]:.3f},{e['ci90'][1]:.3f}]" if "ci90" in e else "") + f" n={e.get('n')}")
            elif k.startswith("posthoc"):
                print(k, e)


if __name__ == "__main__":
    main()
