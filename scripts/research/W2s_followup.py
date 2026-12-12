"""W2s follow-up (post hoc, exploratory, CPU only): notes/research/W2s_followup_plan.md, Q1 to Q5.

Reads only stored per-item scores of W2 and W2s runs, A's items and A's training trajectories. Writes
<out>/W2s_followup.json and <out>/W2s_followup_tables.md.
    python scripts/research/W2s_followup.py --out /storage/ice1/2/1/gmat3/research/W2s/analysis_followup
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import analysis as W  # noqa: E402

ICE = Path("/storage/ice1/2/1/gmat3/research")
POS = ("away_from_receptacle", "away_from_receptacle_never_moved")
CATEGORY = {
    "food": "apple bread egg lettuce potato tomato",
    "kitchenware": "bowl butterknife cup fork kettle knife ladle mug pan plate pot spatula spoon peppershaker saltshaker "
                   "dishsponge glassbottle winebottle",
    "bathroom and cleaning": "cloth handtowel soapbar soapbottle spraybottle toiletpaper tissuebox scrubbrush plunger",
    "small devices and personal": "alarmclock cellphone laptop remotecontrol cd creditcard keychain watch",
    "reading and writing": "book newspaper pen pencil",
    "other": "candle statue vase box pillow teddybear baseballbat basketball tennisracket wateringcan",
}
CAT = {o: c for c, objs in CATEGORY.items() for o in objs.split()}


def L1(r):
    return r["lp_first"] - r["lp_nothing"]


def sig(x):
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def load_run(d: Path, fset="fail", name="eval/items.jsonl"):
    """{(id, cond): L1} for 'plus' records of the failure set and {id: L1} for neutral successes."""
    out, succ = {}, {}
    for line in (d / name).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["cand"] != "plus" or r.get("tag") is not None:
            continue
        if r["set"] == fset:
            out[(r["id"], r["cond"])] = L1(r)
        elif r["set"] == "succ" and r["cond"] == "neutral":
            succ[r["id"]] = L1(r)
    return out, succ


def deltas(L, ids, a="aligned", b="swapped"):
    return {i: L[(i, a)] - L[(i, b)] for i in ids if (i, a) in L and (i, b) in L}


def gap(L, succ, ids, you):
    s = [succ[i] for i in you if i in succ]
    f = [L[(i, "neutral")] for i in ids if (i, "neutral") in L]
    return st.fmean(s) - st.fmean(f) if s and f else None


def tci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return {"mean": st.fmean(xs) if xs else None, "ci": None, "n": len(xs)}
    from scipy.stats import t

    m, se = st.fmean(xs), st.stdev(xs) / math.sqrt(len(xs))
    q = float(t.ppf(0.975, len(xs) - 1))
    return {"mean": m, "ci": [m - q * se, m + q * se], "n": len(xs)}


def scales(L, ids, g):
    d = [L[(i, "aligned")] - L[(i, "swapped")] for i in ids if (i, "aligned") in L]
    la = [L[(i, "aligned")] for i in ids if (i, "aligned") in L]
    lb = [L[(i, "swapped")] for i in ids if (i, "aligned") in L]
    sd = st.stdev(d)
    up = sum(x > 0 and not y > 0 for x, y in zip(la, lb)) / len(d)
    dn = sum(y > 0 and not x > 0 for x, y in zip(la, lb)) / len(d)
    return {"nats": st.fmean(d), "dz": st.fmean(d) / sd if sd else None,
            "prob_shift": st.fmean(sig(x) - sig(y) for x, y in zip(la, lb)), "net_flip": up - dn,
            "over_gap": st.fmean(d) / g if g else None, "share_positive": sum(x > 0 for x in d) / len(d),
            "q": [sorted(d)[int(p * (len(d) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)]}


def fratio(num, den, b=0.0):
    num = [x - b for x in num]
    den = [x - b for x in den]
    iv = W.fieller(num, den, 0.95)
    return {"est": iv.get("est"), "lo": iv.get("lo"), "hi": iv.get("hi"), "bounded": iv.get("bounded"), "n": len(num)}


def spearman_perm(x, y, n_perm=10000, seed=0):
    from scipy.stats import spearmanr

    rho = float(spearmanr(x, y).correlation)
    rng = random.Random(seed)
    yy, ge = list(y), 0
    for _ in range(n_perm):
        rng.shuffle(yy)
        ge += abs(float(spearmanr(x, yy).correlation)) >= abs(rho) - 1e-12
    return {"rho": rho, "p_perm": (ge + 1) / (n_perm + 1), "n": len(x)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = W.load_items(ICE / "A" / "items")
    F = items["fail"]
    you = sorted(items["succ_you"])
    take = sorted(i for i, t in F.items() if t["determination_reason"] in POS and t["action_type"] == "take")
    other = sorted(i for i, t in F.items() if t["determination_reason"] in POS and t["action_type"] != "take")
    allf = sorted(F)
    pops = {"take items": take, "non-take items": other, "all failures": allf}
    res = {"label": "W2s follow-up, post hoc and exploratory (notes/research/W2s_followup_plan.md)",
           "n": {k: len(v) for k, v in pops.items()}}

    # ---- load runs
    runs = {}
    for d in sorted((ICE / "W2s" / "runs").glob("olmo2-1b_*_*_s*")):
        m = re.fullmatch(r"olmo2-1b_(broken|sham)_([XN])_s(\d+)", d.name)
        if m and (d / "DONE.json").exists():
            runs[("W2s", f"{m[1]} {m[2]}", int(m[3]))] = d
    for d in sorted((ICE / "W2" / "runs").glob("olmo2-1b_*_s*")):
        m = re.fullmatch(r"olmo2-1b_([A-Z])_s(\d+)", d.name)
        if m and m[1] in "XCN" and (d / "DONE.json").exists():
            runs[("W2", m[1], int(m[2]))] = d
    data = {k: load_run(d) for k, d in runs.items()}
    bL, bS = load_run(ICE / "W2" / "runs" / "olmo2-1b_base")
    base = {p: st.fmean(deltas(bL, ids).values()) for p, ids in pops.items()}
    res["backbone_goal_effect"] = base

    def group(study, arm):
        return sorted(s for (st_, a_, s) in data if st_ == study and a_ == arm)

    # ---- Q1 residual mention
    q1 = {}
    for (study, arm) in sorted({(k[0], k[1]) for k in data}):
        row = {}
        for p, ids in pops.items():
            g = [st.fmean(deltas(data[(study, arm, s)][0], ids).values()) for s in group(study, arm)]
            mn = [st.fmean(deltas(data[(study, arm, s)][0], ids, "aligned_mention", "swapped_mention").values())
                  for s in group(study, arm)]
            row[p] = {"goal": tci(g), "mention": tci(mn), "goal_minus_mention": tci([x - y for x, y in zip(g, mn)])}
        q1[f"{study} {arm}"] = row
    bm = {p: st.fmean(deltas(bL, ids, "aligned_mention", "swapped_mention").values()) for p, ids in pops.items()}
    res["backbone_mention_effect"] = bm
    seeds = sorted(set(group("W2s", "broken X")) & set(group("W2s", "sham X")))
    q1r = {}
    for p, ids in pops.items():
        for kind, (c1, c2), b in (("goal", ("aligned", "swapped"), base[p]), ("mention", ("aligned_mention", "swapped_mention"), bm[p])):
            num = [st.fmean(deltas(data[("W2s", "broken X", s)][0], ids, c1, c2).values()) for s in seeds]
            den = [st.fmean(deltas(data[("W2s", "sham X", s)][0], ids, c1, c2).values()) for s in seeds]
            q1r[f"{kind}, {p}"] = fratio(num, den, b)
    res["Q1"] = {"by_arm": q1, "r_absent_arm": q1r}

    # ---- Q2 cells
    q2 = {}
    vg = {"take": "take", "move": "move", "clean": "clean/cool/heat", "cool": "clean/cool/heat", "heat": "clean/cool/heat"}
    cells = defaultdict(list)
    for i, t in F.items():
        cells[(vg.get(t["action_type"], t["action_type"]), t["determination_reason"])].append(i)
    for (v, rsn), ids in sorted(cells.items()):
        if len(ids) < 40:
            continue
        b = st.fmean(deltas(bL, ids).values())
        num = [st.fmean(deltas(data[("W2s", "broken X", s)][0], ids).values()) for s in seeds]
        den = [st.fmean(deltas(data[("W2s", "sham X", s)][0], ids).values()) for s in seeds]
        q2[f"{v} | {rsn}"] = {"n": len(ids), "backbone": b, "broken": st.fmean(num), "sham": st.fmean(den),
                              "r": fratio(num, den, b)}
    res["Q2"] = q2

    # ---- Q3 lexical / semantic, by goal type (the aligned object) and by swapped type
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", revision="a1847dff35000b4271fa70afc5db10fd29fedbdf")
    from wf.research import arms as A
    from wf.research.w2s.modify import _types_in

    pool = A.load_pool(ICE / "A" / "traj" / "train", policy="P_eps0.2")
    budget = json.loads((ICE / "A" / "data" / "budget.json").read_text())
    sample = A.sample(pool, "P", 7, budget["B_STEPS"])
    listed, as_goal = defaultdict(int), defaultdict(int)
    for e in sample:
        as_goal[e["goal_object"]] += 1
        for s in e["steps"]:
            for ty in _types_in(s["obs"]):
                listed[ty] += 1
    item_mean = {}
    for v in ("broken X", "sham X"):
        per = defaultdict(list)
        for s in seeds:
            for i, d in deltas(data[("W2s", v, s)][0], allf).items():
                per[i].append(d)
        item_mean[v] = {i: st.fmean(x) for i, x in per.items()}
    bitem = deltas(bL, allf)
    q3 = {}
    for role, field in (("goal (aligned) object", "goal_object"), ("swapped object", "swapped_goal_object")):
        by = defaultdict(list)
        for i, t in F.items():
            by[t[field]].append(i)
        types = sorted(ty for ty, ids in by.items() if len(ids) >= 5)
        level = [st.fmean(item_mean["sham X"][i] for i in by[ty]) for ty in types]
        loss = [st.fmean(item_mean["sham X"][i] - item_mean["broken X"][i] for i in by[ty]) for ty in types]
        feats = {"training listings": [listed[ty] for ty in types], "training as goal": [as_goal[ty] for ty in types],
                 "name length in tokens": [len(tok(" " + ty, add_special_tokens=False)["input_ids"]) for ty in types],
                 "backbone effect on these items": [st.fmean(bitem[i] for i in by[ty]) for ty in types]}
        q3[role] = {"n_types": len(types), "per_type": {ty: {"n": len(by[ty]), "level_sham": lv, "loss": ls,
                                                             "category": CAT.get(ty, "unlisted"),
                                                             **{k: v[j] for k, v in feats.items()}}
                                                        for j, (ty, lv, ls) in enumerate(zip(types, level, loss))},
                    "spearman": {f"{what} vs {k}": spearman_perm(v, y) for k, v in feats.items()
                                 for what, y in (("level", level), ("loss", loss))}}
    # categories (goal object): game-clustered bootstrap of the mean over items
    rng = random.Random(1)
    games = sorted({t["game_id"] for t in F.values()})
    by_game = defaultdict(list)
    for i, t in F.items():
        by_game[t["game_id"]].append(i)
    cats = {}
    for c in list(CATEGORY) + ["unlisted"]:
        ids = [i for i, t in F.items() if CAT.get(t["goal_object"], "unlisted") == c]
        if len(ids) < 20:
            continue

        def stat(sel):
            sel = [i for i in sel if CAT.get(F[i]["goal_object"], "unlisted") == c]
            if not sel:
                return None
            return (st.fmean(item_mean["sham X"][i] for i in sel),
                    st.fmean(item_mean["sham X"][i] - item_mean["broken X"][i] for i in sel))
        boots = []
        for _ in range(2000):
            sel = [i for g_ in (rng.choice(games) for _ in games) for i in by_game[g_]]
            x = stat(sel)
            if x:
                boots.append(x)
        pt = stat(ids)
        cats[c] = {"n": len(ids), "level_sham": pt[0], "loss": pt[1],
                   "level_ci": [sorted(b[0] for b in boots)[int(0.025 * len(boots))], sorted(b[0] for b in boots)[int(0.975 * len(boots)) - 1]],
                   "loss_ci": [sorted(b[1] for b in boots)[int(0.025 * len(boots))], sorted(b[1] for b in boots)[int(0.975 * len(boots)) - 1]]}
    q3["categories (goal object)"] = cats
    res["Q3"] = q3

    # ---- Q4 scales on the take items, and Q5.1 gap-normalized
    sc = {}
    for v in ("broken X", "sham X"):
        sc[v] = {}
        for s in seeds:
            L, S_ = data[("W2s", v, s)]
            sc[v][s] = scales(L, take, gap(L, S_, allf, you))
    bsc = scales(bL, take, gap(bL, bS, allf, you))
    q4 = {}
    for k in ("nats", "dz", "prob_shift", "net_flip", "over_gap", "share_positive"):
        q4[k] = {"r": fratio([sc["broken X"][s][k] for s in seeds], [sc["sham X"][s][k] for s in seeds], bsc[k]),
                 "broken": st.fmean(sc["broken X"][s][k] for s in seeds), "sham": st.fmean(sc["sham X"][s][k] for s in seeds),
                 "backbone": bsc[k]}
    q4["quantiles_broken"] = [st.fmean(sc["broken X"][s]["q"][j] for s in seeds) for j in range(5)]
    q4["quantiles_sham"] = [st.fmean(sc["sham X"][s]["q"][j] for s in seeds) for j in range(5)]
    q4["gap"] = {v: st.fmean(gap(*data[("W2s", v, s)], allf, you) for s in seeds) for v in ("broken X", "sham X")}
    res["Q4"] = q4

    # ---- Q5.2 matched decisiveness along training (learning-curve items within the take items)
    ctake = [i for i in take if i in items["curve_fail"]]
    cur = {}
    for v in ("broken X", "sham X"):
        cur[v] = {}
        for s in seeds:
            d = runs[("W2s", v, s)]
            pts = []
            for p in sorted((d / "ckpt").glob("step_*.jsonl")):
                L, S_ = load_run(d, "ckpt_fail", f"ckpt/{p.name}")
                g_ = gap(L, S_, sorted(items["curve_fail"]), you)
                e_ = st.fmean(deltas(L, ctake).values())
                pts.append((int(p.stem.split("_")[1]), g_, e_))
            cur[v][s] = pts
    matched = []
    for s in seeds:
        stp, gb, eb = cur["broken X"][s][-1]
        sh = sorted((g_, e_) for st_, g_, e_ in cur["sham X"][s] if st_ >= 18)
        interp = None
        for (g0, e0), (g1, e1) in zip(sh, sh[1:]):
            if g0 <= gb <= g1 and g1 > g0:
                interp = e0 + (e1 - e0) * (gb - g0) / (g1 - g0)
        matched.append({"seed": s, "broken_gap": gb, "broken_effect": eb, "sham_effect_at_that_gap": interp,
                        "sham_gap_range": [sh[0][0], sh[-1][0]] if sh else None, "sham_final_effect": cur["sham X"][s][-1][2]})
    ok = [m for m in matched if m["sham_effect_at_that_gap"] is not None]
    bc = st.fmean(deltas(bL, ctake).values())
    q52 = {"n_curve_take_items": len(ctake), "per_seed": matched, "n_matched": len(ok),
           "r_matched": fratio([m["broken_effect"] for m in ok], [m["sham_effect_at_that_gap"] for m in ok], bc) if len(ok) >= 3 else None,
           "r_final_same_items": fratio([m["broken_effect"] for m in matched], [m["sham_final_effect"] for m in matched], bc),
           "curves": {v: {str(s): pts for s, pts in cur[v].items()} for v in cur}}
    # ---- Q5.3 strata of item decisiveness (neutral-line log-odds thirds, within run)
    strata = {}
    for k in range(3):
        num, den = [], []
        for s in seeds:
            for v, acc in (("broken X", num), ("sham X", den)):
                L = data[("W2s", v, s)][0]
                ids = sorted(take, key=lambda i: L[(i, "neutral")])
                part = ids[k * len(ids) // 3:(k + 1) * len(ids) // 3]
                acc.append(st.fmean(deltas(L, part).values()))
        strata[["most confident failure", "middle", "least confident failure"][k]] = {
            "broken": st.fmean(num), "sham": st.fmean(den), "r": fratio(num, den, 0.0)}
    res["Q5"] = {"gap_normalized_r": q4["over_gap"]["r"], "matched_along_training": q52, "neutral_thirds": strata}

    (out / "W2s_followup.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "W2s_followup_tables.md").write_text(tables(res))
    print(tables(res))
    return 0


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def rr(x):
    if not x or x.get("est") is None:
        return "n/a"
    return f"{f(x['est'])} ({f(x['lo'])} to {f(x['hi'])})" if x.get("bounded") else f"{f(x['est'])} (unbounded)"


def ci(x):
    return f"{f(x['mean'])} ({f(x['ci'][0])} to {f(x['ci'][1])})" if x.get("ci") else f(x.get("mean"))


def tables(res) -> str:
    L = ["# W2s follow-up tables (post hoc, exploratory; generated by scripts/research/W2s_followup.py)", ""]
    w = L.append
    w(f"Populations: {res['n']}. Backbone goal effect: {json.dumps({k: round(v, 3) for k, v in res['backbone_goal_effect'].items()})}; "
      f"mention: {json.dumps({k: round(v, 3) for k, v in res['backbone_mention_effect'].items()})}.")
    w("")
    w("## Q1 goal and mention effects (nats, seed means, 95%)")
    w("")
    w("| Run group | Population | Goal | Mention | Goal minus mention |")
    w("|---|---|---|---|---|")
    for g, row in res["Q1"]["by_arm"].items():
        for p, x in row.items():
            w(f"| {g} | {p} | {ci(x['goal'])} | {ci(x['mention'])} | {ci(x['goal_minus_mention'])} |")
    w("")
    w("Absent arm, broken over sham (r, 95%): " + "; ".join(f"{k} {rr(v)}" for k, v in res["Q1"]["r_absent_arm"].items()))
    w("")
    w("## Q2 by verb and failure type (absent arm)")
    w("")
    w("| Cell | Items | Backbone | Sham | Broken | r (95%) |")
    w("|---|---|---|---|---|---|")
    for k, x in res["Q2"].items():
        w(f"| {k} | {x['n']} | {f(x['backbone'])} | {f(x['sham'])} | {f(x['broken'])} | {rr(x['r'])} |")
    w("")
    w("## Q3 lexical and semantic features (absent arm; level = sham effect, loss = sham minus broken)")
    w("")
    for role in ("goal (aligned) object", "swapped object"):
        w(f"**{role}** ({res['Q3'][role]['n_types']} types with at least 5 items): Spearman over types (permutation p)")
        w("")
        for k, v in res["Q3"][role]["spearman"].items():
            w(f"- {k}: {f(v['rho'])} (p {f(v['p_perm'], 3)})")
        w("")
    w("| Category (goal object) | Items | Sham level (95%) | Loss (95%) |")
    w("|---|---|---|---|")
    for c, x in res["Q3"]["categories (goal object)"].items():
        w(f"| {c} | {x['n']} | {f(x['level_sham'])} ({f(x['level_ci'][0])} to {f(x['level_ci'][1])}) | "
          f"{f(x['loss'])} ({f(x['loss_ci'][0])} to {f(x['loss_ci'][1])}) |")
    w("")
    w("## Q4 scales on the take items (absent arm)")
    w("")
    w("| Scale | Backbone | Sham | Broken | r (95%) |")
    w("|---|---|---|---|---|")
    for k in ("nats", "dz", "prob_shift", "net_flip", "over_gap", "share_positive"):
        x = res["Q4"][k]
        w(f"| {k} | {f(x['backbone'], 3)} | {f(x['sham'], 3)} | {f(x['broken'], 3)} | {rr(x['r'])} |")
    w("")
    w(f"Item-effect quantiles (10, 25, 50, 75, 90%), seed means: sham {[round(x, 2) for x in res['Q4']['quantiles_sham']]}; "
      f"broken {[round(x, 2) for x in res['Q4']['quantiles_broken']]}. Gaps: {json.dumps({k: round(v, 2) for k, v in res['Q4']['gap'].items()})}.")
    w("")
    w("## Q5 decisiveness")
    w("")
    m = res["Q5"]["matched_along_training"]
    w(f"Gap-normalized r: {rr(res['Q5']['gap_normalized_r'])}. Along training ({m['n_curve_take_items']} curve take items): "
      f"broken final effect against the sham effect at the same gap, r {rr(m['r_matched'])} over {m['n_matched']} seeds; "
      f"against the sham final effect on the same items, r {rr(m['r_final_same_items'])}.")
    w("")
    for x in m["per_seed"]:
        w(f"- seed {x['seed']}: broken gap {f(x['broken_gap'])}, effect {f(x['broken_effect'])}; sham at that gap "
          f"{f(x['sham_effect_at_that_gap'])} (sham gaps {x['sham_gap_range'] and [round(v, 1) for v in x['sham_gap_range']]}), sham final {f(x['sham_final_effect'])}")
    w("")
    w("| Third of take items by the run's own neutral-line log-odds | Sham | Broken | r (95%, no backbone subtraction) |")
    w("|---|---|---|---|")
    for k, x in res["Q5"]["neutral_thirds"].items():
        w(f"| {k} | {f(x['sham'])} | {f(x['broken'])} | {rr(x['r'])} |")
    w("")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
