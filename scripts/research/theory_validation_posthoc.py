"""POST HOC analyses on workstream A, chosen after part A's results were read (theory_validation_results.md, section 4).

  1. support:  the goal effect by verb and reason for failure, against how many failures of that kind the training
               sample holds (any object), with the untrained backbone beside it.
  2. dynamics: the goal effect, the success-failure gap and the probability shift at each training checkpoint.
  3. sum rule: the goal effect on determined failures plus that on determined successes, against the training data's
               log odds ratio (theory_hypotheses_program.md, section 3), per run, verb mix of the success items.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

from scipy import stats

spec = importlib.util.spec_from_file_location("tva", Path(__file__).with_name("theory_validation_A.py"))
T = importlib.util.module_from_spec(spec)
sys.modules["tva"] = T
spec.loader.exec_module(T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-code", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.a_code)
    from wf.research import arms as A

    root = Path(a.archive) / "A"
    B = json.loads((root / "data/budget.json").read_text())["B_STEPS"]
    rd = lambda n: [json.loads(x) for x in (root / f"items/items_{n}.jsonl").read_text().splitlines() if x.strip()]
    fail, succ = rd("fail"), rd("succ")
    you = {t["id"] for t in succ if re.match(r"You\b", t["candidates"]["o_plus"])}
    groups = collections.defaultdict(list)
    for t in fail:
        groups[(t["action_type"], T.reason_group(t["determination_reason"]))].append(t["id"])
    pool = collections.defaultdict(list)
    for e in A.load_pool(root / "traj/train"):
        pool[e["policy"]].append(e)

    ids = [t["id"] for t in fail]
    base = T.effects(T.read_L1(root / "runs/base/eval/items.jsonl"), "fail", ids)
    table = []
    for arm, seeds in T.SEEDS.items():
        n_fail, n_goal, eff, swap = [], [], [], []
        for s in seeds:
            c, g = collections.Counter(), collections.Counter()
            for e in A.sample(pool[T.POOL[arm]], arm, s, B):
                for x in e["steps"]:
                    if x["fail"] and x["context_determined"]:
                        k = (x["action_type"], T.reason_group(x["determination_reason"]))
                        c[k] += 1
                        g[k] += bool(x["targets_goal_object"])
            n_fail.append(c)
            n_goal.append(g)
            L = T.read_L1(root / f"runs/{arm}_s{s}/eval/items.jsonl")
            eff.append(T.effects(L, "fail", ids))
            swap.append({i: T.sig(L[("fail", i, "swapped")]) for i in ids})
        for k, members in sorted(groups.items()):
            table.append({"arm": arm, "verb": k[0], "reason": k[1], "n_items": len(members),
                          "train_failures": st.fmean(c[k] for c in n_fail),
                          "train_failures_goal": st.fmean(c[k] for c in n_goal),
                          "nats": st.fmean(st.fmean(e[i][0] for i in members) for e in eff),
                          "prob_shift": st.fmean(st.fmean(e[i][1] for i in members) for e in eff),
                          "p_success_swapped": st.fmean(st.fmean(p[i] for i in members) for p in swap),
                          "backbone_nats": st.fmean(base[i][0] for i in members)})
    corr = {}
    for arm in T.SEEDS:
        r = [x for x in table if x["arm"] == arm and x["n_items"] >= 15]
        rho = lambda f, g: round(float(stats.spearmanr([f(x) for x in r], [g(x) for x in r]).statistic), 3)
        corr[arm] = {"cells": len(r), "nats vs training failures (any object)": rho(lambda x: x["train_failures"], lambda x: x["nats"]),
                     "nats vs training failures (goal object)": rho(lambda x: x["train_failures_goal"], lambda x: x["nats"]),
                     "nats vs backbone nats": rho(lambda x: x["backbone_nats"], lambda x: x["nats"])}

    dyn = []
    for arm, seeds in T.SEEDS.items():
        for s in seeds:
            d = root / f"runs/{arm}_s{s}"
            lr, lrs = 0.0, {}
            for line in (d / "train_metrics.jsonl").read_text().splitlines():
                r = json.loads(line)
                lr += r["lr"]
                lrs[r["step"]] = lr
            for p in sorted((d / "curve").glob("step_*.jsonl")) + [d / "eval/items.jsonl"]:
                L = T.read_L1(p)
                final = p.name == "items.jsonl"
                cid = cid if final else sorted({i for (w, i, _c) in L if w == "curve_fail"})
                w = "fail" if final else "curve_fail"
                e = T.effects(L, w, cid)
                gap = (st.fmean(L[("succ", i, "neutral")] for i in you if ("succ", i, "neutral") in L)
                       - st.fmean(L[(w, i, "neutral")] for i in cid))
                step = max(lrs) if final else int(p.stem.split("_")[1])
                dyn.append({"arm": arm, "seed": s, "step": step, "cum_lr": lrs[step] / lr, "final": final, "gap": gap,
                            "nats": st.fmean(v[0] for v in e.values()), "prob": st.fmean(v[1] for v in e.values()),
                            "fail_logodds_neutral": st.fmean(L[(w, i, "neutral")] for i in cid)})
    summary = {}
    for arm, seeds in T.SEEDS.items():
        by = [[x for x in dyn if x["arm"] == arm and x["seed"] == s] for s in seeds]
        summary[arm] = [{"checkpoint": j, "cum_lr": st.fmean(r[j]["cum_lr"] for r in by),
                         **{q: st.fmean(r[j][q] for r in by) for q in ("nats", "prob", "gap", "fail_logodds_neutral")}}
                        for j in range(len(by[0]))]
        # first checkpoint against final, per seed: change in nats, log change in the probability shift
        dn = [r[-1]["nats"] - r[0]["nats"] for r in by]
        dp = [math.log(r[-1]["prob"] / r[0]["prob"]) for r in by]
        h = lambda v: [round(st.fmean(v) + q * stats.t.ppf(.975, len(v) - 1) * st.stdev(v) / math.sqrt(len(v)), 3) for q in (-1, 1)]
        summary[arm].append({"final_minus_first_nats": [round(st.fmean(dn), 3), h(dn)],
                             "final_over_first_prob_log": [round(st.fmean(dp), 3), h(dp)]})
    from wf.research.policies import parse_task

    W = json.loads((root / "data/weights.json").read_text())["weights"]
    gt = lambda line: parse_task(line).obj
    sitems = []
    for x in succ:
        m = T.ACT.match(x["action"])
        if m and gt(x["task_line"]) == m.group(2) and gt(x["swapped_task_line"]) != m.group(2):
            sitems.append(x)
    mix = collections.Counter(x["action_type"] for x in sitems)
    named = lambda x: re.search(rf"\b{re.escape(x['goal_object'])}\b(?=[ ,.])", " ".join(o for _a, o in x["history_pairs"])) is not None
    sums = []
    for arm, seeds in T.SEEDS.items():
        for s in seeds:
            trajs = A.sample(pool[T.POOL[arm]], arm, s, B)
            lines = A.random_task_lines(trajs, pool[T.POOL["R"]], s) if arm == "R" else None
            c = T.count(T.transitions(trajs, W[T.POOL[arm]], lambda e: gt(lines[e["id"]] if lines else e["task_line"])))
            lam = sum(k * c.lam(("verb", v)) for v, k in mix.items()) / len(sitems)
            dirs = {"A": root / f"runs/{arm}_s{s}"} | ({"A2": Path(a.archive) / f"A2/runs/{arm}_s{s}"} if arm != "Pp" and s <= 3 else {})
            for study, d in dirs.items():
                L = T.read_L1(d / "eval/items.jsonl")
                e, es = T.effects(L, "fail", ids), T.effects(L, "succ", [x["id"] for x in sitems])
                row = {"study": study, "arm": arm, "seed": s, "lambda": lam, "g_success": st.fmean(v[0] for v in es.values())}
                for name, keep in (("all", lambda x: True), ("named", named)):
                    row[f"g_failure_{name}"] = sum(
                        k * st.fmean(e[x["id"]][0] for x in fail if x["action_type"] == v and keep(x)) for v, k in mix.items()) / len(sitems)
                sums.append(row)
    out = {"sum_rule": sums, "support": table, "support_correlations": corr, "dynamics": dyn, "dynamics_summary": summary}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for x in table:
        print(x["arm"], x["verb"], x["reason"], x["n_items"], *(round(x[k], 2) for k in ("train_failures", "train_failures_goal", "nats", "prob_shift", "p_success_swapped", "backbone_nats")))
    print(json.dumps(corr, indent=1))
    for arm, rows in summary.items():
        for r in rows:
            print(arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for study, arm in sorted({(x["study"], x["arm"]) for x in sums}):
        r = [x for x in sums if (x["study"], x["arm"]) == (study, arm)]
        m = {k: st.fmean(x[k] for x in r) for k in ("lambda", "g_success", "g_failure_all", "g_failure_named")}
        print(study, arm, len(r), {k: round(v, 2) for k, v in m.items()},
              "sum/lambda all", [round((x["g_success"] + x["g_failure_all"]) / x["lambda"], 2) for x in r],
              "named", round((m["g_success"] + m["g_failure_named"]) / m["lambda"], 2))


if __name__ == "__main__":
    main()
