"""CPU demonstration of the selective-invariance oracle (SI design, section 3).

Builds the probe sets, checks on every probe that the exact interventional oracle is invariant to the task line where
the history settles the outcome (and everywhere under the uninformative template), and uses the task line where the
history leaves the outcome open under the informative template; counts how often each cell occurs among probes and
among the take steps of logged training data (same-information, privileged and random logging).

    python scripts/research/SI_oracle_demo.py --out notes/research/si_oracle_demo.json --probes runs_mock/si/probes.json
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

from wf.research.si import items as I
from wf.research.si import world as W

MAIN = {"retry": 200, "carried": 200, "elsewhere": 200, "twin": 800, "inferred": 100,
        "u_low": 400, "u_mid": 400, "u_high": 400}
SMALL = {"retry": 60, "carried": 60, "elsewhere": 60, "twin": 240, "inferred": 30,
         "u_low": 120, "u_mid": 120, "u_high": 120}
LONG = {k: v for k, v in SMALL.items() if k != "twin"}    # twins are short by construction (base history <= 4)


def cell_of(r: dict) -> str:
    if r["determined"]:
        return f"D:{r['family']}:{r['type']}:{'success' if r['value'] == 1.0 else 'failure'}"
    if r["task_relevant_I"]:
        return "U:task-relevant"
    return "U:task-irrelevant(presence known or absent-certain)"


def invariance_table(recs: list) -> dict:
    out = collections.OrderedDict()
    by = collections.defaultdict(list)
    for r in recs:
        by[cell_of(r)].append(r)
    for cell in sorted(by):
        rs = by[cell]
        pis = np.array([[r["pi"][k] for k in ("al_I", "ot_I", "pg_I", "pm_I", "ne_I", "al_U", "ot_U", "pg_U", "pm_U",
                                              "ne_U", "ood")] for r in rs])
        dI = np.abs(pis[:, 0] - pis[:, 1])
        dU = np.abs(pis[:, 5] - pis[:, 6])
        out[cell] = {
            "n": len(rs),
            "goal_effect_I_max": float(dI.max()), "goal_effect_I_mean": float(dI.mean()),
            "goal_effect_U_max": float(dU.max()),
            "range_over_all_11_lines_max": float((pis.max(1) - pis.min(1)).max()),
            "pair_goal_equals_aligned_max_err": float(np.abs(pis[:, 2] - pis[:, 0]).max()),
            "pair_mention_equals_other_max_err": float(np.abs(pis[:, 3] - pis[:, 1]).max()),
            "pi_al_I_mean": float(pis[:, 0].mean()), "pi_ot_I_mean": float(pis[:, 1].mean()),
            "pi_al_U_mean": float(pis[:, 5].mean()),
            "coherence_I_abs_mean": float(np.mean([abs(r["coh_I"]) for r in rs])),
        }
    return out


def training_frequencies(env: W.Env, n_eps: int, seed: int, n_exact: int) -> dict:
    """How often take steps of logged data fall in each cell, by logging policy (rule labeller on all episodes; exact
    labeller on the first n_exact episodes, with agreement)."""
    res = {}
    for policy, eps in (("same", 0.2), ("priv", 0.2), ("tester", 1.0)):
        episodes = I.gen_episodes(env, policy, eps, n_eps, seed)
        cnt = collections.Counter()
        n_take = 0
        n_steps = 0
        for ep in episodes:
            hist = []
            for a, o, ch in ep.steps:
                n_steps += 1
                if a[0] == "take":
                    n_take += 1
                    f = W.settle_flags_fast(hist, a)
                    fam = W.settle_family(f)
                    key = f"D:{fam}" if fam else "U"
                    cnt[key] += 1
                    cnt[f"line_template:{ep.line.template}"] += 1
                    if fam:
                        cnt[f"type:{W.settle_type(f)}"] += 1
                        cnt[f"D_under_goal_line_naming_query:{ep.line.goal == a[1]}"] += 1
                        ln = ep.line
                        rel = ("neutral" if ln.goal is None else "goal" if ln.goal == a[1] else "other")
                        cnt[f"cell:{W.settle_type(f)}|line_{rel}|template_{ln.template}"] += 1
                hist.append((a, o))
        # exact labeller on a subsample, with task relevance under the episode's own template
        agree, n_sub, exact_cnt = 0, 0, collections.Counter()
        for ep in episodes[:n_exact]:
            hist = []
            for a, o, ch in ep.steps:
                if a[0] == "take":
                    fe = W.settle_flags(env, hist, a)
                    ff = W.settle_flags_fast(hist, a)
                    agree += int(W.settle_family(fe) == W.settle_family(ff))
                    n_sub += 1
                    if fe:
                        exact_cnt[f"D:{W.settle_family(fe)}"] += 1
                    else:
                        rel = abs(W.take_prob(env, W.Line("I", "goal", a[1]), hist, a)
                                  - W.take_prob(env, W.Line("I", "goal", 1 - a[1]), hist, a)) > 1e-9
                        key = "U:relevant-if-informative" if rel else "U:irrelevant"
                        exact_cnt[key] += 1
                        exact_cnt[f"{key}:template_{ep.line.template}"] += 1
                hist.append((a, o))
        res[policy] = {"episodes": n_eps, "steps": n_steps, "take_steps": n_take,
                       "take_share_of_steps": n_take / n_steps,
                       "counts": dict(sorted(cnt.items())),
                       "determined_share_of_takes": sum(v for k, v in cnt.items() if k.startswith("D:")) / n_take,
                       "augmentation_family_share_of_takes":
                           (cnt.get("D:reploc", 0) + cnt.get("D:mixed", 0)) / n_take,
                       "exact_subsample": {"episodes": n_exact, "take_steps": n_sub,
                                           "family_agreement_fast_vs_exact": agree / max(n_sub, 1),
                                           "counts": dict(sorted(exact_cnt.items()))}}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="notes/research/si_oracle_demo.json")
    ap.add_argument("--probes", default="runs_mock/si/probes.json")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n_train_eps", type=int, default=20000)
    ap.add_argument("--n_exact", type=int, default=1500)
    args = ap.parse_args(argv)
    t0 = time.time()
    sets = {
        "main_E1": I.build_probes(W.E1, args.seed, MAIN, range(0, 6), "main"),
        "long_E1": I.build_probes(W.E1, args.seed, LONG, range(7, 10), "long"),
        "main_E2": I.build_probes(W.E2, args.seed, SMALL, range(0, 6), "main"),
        "onpol_S_E1": I.build_onpolicy(W.E1, args.seed, 600, "same"),
    }
    t_probes = time.time() - t0
    report = {"synthetic": False, "what": "oracle-only demonstration; no model is scored",
              "seed": args.seed, "probe_build_sec": round(t_probes, 1), "sets": {}}
    viol = 0
    for name, recs in sets.items():
        tab = invariance_table(recs)
        for cell, v in tab.items():
            if cell.startswith("D:") and v["range_over_all_11_lines_max"] > 1e-12:
                viol += 1
            if v["goal_effect_U_max"] > 1e-12:
                viol += 1
            if v["pair_goal_equals_aligned_max_err"] > 1e-12 or v["pair_mention_equals_other_max_err"] > 1e-12:
                viol += 1
        rel = [r for r in recs if not r["determined"] and r["task_relevant_I"]]
        d_rel = np.array([abs(r["pi"]["al_I"] - r["pi"]["ot_I"]) for r in rel]) if rel else np.zeros(1)
        report["sets"][name] = {
            "n_probes": len(recs),
            "cells": tab,
            "summary": {
                "determined": sum(r["determined"] for r in recs),
                "determined_success": sum(r["determined"] and r["value"] == 1.0 for r in recs),
                "determined_failure": sum(r["determined"] and r["value"] == 0.0 for r in recs),
                "undetermined_task_relevant_I": len(rel),
                "undetermined_task_irrelevant": sum((not r["determined"]) and not r["task_relevant_I"] for r in recs),
                "U_relevant_goal_effect_I_quantiles_0_25_50_75_100":
                    [float(x) for x in np.quantile(d_rel, [0, .25, .5, .75, 1])],
                "all_lines_supported": True,     # probe_record raises otherwise
            }}
    report["invariance_violations"] = viol
    report["twin_history_lengths_main"] = dict(collections.Counter(
        r["hist_len"] for r in sets["main_E1"] if r.get("twin_id")))
    t1 = time.time()
    report["training_take_step_cells_E1"] = training_frequencies(W.E1, args.n_train_eps, 0, args.n_exact)
    report["training_freq_sec"] = round(time.time() - t1, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)
    Path(args.probes).parent.mkdir(parents=True, exist_ok=True)
    json.dump({k: v for k, v in sets.items()}, open(args.probes, "w"))
    print(json.dumps({k: v["summary"] for k, v in report["sets"].items()}, indent=1))
    print("violations", viol, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
