"""CL analysis (notes/research/CL_design.md, section 5): the pre-specified chain from distortion to decisions to outcome,
per competent model, on the evaluation episodes.

    python -m wf.research.cl.analysis --root DIR --plan minimal|expanded --out DIR/analysis_<plan>

Inputs: DIR/gates/<model>.json (maps and gate) and DIR/eval/<model>/ (DONE.json, scores.jsonl) for every model of the
plan; the exact quantities are recomputed here from the episode seeds. Outputs: metrics.json, report.md, SHA256SUMS.

Primary readings per competent model (Holm across the competent models within each family):
  P1  line cost C = V_N - V_G of the VOI planner, exact expected return, primary cost setting: 'positive' (cost),
      'negative' (benefit), 'no difference' (90% interval inside +-MARGIN) or 'not determined';
  P2  net optimistic root flips (goal-conditioned commits where neutral does not, minus the mirror image): 'positive',
      'negative' or 'not determined'.
Pre-specified decomposition (P3, estimates with intervals, no test): the identity C = A_root + child term; root and
child flips by class with their regret contributions; the decision-unit distortion D against the planner's margin m at
the root; the query-level distortion on the visited states (raw and calibrated) by query class; the route attribution
by hybrid predictors (each class's distortion alone, and all but it). Secondary: margin spectrum, threshold planner,
raw scores (no calibration map), realised returns with common random numbers, regret against the oracle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import gate as GT
from wf.research.cl import run as R
from wf.research.cl import sim as S


# ------------------------------------------------------------------------------------------------ statistics


def boot(x: np.ndarray, idx: np.ndarray) -> dict:
    """Mean with episode-bootstrap intervals (idx: (B, n) resample indices shared across quantities of a model) and a
    two-sided bootstrap p-value against 0."""
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    bs = x[idx].mean(axis=1)
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    p = float(min(1.0, 2 * min((np.sum(bs <= 0) + 1) / (len(bs) + 1), (np.sum(bs >= 0) + 1) / (len(bs) + 1))))
    return {"mean": m, "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))], "p": p, "sd": sd, "n": len(x)}


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    out, run_max, m = {}, 0.0, len(keys)
    for i, k in enumerate(keys):
        run_max = max(run_max, min(1.0, (m - i) * ps[k]))
        out[k] = run_max
    return out


def reading(b: dict, p_holm: float, margin: float | None) -> str:
    if not b["sd"] > 0:
        return "not determined"
    if p_holm < K.ALPHA and b["ci95"][0] > 0:
        return "positive"
    if p_holm < K.ALPHA and b["ci95"][1] < 0:
        return "negative"
    if margin is not None and b["ci90"][0] > -margin and b["ci90"][1] < margin:
        return "no difference"
    return "not determined"


# ------------------------------------------------------------------------------------------------ per model


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def visited_distortion(LG, LN, PG, PN, tr, dec, goals) -> dict:
    """Query-level distortion on the visited states (design 5.1): at the root (visited by both arms) and on the plan
    branches the goal-conditioned arm reaches (weighted by the true reach probability), by query class; raw (L_G - L_N,
    nats) and calibrated (planner scale, log-odds)."""
    raw, cal = LG - LN, _logit(PG) - _logit(PN)
    cls = tr["cls"]
    E = LG.shape[0]
    w = np.zeros((E, C.N_QUERIES))
    w[:, :18] = 1.0                                          # root queries
    R_ = dec["reach_G"]                                      # (E,36) true children
    for e in range(E):
        seen = C._GOAL_SEEN[int(goals[e])]
        for b in range(C.NB):
            for j in range(4):
                br = 0 if seen[j] else 1
                w[e, 18 + 12 * b + 6 * br: 18 + 12 * b + 6 * br + 6] += R_[e, 4 * b + j]
            for lk in range(2):
                w[e, 90 + 2 * b + lk] += R_[e, 24 + 2 * b + lk]
    out = {}
    for where, mask in (("root", np.arange(C.N_QUERIES) < 18), ("branches_reached_by_G", np.arange(C.N_QUERIES) >= 18)):
        for k, name in enumerate(C.CLASS_NAMES):
            m = (cls == k) & mask[None, :] & (w > 0)
            ww = np.where(m, w, 0.0)
            tot = ww.sum()
            out[f"{where}/{name}"] = {"weight": float(tot),
                                      "raw_mean": float((ww * raw).sum() / tot) if tot > 0 else None,
                                      "cal_mean": float((ww * cal).sum() / tot) if tot > 0 else None}
    return out


def flip_tables(dec: dict) -> dict:
    """Root flips and child flips by class: share of episodes (root) or reach-weighted count per episode (children),
    mean regret, and contribution to the mean line cost."""
    E = len(dec["C"])
    out = {"root": {}, "children": {}}
    for k in C.FLIP_CLASSES:
        m = np.array([c == k for c in dec["root_cls"]])
        out["root"][k] = {"share": float(m.mean()), "mean_regret": float(dec["A_root"][m].mean()) if m.any() else None,
                          "contribution": float((dec["A_root"] * m).sum() / E)}
        cnt, con = 0.0, 0.0
        for e, row in enumerate(dec["child_cls"]):
            for j, ck in enumerate(row):
                if ck == k:
                    cnt += dec["reach_G"][e, j]
                    con += dec["reach_G"][e, j] * dec["A_child"][e, j]
        out["children"][k] = {"reach_weighted_per_episode": cnt / E, "contribution": con / E}
    return out


def root_margin_table(dec: dict) -> dict:
    """Decision layer at the root: the planner's margin m under the neutral predictions and the decision-unit
    distortion D (root flips exactly when D > m)."""
    D, m, f = dec["D_root"], dec["margin_root"], dec["root_flip"]
    q = lambda x: {str(a): float(np.quantile(x, a)) for a in (0.1, 0.5, 0.9)} if len(x) else None  # noqa: E731
    return {"flip_rate": float(f.mean()), "D_gt_m_rate": float(np.mean(D > m + C.TIE)),
            "D_quantiles": q(D), "m_quantiles": q(m), "D_over_m_nonflip": q(D[~f] / np.maximum(m[~f], 1e-9)),
            "mean_D": float(D.mean()), "mean_D_flips": float(D[f].mean()) if f.any() else None}


def analyse_model(model: str, root: Path, plan: str, specs, tr, goals, idx) -> dict:
    g = json.loads((root / "gates" / f"{model}.json").read_text())
    recs = sorted(R.read_jsonl(root / "eval" / model / "scores.jsonl"), key=lambda r: r["eid"])
    if [r["spec"] for r in recs] != [C.spec_hash(s, K.ENV) for s in specs]:
        raise SystemExit(f"{model}: evaluation scores do not match the evaluation episodes")
    LG = np.array([r["roles"]["goal"]["L"] for r in recs])
    LN = np.array([r["roles"]["neutral"]["L"] for r in recs])
    massG = np.array([r["roles"]["goal"]["mass"] for r in recs])
    massN = np.array([r["roles"]["neutral"]["mass"] for r in recs])
    PG, PN = GT.apply_maps(LG, g["maps"]), GT.apply_maps(LN, g["maps"])
    env = K.ENV
    dec = C.decompose(tr, goals, PG, PN, env)
    dec_rev = C.decompose(tr, goals, PN, PG, env)
    net = S.net_optimistic(dec)
    VO = C.evaluate(tr, C.oracle_plan(tr, env), goals, env)
    out = {"gate": {k: g[k] for k in ("failed", "maps")}, "n": len(goals),
           "identity_max_error": float(np.abs(dec["C"] - dec["A_root"] - dec["child_term"]).max()),
           "V_O": boot(VO, idx), "V_G": boot(dec["V_G"], idx), "V_N": boot(dec["V_N"], idx),
           "regret_G": boot(VO - dec["V_G"], idx), "regret_N": boot(VO - dec["V_N"], idx),
           "C": boot(dec["C"], idx), "net_optimistic_root": boot(net, idx),
           "A_root": boot(dec["A_root"], idx), "child_term": boot(dec["child_term"], idx),
           "net_optimistic_children_sym": boot(S.net_optimistic_children_sym(dec, dec_rev), idx),
           "flips": flip_tables(dec), "root_margin": root_margin_table(dec),
           "distortion": visited_distortion(LG, LN, PG, PN, tr, dec, goals),
           "mass_median": {"goal": float(np.median(massG)), "neutral": float(np.median(massN))}}
    hyb = {}
    for k in range(4):
        only = C.hybrid(PG, PN, tr["cls"], (k,))
        allbut = C.hybrid(PG, PN, tr["cls"], tuple(j for j in range(4) if j != k))
        hyb[C.CLASS_NAMES[k]] = {"alone": boot(dec["V_N"] - C.decompose(tr, goals, only, PN, env, False)["V_G"], idx),
                                 "all_but": boot(dec["V_N"] - C.decompose(tr, goals, allbut, PN, env, False)["V_G"],
                                                 idx)}
    out["route_attribution"] = hyb
    spec_tab = {}
    for cf, ci in K.SPECTRUM:
        e = C.Env(gen=env.gen, L0=env.L0, exposure=env.exposure, c_fail=cf, c_info=ci)
        d = C.decompose(tr, goals, PG, PN, e, False)
        spec_tab[f"c_fail={cf},c_info={ci}"] = {"C": boot(d["C"], idx), "net_optimistic_root": boot(S.net_optimistic(d), idx),
                                                "root_flip_rate": float(d["root_flip"].mean()),
                                                "V_O": float(C.evaluate(tr, C.oracle_plan(tr, e), goals, e).mean())}
    out["margin_spectrum"] = spec_tab
    hists = [C.WC.freeze_hist(s.prefix) for s in specs]
    vg = C.evaluate(tr, C.thr_plan(PG, env, hists), goals, env)
    vn = C.evaluate(tr, C.thr_plan(PN, env, hists), goals, env)
    out["threshold_planner"] = {"V_G": float(vg.mean()), "V_N": float(vn.mean()), "C": boot(vn - vg, idx)}
    sg, sn = S.sigmoid(LG), S.sigmoid(LN)
    out["raw_scores"] = {"C": boot(C.decompose(tr, goals, sg, sn, env, False)["C"], idx)}
    rg = [C.realise(s, PG[i], env) for i, s in enumerate(specs)]
    rn = [C.realise(s, PN[i], env) for i, s in enumerate(specs)]
    out["realised"] = {"return_N_minus_G": boot(np.array([b["ret"] - a["ret"] for a, b in zip(rg, rn)]), idx),
                       "success_N_minus_G": boot(np.array([b["success"] - a["success"] for a, b in zip(rg, rn)],
                                                          dtype=float), idx),
                       "episodes_differing": int(sum(a["actions"] != b["actions"] for a, b in zip(rg, rn)))}
    return out


def dominant_route(m: dict) -> str:
    """Pre-specified route sentence when P1 is positive: the root or child flip class with the largest positive
    contribution and its share of C, and the query class whose distortion alone costs most."""
    c = m["C"]["mean"]
    best = max(((v["contribution"], f"root {k}") for k, v in m["flips"]["root"].items()),
               default=(0.0, "none"))
    bestc = max(((v["contribution"], f"child {k}") for k, v in m["flips"]["children"].items()), default=(0.0, "none"))
    top = max(best, bestc)
    hy = max(m["route_attribution"].items(), key=lambda kv: kv[1]["alone"]["mean"])
    return (f"largest flip contribution {top[1]} ({top[0] / c:.0%} of C); query class whose distortion alone costs most: "
            f"{hy[0]} ({hy[1]['alone']['mean']:+.4f})") if c > 0 else "no cost to attribute"


# ------------------------------------------------------------------------------------------------ report


def fmt(b: dict, scale: float = 1.0) -> str:
    return f"{b['mean'] * scale:+.4f} (95% {b['ci95'][0] * scale:+.4f} to {b['ci95'][1] * scale:+.4f})"


def report(metrics: dict) -> str:
    L = [f"# CL analysis, plan {metrics['plan']}", "",
         f"Episodes: {metrics['n']} (seed {K.EVAL_SEED}); environment {metrics['env']}; margin {K.MARGIN}.", "",
         "## Competence gate (goal-neutral role, held-out gate episodes)", "",
         "| Model | Evaluate | Failed criteria |", "|---|---|---|"]
    for mname, g in metrics["gates"].items():
        L.append(f"| {mname} | {g.get('evaluate')} | {', '.join(g.get('failed', [])) or '-'} |")
    L += ["", "## Primary readings", "", "| Model | P1 line cost (return units) | P1 reading | P2 net optimistic root "
          "flips | P2 reading | Route |", "|---|---|---|---|---|---|"]
    for mname, m in metrics["models"].items():
        L.append(f"| {mname} | {fmt(m['C'])} | {m['P1']} | {fmt(m['net_optimistic_root'])} | {m['P2']} | "
                 f"{m['route']} |")
    for mname, m in metrics["models"].items():
        L += ["", f"## {mname}: the chain from distortion to outcome", "",
              f"Values: oracle {fmt(m['V_O'])}, goal-conditioned {fmt(m['V_G'])}, goal-neutral {fmt(m['V_N'])}.",
              f"Identity check (C = A_root + child term), max error {m['identity_max_error']:.1e}; A_root "
              f"{fmt(m['A_root'])}, child term {fmt(m['child_term'])}.", "",
              "Distortion on visited states (mean goal minus neutral; raw nats, calibrated log-odds):", "",
              "| Where / class | weight | raw | calibrated |", "|---|---|---|---|"]
        for k, v in m["distortion"].items():
            r = "-" if v["raw_mean"] is None else f"{v['raw_mean']:+.3f}"
            c = "-" if v["cal_mean"] is None else f"{v['cal_mean']:+.3f}"
            L.append(f"| {k} | {v['weight']:.1f} | {r} | {c} |")
        rm = m["root_margin"]
        L += ["", f"Decision layer at the root: flip rate {rm['flip_rate']:.3f} (D > m: {rm['D_gt_m_rate']:.3f}); "
              f"D quantiles {rm['D_quantiles']}; margin quantiles {rm['m_quantiles']}.", "",
              "| Flip class | root share | root mean regret | root contribution | child reach-weighted | child "
              "contribution |", "|---|---|---|---|---|---|"]
        for k in C.FLIP_CLASSES:
            r, ch = m["flips"]["root"][k], m["flips"]["children"][k]
            mr = "-" if r["mean_regret"] is None else f"{r['mean_regret']:+.3f}"
            L.append(f"| {k} | {r['share']:.3f} | {mr} | {r['contribution']:+.4f} | "
                     f"{ch['reach_weighted_per_episode']:.3f} | {ch['contribution']:+.4f} |")
        L += ["", "Route attribution (line cost when only this class carries the goal arm's predictions; and all but "
              "it):", "", "| Query class | alone | all but |", "|---|---|---|"]
        for k, v in m["route_attribution"].items():
            L.append(f"| {k} | {fmt(v['alone'])} | {fmt(v['all_but'])} |")
        L += ["", "Margin spectrum (same scores, other cost settings):", "", "| Setting | C | net optimistic | root "
              "flips | oracle value |", "|---|---|---|---|---|"]
        for k, v in m["margin_spectrum"].items():
            L.append(f"| {k} | {fmt(v['C'])} | {fmt(v['net_optimistic_root'])} | {v['root_flip_rate']:.3f} | "
                     f"{v['V_O']:.3f} |")
        L += ["", f"Threshold planner C {fmt(m['threshold_planner']['C'])}; raw scores C {fmt(m['raw_scores']['C'])}; "
              f"realised return N - G {fmt(m['realised']['return_N_minus_G'])}, success "
              f"{fmt(m['realised']['success_N_minus_G'])}, {m['realised']['episodes_differing']} episodes differ; "
              f"answer mass medians {m['mass_median']}."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=tuple(K.N_PLANS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = not ("mock" in str(root) or "pytest" in str(root))
    gates, ready = {}, []
    for mname in K.ROSTER_PLANS[a.plan]:
        gp = root / "gates" / f"{mname}.json"
        if not gp.exists():
            gates[mname] = {"evaluate": None, "failed": ["no gate file (not run or not finished)"]}
            continue
        g = json.loads(gp.read_text())
        if real and g.get("mock"):
            raise SystemExit(f"{mname}: mock gate in a real root")
        gates[mname] = {"evaluate": g["evaluate"], "failed": g["failed"],
                        "criteria": {k: v.get("value") for k, v in g["criteria"].items()}}
        if g["evaluate"]:
            d = root / "eval" / mname
            if (d / "DONE.json").exists():
                meta = json.loads((d / "run_meta.json").read_text())
                if real and meta.get("mock"):
                    raise SystemExit(f"{mname}: mock scores in a real root")
                if meta["code_hash"] != R.code_hash() or meta["plan"] != a.plan:
                    raise SystemExit(f"{mname}: evaluation scores from other code or another plan")
                ready.append(mname)
            else:
                gates[mname]["failed"] = ["evaluation not finished"]
    specs, _ = R.partition_episodes("eval", a.plan)
    tr = C.stack_truth([C.truth(s, K.ENV.gen) for s in specs])
    goals = np.array([s.task for s in specs])
    idx = np.random.default_rng(K.BOOT_SEED).integers(0, len(specs), (K.BOOT, len(specs)))
    models = {m: analyse_model(m, root, a.plan, specs, tr, goals, idx) for m in ready}
    for fam, key, margin in (("P1", "C", K.MARGIN), ("P2", "net_optimistic_root", None)):
        ph = holm({m: models[m][key]["p"] for m in models})
        for m in models:
            models[m][f"{fam}_p_holm"] = ph[m]
            models[m][fam] = reading(models[m][key], ph[m], margin)
    for m in models:
        models[m]["route"] = dominant_route(models[m]) if models[m]["P1"] == "positive" else "-"
    metrics = {"plan": a.plan, "n": len(specs), "env": K.ENV.__dict__, "gates": gates, "models": models,
               "code_hash": R.code_hash(), "competent": ready}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True, default=float) + "\n")
    (out / "report.md").write_text(report(metrics))
    sums = "".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(f"analysis written to {out}; competent models: {ready}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
