"""CL analysis (notes/research/CL_design.md, section 5): the pre-specified chain from distortion to decisions to outcome,
per competent model, on the evaluation episodes.

    python -m wf.research.cl.analysis --root DIR --plan minimal|expanded --out DIR/analysis_<plan>

Inputs: DIR/gates/<model>.json (maps and gate) and DIR/eval/<model>/ (DONE.json, scores.jsonl) for every model of the
plan; the exact quantities are recomputed here from the episode seeds. Outputs: metrics.json, report.md, SHA256SUMS.

Primary readings per model (Holm across the plan's family: every model whose gate file says evaluate; a member
without finished evaluation scores counts with p = 1 and makes the analysis PROVISIONAL unless it is declared lost in
DIR/lost_<plan>.json after its one resubmission; the analysis of record is the first non-provisional one):
  P1  line cost C = V_N - V_G of the VOI planner, exact expected return, primary cost setting: 'positive' (cost),
      'negative' (benefit), 'no difference' (90% interval inside +-MARGIN, or no episode's value changed at all) or
      'not determined';
  P2  net commit optimism at the handover state (goal-conditioned commits where neutral does not, minus the mirror
      image): 'positive', 'negative' or 'not determined'.
Pre-specified decomposition (P3, estimates with intervals, no test), every part symmetrised over the two arms so that
it has mean zero with no distortion (core.decompose_sym; review finding 1): root and later-decision parts of C; flip
pairs (a class and its mirror) with their contributions and directional rates; the symmetrised decision-unit distortion
at the handover state; the query-level distortion at the handover state and, half each, on the branches each arm
reaches; the route attribution by hybrid predictors. Secondary: C under role-specific calibration maps (the cost that
survives recalibrating the goal role on its own gate-fit scores; review finding 3), margin spectrum, threshold planner,
raw scores, realised returns with common random numbers, regret against the oracle, and the numerical noise between
two batch compositions beside the distortion. A model whose evaluation-path agreement check fails is reported as not
assessable and enters the Holm family with p = 1.
"""
from __future__ import annotations

import argparse
import dataclasses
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
    """Zero spread: 'no difference' for P1 when the mean is 0 (no episode's value changed; review finding 12), else
    'not determined'."""
    if not b["sd"] > 0:
        return "no difference" if (margin is not None and b["mean"] == 0.0) else "not determined"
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


def _branch_weights(reach: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(E,102) weights of the branch queries by the true probability of reaching each branch (reach (E,36))."""
    E = reach.shape[0]
    w = np.zeros((E, C.N_QUERIES))
    for e in range(E):
        seen = C._GOAL_SEEN[int(goals[e])]
        for b in range(C.NB):
            for j in range(4):
                br = 0 if seen[j] else 1
                w[e, 18 + 12 * b + 6 * br: 18 + 12 * b + 6 * br + 6] += reach[e, 4 * b + j]
            for lk in range(2):
                w[e, 90 + 2 * b + lk] += reach[e, 24 + 2 * b + lk]
    return w


def visited_distortion(LG, LN, PG, PN, tr, sym, goals) -> dict:
    """Query-level distortion on the visited states (design 5.1), by query class; raw (L_G - L_N, nats) and calibrated
    (planner scale, log-odds). 'root': the handover state, visited by both arms (primary). 'branches': the plan
    branches each arm reaches, half weight each (a branch reached by one arm alone is selected on that arm's own
    predictions; review finding 1)."""
    raw, cal = LG - LN, _logit(PG) - _logit(PN)
    cls = tr["cls"]
    E = LG.shape[0]
    wr = np.zeros((E, C.N_QUERIES))
    wr[:, :18] = 1.0
    wb = 0.5 * (_branch_weights(sym["dec"]["reach_G"], goals) + _branch_weights(sym["rev"]["reach_G"], goals))
    out = {}
    for where, w in (("root", wr), ("branches", wb)):
        for k, name in enumerate(C.CLASS_NAMES):
            ww = np.where(cls == k, w, 0.0)
            tot = ww.sum()
            out[f"{where}/{name}"] = {"weight": float(tot),
                                      "raw_mean": float((ww * raw).sum() / tot) if tot > 0 else None,
                                      "cal_mean": float((ww * cal).sum() / tot) if tot > 0 else None}
    return out


def pair_tables(sym: dict, idx: np.ndarray) -> dict:
    """Per flip pair: symmetrised contributions to C (handover and later decisions, with intervals) and the
    directional rates (how often the goal-conditioned arm is on each side of the disagreement)."""
    out = {}
    for name, ks in C.PAIRS.items():
        pr = sym["pairs"][name]
        out[name] = {"root": boot(pr["root"], idx), "child": boot(pr["child"], idx),
                     "total": boot(pr["root"] + pr["child"], idx),
                     "rates": {k: {"root": float(sym["classes"][k]["root_rate"].mean()),
                                   "child": float(sym["classes"][k]["child_rate"].mean())} for k in ks}}
    return out


def root_margin_table(sym: dict, idx: np.ndarray) -> dict:
    """Decision layer at the handover state. m: the neutral arm's margin to the goal arm's best alternative; D: the
    distortion projected on that decision; the arms flip exactly when D > m (an identity: D - m = Q_G(a') - Q_G(a_N),
    reported as a description of how far decisions were from switching, not as a test). D itself is selected on the
    goal arm's noise; the symmetrised D_sym = (D - D_rev) / 2 has mean zero with no distortion and is the reported
    distortion-in-decision-units."""
    dec = sym["dec"]
    D, m, f = dec["D_root"], dec["margin_root"], dec["root_flip"]
    q = lambda x: {str(a): float(np.quantile(x, a)) for a in (0.1, 0.5, 0.9)} if len(x) else None  # noqa: E731
    return {"flip_rate": float(f.mean()), "flip_rate_rev": float(sym["rev"]["root_flip"].mean()),
            "D_sym": boot(sym["D_sym"], idx), "m_quantiles": q(m), "D_quantiles_descriptive": q(D),
            "D_over_m_nonflip_descriptive": q(D[~f] / np.maximum(m[~f], 1e-9))}


def role_maps(root: Path, model: str, base_maps: dict) -> dict | None:
    """Goal-role calibration maps fitted on the goal role's scores of the gate-fit episodes (partition gate_goal), or
    None if those scores are absent (review finding 3)."""
    d = root / "gate_goal" / model
    if not (d / "DONE.json").exists():
        return None
    specs, _ = R.partition_episodes("gate_goal", None)
    recs = sorted(R.read_jsonl(d / "scores.jsonl"), key=lambda r: r["eid"])
    if [r["spec"] for r in recs] != [C.spec_hash(s, K.ENV) for s in specs]:
        raise SystemExit(f"{model}: gate_goal scores do not match the gate-fit episodes")
    L = np.array([r["roles"]["goal"]["L"] for r in recs])
    p = np.stack([C.truth(s, K.ENV.gen).pred for s in specs])
    km = GT.kind_mask()
    return {k: GT.fit_map(L[:, km[k]].ravel(), p[:, km[k]].ravel()) for k in GT.KINDS}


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
    sym = C.decompose_sym(tr, goals, PG, PN, env)
    dec = sym["dec"]
    net = S.net_optimistic(dec)
    VO = C.evaluate(tr, C.oracle_plan(tr, env), goals, env)
    out = {"gate": {k: g[k] for k in ("failed", "maps")}, "n": len(goals),
           "identity_max_error": float(max(np.abs(dec["C"] - dec["A_root"] - dec["child_term"]).max(),
                                           np.abs(sym["C"] - sym["root"] - sym["child"]).max())),
           "V_O": boot(VO, idx), "V_G": boot(dec["V_G"], idx), "V_N": boot(dec["V_N"], idx),
           "regret_G": boot(VO - dec["V_G"], idx), "regret_N": boot(VO - dec["V_N"], idx),
           "C": boot(dec["C"], idx), "net_optimistic_root": boot(net, idx),
           "root_part": boot(sym["root"], idx), "later_part": boot(sym["child"], idx),
           "goal_view_unsymmetrised": {"A_root": boot(dec["A_root"], idx), "child_term": boot(dec["child_term"], idx)},
           "net_optimistic_children_sym": boot(S.net_optimistic_children_sym(dec, sym["rev"]), idx),
           "pairs": pair_tables(sym, idx), "root_margin": root_margin_table(sym, idx),
           "distortion": visited_distortion(LG, LN, PG, PN, tr, sym, goals),
           "mass_median": {"goal": float(np.median(massG)), "neutral": float(np.median(massN))}}
    nn = root / "eval" / model / "numerical_noise.json"
    out["numerical_noise"] = json.loads(nn.read_text()) if nn.exists() else None
    hyb = {}
    for k in range(4):
        only = C.hybrid(PG, PN, tr["cls"], (k,))
        allbut = C.hybrid(PG, PN, tr["cls"], tuple(j for j in range(4) if j != k))
        hyb[C.CLASS_NAMES[k]] = {"alone": boot(dec["V_N"] - C.decompose(tr, goals, only, PN, env, False)["V_G"], idx),
                                 "all_but": boot(dec["V_N"] - C.decompose(tr, goals, allbut, PN, env, False)["V_G"],
                                                 idx)}
    out["route_attribution"] = hyb
    gm = role_maps(root, model, g["maps"])
    if gm is not None:
        PGr = GT.apply_maps(LG, gm)
        out["role_specific_maps"] = {"maps_goal": gm, "C": boot(C.decompose(tr, goals, PGr, PN, env, False)["C"], idx)}
    else:
        out["role_specific_maps"] = None
    spec_tab = {}
    for cf, ci in K.SPECTRUM:
        e = dataclasses.replace(env, c_fail=cf, c_info=ci)
        d = C.decompose(tr, goals, PG, PN, e, False)
        spec_tab[f"c_fail={cf},c_info={ci}"] = {"C": boot(d["C"], idx),
                                                "net_optimistic_root": boot(S.net_optimistic(d), idx),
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
    """Pre-specified route sentence when P1 is positive: the flip pair with the largest symmetrised contribution and its
    share of C (with the goal arm's direction in that pair), and the query class whose distortion alone costs most."""
    c = m["C"]["mean"]
    if not c > 0:
        return "no cost to attribute"
    name, v = max(m["pairs"].items(), key=lambda kv: kv[1]["total"]["mean"])
    rates = ", ".join(f"{k} {r['root']:.3f}" for k, r in v["rates"].items())
    hy = max(m["route_attribution"].items(), key=lambda kv: kv[1]["alone"]["mean"])
    return (f"largest flip pair {name} ({v['total']['mean'] / c:.0%} of C; handover rates {rates}); query class whose "
            f"distortion alone costs most: {hy[0]} ({hy[1]['alone']['mean']:+.4f})")


# ------------------------------------------------------------------------------------------------ report


def fmt(b: dict | None, scale: float = 1.0) -> str:
    if b is None:
        return "-"
    return f"{b['mean'] * scale:+.4f} (95% {b['ci95'][0] * scale:+.4f} to {b['ci95'][1] * scale:+.4f})"


def report(metrics: dict) -> str:
    L = [f"# CL analysis, plan {metrics['plan']}" + (" (PROVISIONAL)" if metrics["provisional"] else ""), "",
         f"Episodes: {metrics['n']} (seed {K.EVAL_SEED}); environment {metrics['env']}; margin {K.MARGIN}. Holm family: "
         f"{metrics['family']}; lost: {metrics['lost']}; missing: {metrics['missing']}.", "",
         "## Competence gate (goal-neutral role, held-out gate episodes)", "",
         "| Model | Evaluate | Failed criteria |", "|---|---|---|"]
    for mname, g in metrics["gates"].items():
        L.append(f"| {mname} | {g.get('evaluate')} | {', '.join(g.get('failed', [])) or '-'} |")
    L += ["", "## Primary readings", "", "| Model | P1 line cost (return units) | P1 reading | P2 net commit optimism "
          "| P2 reading | Route |", "|---|---|---|---|---|---|"]
    for mname, r in metrics["readings"].items():
        m = metrics["models"].get(mname)
        if m is None:
            L.append(f"| {mname} | - | {r['P1']} | - | {r['P2']} | - |")
            continue
        L.append(f"| {mname} | {fmt(m['C'])} | {r['P1']} | {fmt(m['net_optimistic_root'])} | {r['P2']} | "
                 f"{m['route']} |")
    for mname, m in metrics["models"].items():
        rs = m["role_specific_maps"]
        L += ["", f"## {mname}: the chain from distortion to outcome", "",
              f"Values: oracle {fmt(m['V_O'])}, goal-conditioned {fmt(m['V_G'])}, goal-neutral {fmt(m['V_N'])}.",
              f"C = handover part {fmt(m['root_part'])} + later-decision part {fmt(m['later_part'])} (symmetrised; "
              f"identity error {m['identity_max_error']:.1e}).",
              f"C under role-specific calibration maps: {fmt(rs['C']) if rs else 'not available'}.",
              f"Numerical noise between batch compositions: {m['numerical_noise']}.", "",
              "Distortion (mean goal minus neutral; raw nats, calibrated log-odds):", "",
              "| Where / class | weight | raw | calibrated |", "|---|---|---|---|"]
        for k, v in m["distortion"].items():
            r = "-" if v["raw_mean"] is None else f"{v['raw_mean']:+.3f}"
            c = "-" if v["cal_mean"] is None else f"{v['cal_mean']:+.3f}"
            L.append(f"| {k} | {v['weight']:.1f} | {r} | {c} |")
        rm = m["root_margin"]
        L += ["", f"Decision layer at the handover state: flip rate {rm['flip_rate']:.3f}; symmetrised decision-unit "
              f"distortion D_sym {fmt(rm['D_sym'])}; neutral margins {rm['m_quantiles']}.", "",
              "| Flip pair | handover part | later part | total | goal-arm side rates (handover) |", "|---|---|---|---|---|"]
        for k, v in m["pairs"].items():
            rates = "; ".join(f"{a} {b['root']:.3f}" for a, b in v["rates"].items())
            L.append(f"| {k} | {fmt(v['root'])} | {fmt(v['child'])} | {fmt(v['total'])} | {rates} |")
        L += ["", "Route attribution (line cost when only this class carries the goal arm's predictions; and all but "
              "it):", "", "| Query class | alone | all but |", "|---|---|---|"]
        for k, v in m["route_attribution"].items():
            L.append(f"| {k} | {fmt(v['alone'])} | {fmt(v['all_but'])} |")
        L += ["", "Margin spectrum (same scores, other cost settings):", "", "| Setting | C | net commit optimism | "
              "handover flips | oracle value |", "|---|---|---|---|---|"]
        for k, v in m["margin_spectrum"].items():
            L.append(f"| {k} | {fmt(v['C'])} | {fmt(v['net_optimistic_root'])} | {v['root_flip_rate']:.3f} | "
                     f"{v['V_O']:.3f} |")
        L += ["", f"Threshold planner C {fmt(m['threshold_planner']['C'])}; raw scores C {fmt(m['raw_scores']['C'])}; "
              f"realised return N - G {fmt(m['realised']['return_N_minus_G'])}, success "
              f"{fmt(m['realised']['success_N_minus_G'])}, {m['realised']['episodes_differing']} episodes differ; "
              f"answer mass medians {m['mass_median']}."]
    return "\n".join(L) + "\n"


def agreement_ok(d: Path) -> bool:
    a = d / "agreement.json"
    if not a.exists():
        return False
    v = json.loads(a.read_text())
    return v["spearman"] >= K.AGREEMENT["spearman_min"] and v["median_abs"] <= K.AGREEMENT["median_abs_max"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=tuple(K.N_PLANS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = not ("mock" in str(root) or "pytest" in str(root))
    lost_p = root / f"lost_{a.plan}.json"
    lost = json.loads(lost_p.read_text())["models"] if lost_p.exists() else []
    gates, family, ready, missing, unassessable = {}, [], [], [], []
    for mname in K.ROSTER_PLANS[a.plan]:
        gp = root / "gates" / f"{mname}.json"
        if not gp.exists():
            gates[mname] = {"evaluate": None, "failed": ["no gate file (not run or not finished)"]}
            continue
        g = json.loads(gp.read_text())
        if real and g.get("mock"):
            raise SystemExit(f"{mname}: mock gate in a real root")
        gates[mname] = {"evaluate": g["evaluate"], "failed": g["failed"],
                        "criteria": {k: v.get("value") for k, v in g["criteria"].items()},
                        "auc_ci95": g.get("auc_ci95")}
        if not g["evaluate"]:
            continue
        family.append(mname)                       # the Holm family: every model the gate sends to evaluation
        d = root / "eval" / mname
        if not (d / "DONE.json").exists():
            missing.append(mname)
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        if real and meta.get("mock"):
            raise SystemExit(f"{mname}: mock scores in a real root")
        if meta["code_hash"] != R.code_hash() or meta["plan"] != a.plan:
            raise SystemExit(f"{mname}: evaluation scores from other code or another plan")
        if not agreement_ok(d):
            unassessable.append(mname)
            continue
        ready.append(mname)
    specs, _ = R.partition_episodes("eval", a.plan)
    tr = C.stack_truth([C.truth(s, K.ENV.gen) for s in specs])
    goals = np.array([s.task for s in specs])
    idx = np.random.default_rng(K.BOOT_SEED).integers(0, len(specs), (K.BOOT, len(specs)))
    models = {m: analyse_model(m, root, a.plan, specs, tr, goals, idx) for m in ready}
    readings = {m: {} for m in family}
    for fam, key, margin in (("P1", "C", K.MARGIN), ("P2", "net_optimistic_root", None)):
        ph = holm({m: (models[m][key]["p"] if m in models else 1.0) for m in family})
        for m in family:
            if m in models:
                readings[m][fam] = reading(models[m][key], ph[m], margin)
                readings[m][f"{fam}_p_holm"] = ph[m]
            else:
                readings[m][fam] = "not assessable (agreement)" if m in unassessable else \
                    ("lost" if m in lost else "missing")
                readings[m][f"{fam}_p_holm"] = 1.0
    for m in models:
        models[m]["route"] = dominant_route(models[m]) if readings[m]["P1"] == "positive" else "-"
    provisional = any(m not in lost for m in missing)
    metrics = {"plan": a.plan, "n": len(specs), "env": K.ENV.__dict__, "gates": gates, "models": models,
               "readings": readings, "family": family, "missing": missing, "lost": lost,
               "unassessable": unassessable, "provisional": provisional, "code_hash": R.code_hash()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True, default=float) + "\n")
    (out / "report.md").write_text(report(metrics))
    sums = "".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(f"analysis written to {out}; family {family}; analysed {ready}; provisional={provisional}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
