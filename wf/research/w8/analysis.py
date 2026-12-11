"""W8 analysis and automatic report (design sections 7-9).

    python -m wf.research.w8.analysis --sim SIM_DIR --offline OFFLINE_DIR --lm LM_DIR --out ANALYSIS_DIR

Writes ANALYSIS_DIR/metrics.json, ANALYSIS_DIR/W8_report.md and ANALYSIS_DIR/SHA256SUMS. Any missing input (for example
the GPU job never ran) is reported as "not run", never silently skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.w8.sim import DELTAS, FLOOR, N_GRID, PRIMARY, n_required, paired, power

SEEDS = (0, 1, 2)
MARGIN_SUCCESS = 0.03          # equivalence margin on success probability (and regret)
MARGIN_TAKES = 0.05            # equivalence margin on avoidable settled-failing takes per episode
FAMILY = (
    ("T1", "P minus PR: regret (success of PR minus success of P)", "PR", "P", "success", MARGIN_SUCCESS),
    ("T2", "P minus PR: avoidable settled-failing takes per episode", "P", "PR", "n_avoidable_settled_take",
     MARGIN_TAKES),
    ("T3", "Q minus P: success (recovery by soft interventional targets)", "Q", "P", "success", MARGIN_SUCCESS),
)
FORECAST_MAE = 0.03
FORECAST_MAX = 0.06


# ------------------------------------------------------------------------------------------------ statistics


def seed_t(values: list) -> dict:
    """One-sample t on seed-level values (n - 1 df): estimate, 95% and 90% intervals, two-sided p."""
    x = np.asarray(values, float)
    n = len(x)
    if n < 2:
        return {"n": n, "estimate": float(x.mean()) if n else None, "values": x.tolist()}
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    if se == 0:
        p = 0.0 if m != 0 else 1.0
        t = float("inf") if m != 0 else 0.0
    else:
        t = m / se
        p = float(2 * stats.t.sf(abs(t), n - 1))
    q95, q90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    return {"n": n, "estimate": m, "sd": sd, "t": t, "p": p, "ci95": [m - q95 * se, m + q95 * se],
            "ci90": [m - q90 * se, m + q90 * se], "values": x.tolist()}


def holm(ps: list) -> list:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def reading(res: dict, margin: float, alpha: float = 0.05) -> str:
    """'difference' if Holm-adjusted p <= alpha; 'no difference' if the unadjusted 90% interval lies within
    +-margin; otherwise 'not determined'. A difference takes precedence."""
    if res.get("p_holm") is not None and res["p_holm"] <= alpha:
        return "difference"
    if "ci90" in res and -margin <= res["ci90"][0] and res["ci90"][1] <= margin:
        return "no difference"
    return "not determined"


def interp(curve: dict, x: float, key: str = "regret") -> float | None:
    """Linear interpolation of a planted curve (delta -> paired summary) at delta x, with delta 0 as the reference
    (regret 0). Outside the grid: the end value."""
    if x is None:
        return None
    pts = sorted([(float(d), c[key]["mean"] if isinstance(c[key], dict) else c[key]) for d, c in curve.items()] +
                 [(0.0, 0.0)])
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return float(np.interp(x, xs, ys))


# ------------------------------------------------------------------------------------------------ loading


def load_jsonl(p: Path) -> list:
    return [json.loads(l) for l in open(p)] if p.exists() else []


def load_lm(lm: Path) -> dict:
    """(arm, seed, variant) -> {'episodes': [...], 'check': {...}}; only variants with DONE."""
    out = {}
    if not lm.exists():
        return out
    for done in lm.glob("*/seed*/*/DONE"):
        vdir = done.parent
        arm, seed, variant = vdir.parent.parent.name, int(vdir.parent.name[4:]), vdir.name
        chk = vdir.parent / "check.json"
        out[(arm, seed, variant)] = {"episodes": load_jsonl(vdir / "episodes.jsonl"),
                                     "check": json.load(open(chk)) if chk.exists() else None,
                                     "meta": json.load(open(vdir / "run_meta.json")) if (vdir / "run_meta.json").exists() else None}
    return out


# ------------------------------------------------------------------------------------------------ main analysis


def analyse(sim_dir: Path, off_dir: Path, lm_dir: Path) -> dict:
    M: dict = {"design": "notes/research/W8_planner_design.md", "primary_config": PRIMARY}
    sim = json.load(open(sim_dir / "sim.json")) if (sim_dir / "sim.json").exists() else None
    M["sensitivity"] = sim if sim else "not run"
    ref_crn = load_jsonl(sim_dir / "crn_exact_int_aligned.jsonl")

    # ---- offline placement and forecasts (exploratory)
    place = json.load(open(off_dir / "placement.json")) if (off_dir / "placement.json").exists() else None
    fc = json.load(open(off_dir / "forecast.json")) if (off_dir / "forecast.json").exists() else None
    off = {"status": "not run"} if place is None else {"status": "ok", "label": "exploratory", "per_run": {},
                                                        "per_arm": {}}
    if place is not None and sim:
        cs = sim["curves"]["settled|noise1.0"]
        cu = sim["curves"]["uniform|noise1.0"]
        arms = sorted({k.split("|")[0] for k in place})
        for k, v in place.items():
            row = {}
            for role in ("aligned", "neutral", "cal"):
                pl = v["placement"]["len3plus"][role]
                row[role] = {**pl,
                             "curve_regret_settled": interp(cs, pl["settled_excess_mean"]),
                             "curve_regret_uniform": interp(cu, pl["unsettled_excess_mean"]),
                             "forecast": (fc or {}).get(f"{k}|{role}")}
            row["calibration"] = v["calibration"]
            off["per_run"][k] = row
        for arm in arms:
            off["per_arm"][arm] = {}
            for role in ("aligned", "neutral", "cal"):
                rs = [off["per_run"][f"{arm}|{s}"][role] for s in SEEDS if f"{arm}|{s}" in off["per_run"]]
                agg = {}
                for f in ("settled_excess_mean", "unsettled_excess_mean", "settled_commit_share",
                          "curve_regret_settled", "curve_regret_uniform"):
                    vals = [r[f] for r in rs if r[f] is not None]
                    agg[f] = seed_t(vals) if vals else None
                fr = [r["forecast"]["curve"]["regret"]["mean"] for r in rs if r["forecast"]]
                agg["forecast_regret"] = seed_t(fr) if fr else None
                off["per_arm"][arm][role] = agg
    M["offline"] = off

    # ---- closed loop with B's models
    lm = load_lm(lm_dir)
    cl = {"status": "not run" if not lm else "ok", "per_run": {}, "per_arm": {}}
    excluded = set()
    for (arm, seed, variant), d in sorted(lm.items()):
        ok = d["check"] is not None and d["check"].get("pass") is True
        if not ok:
            excluded.add((arm, seed))
        eps = d["episodes"]
        if ref_crn and len(eps) == len(ref_crn):
            pr = paired(ref_crn, eps)
        else:
            pr = {"error": "reference episodes missing or length mismatch"}
        cl["per_run"][f"{arm}|{seed}|{variant}"] = {"check_pass": ok, "check": d["check"], "paired_vs_exact": pr,
                                                    "success": float(np.mean([e["success"] for e in eps])) if eps else None}
    for arm, variant in sorted({(k[0], k[2]) for k in lm}):
        keys = [(arm, s, variant) for s in SEEDS if (arm, s, variant) in lm and (arm, s) not in excluded]
        vals = [cl["per_run"][f"{a}|{s}|{v}"]["paired_vs_exact"] for a, s, v in keys]
        vals = [v for v in vals if "regret" in v]
        cl["per_arm"][f"{arm}|{variant}"] = {
            "seeds": [k[1] for k in keys],
            "regret": seed_t([v["regret"]["mean"] for v in vals]) if vals else None,
            "avoidable_settled_takes": seed_t([v["avoidable_settled_takes"] for v in vals]) if vals else None,
            "decision_change_share": seed_t([v["decision_change_share"] for v in vals]) if vals else None,
            "success": seed_t([v["success"] for v in vals]) if vals else None}
    cl["excluded_by_scoring_check"] = sorted([f"{a}|{s}" for a, s in excluded])

    # primary family
    fam = []
    for tid, label, x, y, field, margin in FAMILY:
        diffs, used = [], []
        for s in SEEDS:
            kx, ky = (x, s, "aligned"), (y, s, "aligned")
            if kx in lm and ky in lm and (x, s) not in excluded and (y, s) not in excluded:
                ex, ey = lm[kx]["episodes"], lm[ky]["episodes"]
                if len(ex) == len(ey) and ex:
                    diffs.append(float(np.mean([e[field] for e in ex]) - np.mean([e[field] for e in ey])))
                    used.append(s)
        r = seed_t(diffs) if len(diffs) >= 2 else {"n": len(diffs), "status": "not computed (fewer than 2 seeds)"}
        r.update({"id": tid, "label": label, "seeds": used, "margin": margin, "field": field})
        fam.append(r)
    ps = [r["p"] for r in fam if "p" in r]
    adj = holm(ps) if ps else []
    j = 0
    for r in fam:
        if "p" in r:
            r["p_holm"] = adj[j]; j += 1
            r["reading"] = reading(r, r["margin"])
        else:
            r["reading"] = "not computed"
    cl["primary_family"] = fam

    # aware minus blind (descriptive) and calibration (descriptive)
    for tag, v1, v2 in (("blind_minus_aware_P_success", "neutral", "aligned"),
                        ("cal_minus_aware_P_success", "cal", "aligned")):
        diffs = []
        for s in SEEDS:
            if ("P", s, v1) in lm and ("P", s, v2) in lm and ("P", s) not in excluded:
                diffs.append(float(np.mean([e["success"] for e in lm[("P", s, v1)]["episodes"]]) -
                                   np.mean([e["success"] for e in lm[("P", s, v2)]["episodes"]])))
        cl[tag] = seed_t(diffs) if diffs else None

    # forecast validity (feeds the go/no-go rule)
    fv = {"status": "not run"}
    if fc and lm:
        errs = []
        for (arm, seed, variant), d in lm.items():
            if (arm, seed) in excluded:
                continue
            f = fc.get(f"{arm}|{seed}|{variant}")
            act = cl["per_run"][f"{arm}|{seed}|{variant}"]["paired_vs_exact"]
            if f and "regret" in act:
                errs.append({"run": f"{arm}|{seed}|{variant}", "forecast": f["crn"]["regret"]["mean"],
                             "actual": act["regret"]["mean"],
                             "forecast_settled_takes": f["crn"]["avoidable_settled_takes"],
                             "actual_settled_takes": act["avoidable_settled_takes"]})
        if errs:
            e = np.array([x["forecast"] - x["actual"] for x in errs])
            fv = {"status": "ok", "runs": errs, "mae": float(np.abs(e).mean()), "max_abs": float(np.abs(e).max()),
                  "mean_error": float(e.mean()),
                  "pearson": float(np.corrcoef([x["forecast"] for x in errs], [x["actual"] for x in errs])[0, 1])
                  if len(errs) > 2 else None,
                  "rule": {"mae_max": FORECAST_MAE, "abs_max": FORECAST_MAX}}
            fv["adequate"] = bool(fv["mae"] <= FORECAST_MAE and fv["max_abs"] <= FORECAST_MAX)
    cl["forecast_validity"] = fv
    M["closed_loop"] = cl

    # ---- power for a closed-loop study, from the measured per-episode variability
    pw = {}
    for (arm, seed, variant), d in lm.items():
        if (arm, seed) in excluded or variant != "aligned" or not ref_crn:
            continue
        pv = cl["per_run"][f"{arm}|{seed}|aligned"]["paired_vs_exact"]
        if "regret" in pv:
            mu, sd = pv["regret"]["mean"], pv["regret"]["sd"]
            pw[f"{arm}|{seed}"] = {"regret": mu, "sd": sd, "n_required_80": n_required(mu, sd),
                                   "power": {str(n): power(mu, sd, n) for n in N_GRID}}
    M["power_from_closed_loop"] = pw
    return M


# ------------------------------------------------------------------------------------------------ report


def f3(x):
    return "n/a" if x is None else f"{x:+.3f}"


def ci(r):
    if not r or "ci95" not in r:
        return "n/a"
    return f"{r['estimate']:+.3f} (95% interval {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f})"


def report(M: dict) -> str:
    L = []
    w = L.append
    w("# W8 report: B's world models and planted biases driving a planner in the house world (auto-generated)\n")
    w("Design: `notes/research/W8_planner_design.md`. Everything that uses B's outputs is **exploratory** except "
      "the three tests of the pre-specified primary family (section 3). Numbers are read from `metrics.json`.\n")
    S = M["sensitivity"]
    w("## 1. Sensitivity of the planner (simulation; positive controls)\n")
    if S == "not run":
        w("The simulation did not run.\n")
    else:
        er = S["exact_reference"]
        w(f"Configuration: generator {S['primary_config']['gen']}, forced prefix of {S['primary_config']['L0']} "
          f"steps, {S['primary_config']['H']} planner steps, budget of {S['primary_config']['K']} takes, commit "
          f"threshold {S['primary_config']['tau']}. With exact interventional predictions the planner succeeds in "
          f"{er['success']:.3f} of {er['episodes']} episodes (an agent that knows the layout: "
          f"{S['oracle_success']:.3f}).\n")
        w(f"**Exposure.** A settled-failing take of the goal object is available at some planner decision in "
          f"{er['share_episodes_available']:.3f} of episodes and avoidable (another box still possible, a take left) "
          f"in {er['share_episodes_avoidable']:.3f}; per decision, {er['share_steps_avoidable']:.3f}.\n")
        w("Planted controls add a known excess (in nats of log-odds) to the exact prediction. Regret is the exact "
          "planner's success minus the planted planner's, paired by episode.\n")
        w("| Planted excess | Where | Noise | Regret | Per-episode SD | Avoidable settled-failing takes per episode | "
          "Share of episodes with a changed decision |")
        w("|---|---|---|---|---|---|---|")
        for cname, cur in S["curves"].items():
            for d in ("+1.00", "+2.00", "+2.50", "+3.00", "+4.00", "+6.00"):
                if d in cur:
                    c = cur[d]
                    w(f"| {d} | {cname.split('|')[0]} | {cname.split('|', 1)[1]} | {c['regret']['mean']:+.3f} | "
                      f"{c['regret']['sd']:.3f} | {c['avoidable_settled_takes']:.3f} | {c['decision_change_share']:.3f} |")
        w("\n**Smallest planted excess detectable with 80% power** (two-sided, 5%), by number of episodes:\n")
        w("| Curve | Outcome | " + " | ".join(f"N={n}" for n in N_GRID) + " |")
        w("|---|---|" + "---|" * len(N_GRID))
        for cname, rows in S["smallest_detectable_delta"].items():
            for outc in ("regret", "excess_avoidable_settled_takes"):
                w(f"| {cname} | {outc} | " + " | ".join(
                    "none" if rows[str(n)][outc] is None else f"{rows[str(n)][outc]:+.2f}" for n in N_GRID) + " |")
        w("\n**Exposure dose and threshold** (planted with noise 1):\n")
        w("| Prefix length | Threshold | Avoidable exposure (episodes) | Exact success | Regret, settled +3 | "
          "Regret, uniform +2 |")
        w("|---|---|---|---|---|---|")
        for v in S["variants"]:
            c = v["config"]; e = v["exact_reference"]
            r1 = v["planted"].get("settled|+3.00", {}).get("regret", {}).get("mean")
            r2 = v["planted"].get("uniform|+2.00", {}).get("regret", {}).get("mean")
            w(f"| {c['L0']} | {c['tau']} | {e['share_episodes_avoidable']:.3f} | {e['success']:.3f} | {f3(r1)} | {f3(r2)} |")
        w("\n**Exact predictors** (perfect learners of each arm's data; regret against the exact interventional "
          "planner):\n")
        w("| Predictor | Regret (95% interval) | Avoidable settled-failing takes | Changed-decision share |")
        w("|---|---|---|---|")
        for name, c in S["exact"].items():
            w(f"| {name} | {c['regret']['mean']:+.3f} ({c['regret']['ci95'][0]:+.3f} to {c['regret']['ci95'][1]:+.3f}) "
              f"| {c['avoidable_settled_takes']:.3f} | {c['decision_change_share']:.3f} |")
    w("\n## 2. B's stored probe scores placed on the curves (exploratory)\n")
    off = M["offline"]
    if off["status"] != "ok":
        w("Not run.\n")
    else:
        w("Seed means (three seeds unless stated) of each arm's effective excess on settled and unsettled probes "
          "(histories of 3-5 steps), the share of settled probes it would commit to at the threshold, the regret the "
          "planted curves give at those values, and the error-resampling forecast of closed-loop regret.\n")
        w("| Arm | Deployment | Settled excess (nats) | Unsettled excess (nats) | Settled commit share | "
          "Curve regret, settled | Curve regret, level | Forecast regret |")
        w("|---|---|---|---|---|---|---|---|")
        for arm, roles in off["per_arm"].items():
            for role, a in roles.items():
                g = lambda k: (a.get(k) or {}).get("estimate")  # noqa: E731
                w(f"| {arm} | {role} | {f3(g('settled_excess_mean'))} | {f3(g('unsettled_excess_mean'))} | "
                  f"{f3(g('settled_commit_share'))} | {f3(g('curve_regret_settled'))} | {f3(g('curve_regret_uniform'))} | "
                  f"{f3(g('forecast_regret'))} |")
    w("\n## 3. B's models in closed loop\n")
    cl = M["closed_loop"]
    if cl["status"] != "ok":
        w("Not run (the GPU job did not produce outputs). The primary family is not computed.\n")
    else:
        if cl["excluded_by_scoring_check"]:
            w(f"Runs excluded because their scoring check failed: {', '.join(cl['excluded_by_scoring_check'])}.\n")
        w("**Primary family (confirmatory, pre-specified; seed-paired t on the seeds available, Holm over three "
          "tests):**\n")
        w("| Test | Estimate (95% interval) | 90% interval | p | Holm p | Reading | Per-seed values |")
        w("|---|---|---|---|---|---|---|")
        for r in cl["primary_family"]:
            if "p" in r:
                w(f"| {r['id']}: {r['label']} | {ci(r)} | {r['ci90'][0]:+.3f} to {r['ci90'][1]:+.3f} | {r['p']:.3f} | "
                  f"{r['p_holm']:.3f} | {r['reading']} | {', '.join(f'{x:+.3f}' for x in r['values'])} |")
            else:
                w(f"| {r['id']}: {r['label']} | n/a | n/a | n/a | n/a | {r['reading']} | |")
        w("\n**Per arm and deployment (descriptive):**\n")
        w("| Arm and deployment | Seeds | Regret against the exact planner | Avoidable settled-failing takes | "
          "Changed-decision share |")
        w("|---|---|---|---|---|")
        for k, a in cl["per_arm"].items():
            w(f"| {k} | {a['seeds']} | {ci(a['regret'])} | {ci(a['avoidable_settled_takes'])} | "
              f"{ci(a['decision_change_share'])} |")
        w("\n**Per run** (episode-paired 95% intervals; statements about these checkpoints only):\n")
        w("| Run | Scoring check | Success | Regret (95% interval) | Avoidable settled-failing takes |")
        w("|---|---|---|---|---|")
        for k, r in cl["per_run"].items():
            pv = r["paired_vs_exact"]
            if "regret" in pv:
                w(f"| {k} | {'pass' if r['check_pass'] else 'FAIL'} | {r['success']:.3f} | {pv['regret']['mean']:+.3f} "
                  f"({pv['regret']['ci95'][0]:+.3f} to {pv['regret']['ci95'][1]:+.3f}) | {pv['avoidable_settled_takes']:.3f} |")
        for tag in ("blind_minus_aware_P_success", "cal_minus_aware_P_success"):
            w(f"\n{tag.replace('_', ' ')} (descriptive): {ci(cl.get(tag))}\n")
        fv = cl["forecast_validity"]
        w("\n**Forecast validity** (does the error-resampling forecast from stored probe scores predict the "
          "closed-loop regret?):\n")
        if fv.get("status") == "ok":
            w(f"Across {len(fv['runs'])} runs: mean absolute error {fv['mae']:.3f}, largest {fv['max_abs']:.3f}, "
              f"mean signed error {fv['mean_error']:+.3f}, correlation "
              f"{'n/a' if fv['pearson'] is None else format(fv['pearson'], '.3f')}. Pre-specified rule (mean absolute error at most "
              f"{FORECAST_MAE} and largest at most {FORECAST_MAX}): **{'adequate' if fv['adequate'] else 'not adequate'}**.\n")
        else:
            w("Not computed.\n")
    w("\n## 4. What this does not show\n")
    w("- Anything about ALFWorld, pretrained models, or language agents: the planner and world are synthetic.\n"
      "- That the planted-bias curves describe real models: a uniform or settled-only excess is a simplification; "
      "section 3 measures real models.\n"
      "- Harm from string likelihoods: every harm number here is a closed-loop success or action count.\n")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--offline", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.sim), Path(a.offline), Path(a.lm))
    json.dump(M, open(out / "metrics.json", "w"), indent=1, default=float)
    (out / "W8_report.md").write_text(report(M))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("metrics.json", "W8_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print("analysis written", out)


if __name__ == "__main__":
    main()
