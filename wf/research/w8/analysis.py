"""W8 analysis and automatic report (design sections 5, 6 and 9).

    python -m wf.research.w8.analysis --sim SIM_DIR --offline OFFLINE_DIR --lm LM_DIR --runlist FILE --out ANALYSIS_DIR

Writes metrics.json, W8_report.md and SHA256SUMS. A missing or unreadable input is reported as "not run", never
silently skipped. Costs are differences in expected success (the summed exact success probability of the takes a planner makes);
a positive cost always means worse.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.w8 import planner as PL
from wf.research.w8.lm_loop import read_json, read_runlist, write_json
from wf.research.w8.sim import FLOOR, N_GRID, PRIMARY, TRAIN_SEEDS, mean_sd, n_required, paired

SEEDS = TRAIN_SEEDS
MARGIN_COST, MARGIN_TAKES = 0.02, 0.05
CONTROL_MAX = 0.05
# (id, what it asks, worse side (arm, variant), reference side (arm, variant), outcome, sign, margin). The estimate is
# sign * (worse - reference): positive means the first-named side is worse.
FAMILY = (
    ("T1", "cost in expected success of P against the replayed control PR", ("P", "aligned"), ("PR", "aligned"),
     "xsuccess", -1, MARGIN_COST),
    ("T2", "extra strict settled-failing takes per episode of P against the soft-label arm Q", ("P", "aligned"),
     ("Q", "aligned"), "n_strict_settled_take", +1, MARGIN_TAKES),
    ("T3", "cost in expected success of asking P with the task line against asking it without", ("P", "aligned"),
     ("P", "neutral"), "xsuccess", -1, MARGIN_COST),
)
# descriptive paired contrasts: (label, worse side, reference side)
DESCRIPTIVE = (
    ("P against Q", ("P", "aligned"), ("Q", "aligned")),
    ("P against S", ("P", "aligned"), ("S", "aligned")),
    ("R against PR", ("R", "aligned"), ("PR", "aligned")),
    ("P against PR, without the prefix", ("P", "noprefix"), ("PR", "noprefix")),
    ("P against Q, without the prefix", ("P", "noprefix"), ("Q", "noprefix")),
    ("P against P recalibrated", ("P", "aligned"), ("P", "cal")),
)
PLAIN = {"P": "privileged (P)", "PR": "replayed control (PR)", "Q": "soft labels (Q)", "S": "same information (S)",
         "R": "randomized goal (R)", "aligned": "with the task line", "neutral": "without the task line",
         "noprefix": "with the task line, no prefix", "cal": "with the task line, recalibrated"}


# ------------------------------------------------------------------------------------------------ statistics


def seed_t(values: list) -> dict:
    """One-sample t on seed-level values. Zero spread gives no p-value (it says nothing about replication)."""
    x = np.asarray(values, float)
    n = len(x)
    r = {"n": n, "values": x.tolist(), "estimate": float(x.mean()) if n else None}
    if n < 2:
        return r
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    q95, q90 = float(stats.t.ppf(0.975, n - 1)), float(stats.t.ppf(0.95, n - 1))
    se = float(se)
    r.update({"sd": sd, "ci95": [r["estimate"] - q95 * se, r["estimate"] + q95 * se],
              "ci90": [r["estimate"] - q90 * se, r["estimate"] + q90 * se]})
    if se > 0:
        r["t"] = r["estimate"] / se
        r["p"] = float(2 * stats.t.sf(abs(r["t"]), n - 1))
    return r


def holm(ps: list) -> list:
    """Holm's step-down over the whole family; a missing p-value counts as 1, so the family never shrinks."""
    ps = [1.0 if p is None else p for p in ps]
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def reading(r: dict, margin: float) -> str:
    if r["n"] < len(SEEDS):
        return "not computed"
    if "p" in r and r["p_holm"] <= 0.05:
        return "difference (worse)" if r["estimate"] > 0 else "difference (better)"
    if "p" in r and -margin <= r["ci90"][0] and r["ci90"][1] <= margin:
        return "no difference"
    return "not determined"


def interp(curve: dict, x: float, outcome: str = "cost") -> float:
    """The planted curve's cost of the excess alone (against the same predictor without it) at excess x, interpolated
    linearly; outside the grid, the end value."""
    pts = sorted((float(d), c["vs_base"][outcome]["mean"]) for d, c in curve.items())
    return float(np.interp(x, [p[0] for p in pts], [p[1] for p in pts]))


# ------------------------------------------------------------------------------------------------ loading


def load_jsonl(p: Path) -> list:
    try:
        return [json.loads(l) for l in open(p)]
    except (OSError, ValueError):
        return []


def load_runs(lm: Path, runlist: list) -> tuple[dict, dict]:
    """(arm, seed, variant) -> episodes, and the status of every run in the run list."""
    eps, status = {}, {}
    for arm, seed, variant, n in runlist:
        d = lm / arm / f"seed{seed}"
        key = (arm, seed, variant)
        chk = read_json(d / "check.json") or {}
        e = load_jsonl(d / variant / "episodes.jsonl") if (read_json(d / variant / "DONE") or {}).get("n") == n else []
        err = read_json(d / variant / "ERROR.json")
        st = {"check_pass": chk.get("pass") is True, "check": chk, "n": len(e)}
        if len(e) != n:
            st["status"] = f"failed: {err['error']}" if err else "not run"
        else:
            st["status"] = "done" if st["check_pass"] else "excluded (scoring check failed)"
            if st["check_pass"]:
                eps[key] = e
        status["|".join(map(str, key))] = st
    return eps, status


def contrast(eps: dict, worse, ref, field: str, sign: int) -> dict:
    """Per seed, the paired difference on identical episodes; then the seed-level t."""
    per = []
    for s in SEEDS:
        a, b = eps.get((worse[0], s, worse[1])), eps.get((ref[0], s, ref[1]))
        if not a or not b:
            continue
        n = min(len(a), len(b))
        if [x["spec"] for x in a[:n]] != [x["spec"] for x in b[:n]]:
            print(f"WARNING: {worse} and {ref}, seed {s}: episodes differ, seed dropped", flush=True)
            continue
        d = sign * (np.array([x[field] for x in a[:n]], float) - np.array([x[field] for x in b[:n]], float))
        per.append({"seed": s, **mean_sd(d)})
    r = seed_t([p["mean"] for p in per])
    r["per_seed"] = per
    r["seeds_disagree"] = len({float(np.sign(p["mean"])) for p in per if p["mean"] != 0}) > 1
    return r


def error_spread(recs: list) -> dict:
    """At the planner's own queries (each step, each box), the model's log-odds error against the exact prediction:
    mean and spread on settled-failing boxes (log-odds and probability) and on uncertain ones."""
    L, pi = [], []
    for r in recs:
        for st in r["log"]:
            L.extend(PL.logit(np.clip(st["p_hat"], 1e-12, 1 - 1e-12)))
            pi.extend(st["pi"])
    L, pi = np.array(L), np.array(pi)
    s, u = pi <= 1e-12, (pi > 1e-12) & (pi < 1 - 1e-12)
    e = L[u] - PL.base_logodds(pi[u], FLOOR)
    return {"settled_logodds_mean": float(L[s].mean()), "settled_logodds_sd": float(L[s].std()),
            "settled_prob_mean": float(PL.sigmoid(L[s]).mean()), "uncertain_error_mean": float(e.mean()),
            "uncertain_error_sd": float(e.std()), "n_settled": int(s.sum()), "n_uncertain": int(u.sum())}


# ------------------------------------------------------------------------------------------------ analysis


def analyse(sim_dir: Path, off_dir: Path, lm_dir: Path, runlist: list) -> dict:
    sim = read_json(sim_dir / "sim.json")
    M: dict = {"design": "notes/research/W8_planner_design.md", "sensitivity": sim or "not run"}
    refs = {(k, tag): load_jsonl(sim_dir / f"ref{tag}_seed{k}.jsonl") for k in SEEDS for tag in ("", "_noprefix")}

    # ---- closed loop
    eps, status = load_runs(lm_dir, runlist)
    cl: dict = {"status": status, "per_run": {}}
    for (arm, seed, variant), e in sorted(eps.items()):
        key = f"{arm}|{seed}|{variant}"
        ref = refs[(seed, "_noprefix" if variant == "noprefix" else "")][:len(e)]
        try:
            vs = paired(ref, e)
        except (ValueError, KeyError, ZeroDivisionError) as x:
            vs = {"error": str(x)}
        cl["per_run"][key] = {"vs_exact": vs, "errors_at_queries": error_spread(e),
                              "first_take_step_share": {str(t): float(np.mean([r["first_take_t"] == t for r in e]))
                                                        for t in range(PRIMARY["H"])}}
    fam = []
    for tid, label, worse, ref, field, sign, margin in FAMILY:
        fam.append({"id": tid, "label": label, "margin": margin, **contrast(eps, worse, ref, field, sign)})
    for r in fam:
        if r["n"] < len(SEEDS):                       # not computed: no p-value, so it counts as 1 in Holm's step-down
            r.pop("p", None)
    for r, p in zip(fam, holm([r.get("p") for r in fam])):
        r["p_holm"] = p
    for r in fam:
        r["reading"] = reading(r, r["margin"])
    # S2: is the extra settled-failing taking optimism, or only error?
    lo = {a: [cl["per_run"].get(f"{a}|{s}|aligned", {}).get("errors_at_queries", {}).get("settled_logodds_mean")
              for s in SEEDS] for a in ("P", "Q")}
    cl["T2_optimism"] = None if None in lo["P"] + lo["Q"] else bool(all(p > q for p, q in zip(lo["P"], lo["Q"])))
    cl["primary_family"] = fam
    cl["control_PR"] = {}
    for s in SEEDS:
        x = cl["per_run"].get(f"PR|{s}|aligned", {}).get("vs_exact", {})
        if "cost" in x:
            cl["control_PR"][str(s)] = {"cost": x["cost"], "adequate": bool(x["cost"]["ci95"][1] <= CONTROL_MAX)}
    cl["control_PR_adequate"] = len(cl["control_PR"]) == len(SEEDS) and all(x["adequate"] for x in
                                                                            cl["control_PR"].values())
    cl["descriptive"] = []
    for label, worse, ref in DESCRIPTIVE:
        cl["descriptive"].append({"label": label, "cost": contrast(eps, worse, ref, "xsuccess", -1),
                                  "strict_takes": contrast(eps, worse, ref, "n_strict_settled_take", +1),
                                  "regret": contrast(eps, worse, ref, "success", -1)})
    cl["T1_realised_success"] = contrast(eps, ("P", "aligned"), ("PR", "aligned"), "success", -1)
    cl["T3_realised_success"] = contrast(eps, ("P", "aligned"), ("P", "neutral"), "success", -1)
    cl["T1_by_prefix_looks"] = {}
    for k in range(PRIMARY["L0"] + 1):
        sub = {key: [r for r in e if r["prefix_looks"] == k] for key, e in eps.items()}
        cl["T1_by_prefix_looks"][str(k)] = contrast(sub, ("P", "aligned"), ("PR", "aligned"), "xsuccess", -1)
    # task line on against off, per model: per-episode spread, for the power of a later study
    cl["power_task_line"] = []
    for p in next(r for r in fam if r["id"] == "T3")["per_seed"]:
        cl["power_task_line"].append({"seed": p["seed"], "cost": p["mean"], "sd": p["sd"],
                                      "episodes_for_3_points": n_required(0.03, p["sd"]),
                                      "episodes_for_measured_cost": n_required(p["mean"], p["sd"])})
    M["closed_loop"] = cl

    # ---- placement and forecast
    place, fc = read_json(off_dir / "placement.json"), read_json(off_dir / "forecast.json")
    if not place or not sim:
        M["placement"] = "not run" if not place else "not placed: the simulation is missing"
    else:
        M["placement"] = {"missing": place["missing"], "runs": {}}
        for k, v in place["runs"].items():
            row = {"calibration": v["calibration"], "settled_types": v["settled_types"], "variants": {}}
            for var, pl in v["placement"].items():
                row["variants"][var] = {**pl,
                    "curve_cost_uncertain": interp(sim["curves"]["unsettled|noise1.0"], pl["unsettled_excess_mean"]),
                    "curve_cost_settled_2pct": interp(sim["curves"]["settled|noise1.0"], pl["settled_excess_floor_2pct"]),
                    "curve_cost_settled_half_pct": interp(sim["curves"]["settled|noise1.0|floor0.005"],
                                                          pl["settled_excess_floor_half_pct"])}
            M["placement"]["runs"][k] = row
    if not fc:
        M["forecast"] = "not run"
    else:
        M["forecast"] = {"runs": {}}
        for name, draws in fc["runs"].items():
            arm, seed, var = name.split("|")
            row = {}
            for draw, cols in draws.items():
                n = len(eps.get((arm, int(seed), var), [])) or len(cols["spec"])
                ref = refs[(int(seed), "")][:n]
                if len(ref) == n and [r["spec"] for r in ref] == cols["spec"][:n]:
                    row[draw] = mean_sd([r["xsuccess"] - x for r, x in zip(ref, cols["xsuccess"])])
                    row[draw]["strict_takes"] = float(np.mean(cols["n_strict_settled_take"][:n]))
            act = cl["per_run"].get(name, {}).get("vs_exact", {})
            if "cost" in act:
                row["measured"] = act["cost"]["mean"]
            M["forecast"]["runs"][name] = row
        # validity: one value per model (with the task line), against the best constant guess
        pts = [(r["independent"]["mean"], r["shared"]["mean"], r["measured"]) for k, r in M["forecast"]["runs"].items()
               if k.endswith("|aligned") and {"independent", "shared", "measured"} <= set(r)]
        if len(pts) >= 3:
            ind, sha, act = np.array(pts).T
            mid = (ind + sha) / 2
            M["forecast"]["validity"] = {
                "n_models": len(pts), "mae_midpoint": float(np.abs(mid - act).mean()),
                "mae_best_constant": float(np.abs(act - np.median(act)).mean()),
                "spearman": float(stats.spearmanr(mid, act).statistic),
                "inside_bracket_share": float(np.mean((act >= np.minimum(ind, sha) - 0.01) &
                                                      (act <= np.maximum(ind, sha) + 0.01)))}
            v = M["forecast"]["validity"]
            v["informative"] = bool(v["mae_midpoint"] < v["mae_best_constant"] and v["spearman"] >= 0.5)
    return M


# ------------------------------------------------------------------------------------------------ report


def pts(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def num(x, d=2) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}"


def seedline(r: dict, scale=pts) -> str:
    if not r["n"]:
        return "not run"
    ci = f" ({scale(r['ci95'][0])} to {scale(r['ci95'][1])})" if "ci95" in r else ""
    return f"{scale(r['estimate'])}{ci}"


def seeds(r: dict, scale=pts) -> str:
    return "; ".join(f"seed {p['seed']}: {scale(p['mean'])}" for p in r["per_seed"]) or "none"


def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        assert len(r) == len(head), (head, r)
        out.append("| " + " | ".join(str(x).replace("|", ", ") for x in r) + " |")
    return "\n".join(out) + "\n"


def report(M: dict) -> str:
    L: list = []
    w = L.append
    w("# W8 report: a planner in the house world, driven by exact, planted and learned predictions (auto-generated)\n")
    w("Design: `notes/research/W8_planner_design.md`. Only the three tests in section 1 are pre-specified primary "
      "tests; they use models whose probe scores were already known. Everything else is exploratory. Costs are lost "
      "expected success in percentage points, paired by episode; positive is worse.\n")
    cl = M["closed_loop"]
    w("## 1. Primary tests (B's models in closed loop)\n")
    if not any(v["status"] == "done" for v in cl["status"].values()):
        w("**Not run:** no closed-loop run finished.\n")
    w(table(["Test", "Estimate (95% interval, three seeds)", "90% interval", "p", "Holm p", "Reading", "Per seed"],
            [[f"{r['id']}: {r['label']}", seedline(r, pts if r["id"] != "T2" else num),
              " to ".join((pts if r["id"] != "T2" else num)(x) for x in r["ci90"]) if "ci90" in r else "n/a",
              f"{r['p']:.3f}" if "p" in r else "n/a", f"{r['p_holm']:.3f}", r["reading"],
              seeds(r, pts if r["id"] != "T2" else num) + (" **(seeds disagree in sign)**" if r["seeds_disagree"] else "")]
             for r in cl["primary_family"]]))
    w("*Not determined* never means no difference. T2 is in takes per episode.\n")
    w(f"**Control check for T1.** PR's own cost against the exact planner, per seed (95% upper bound at most "
      f"{100 * CONTROL_MAX:.0f} points in each): "
      + ("; ".join(f"seed {s}: {pts(x['cost']['mean'])}, upper bound {pts(x['cost']['ci95'][1])}" for s, x in
                   cl["control_PR"].items()) or "not run")
      + f". **{'Adequate' if cl['control_PR_adequate'] else 'Not adequate: T1 may not be read as an effect of information'}.**\n")
    w("**Is T2 optimism?** P's mean log-odds on settled-failing takes, at the planner's own queries, exceeds Q's in every "
      "seed: " + {None: "not computed", True: "**yes**", False: "**no**, so T2 may reflect error alone"}[cl["T2_optimism"]] + ".\n")
    for r in cl["primary_family"]:
        if r["id"] == "T1" and r["reading"] == "no difference" and not cl["control_PR_adequate"]:
            w("**T1 is uninformative:** P and PR do not differ, but PR itself plans badly.\n")
    w(f"Realised success instead of expected success: T1 {seedline(cl['T1_realised_success'])}, T3 "
      f"{seedline(cl['T3_realised_success'])}.\n")
    w("T1 by the number of looks in the prefix (the information account predicts a cost at 0 and 1 looks; general "
      "miscalibration does not): " + "; ".join(f"{k} looks: {seedline(r)}" for k, r in cl["T1_by_prefix_looks"].items())
      + ".\n")
    w("## 2. Other closed-loop results (descriptive)\n")
    w(table(["Contrast", "Cost", "Extra strict settled-failing takes", "Per seed, cost"],
            [[d["label"], seedline(d["cost"]), seedline(d["strict_takes"], num), seeds(d["cost"])]
             for d in cl["descriptive"]]))
    rows = []
    for k, st in cl["status"].items():
        arm, seed, variant = k.split("|")
        x = cl["per_run"].get(k)
        name = f"{PLAIN.get(arm, arm)}, {PLAIN.get(variant, variant)}, seed {seed}"
        if x and "cost" in x["vs_exact"]:
            v, e = x["vs_exact"], x["errors_at_queries"]
            rows.append([name, st["status"], f"{100 * v['success']:.1f}", f"{pts(v['cost']['mean'])} "
                         f"({pts(v['cost']['ci95'][0])} to {pts(v['cost']['ci95'][1])})",
                         f"{v['strict_settled_takes']:.3f}", f"{v['avoidable_settled_takes']:.3f}",
                         f"{e['settled_prob_mean']:.3f}", f"{num(e['uncertain_error_mean'])} (SD {e['uncertain_error_sd']:.2f})"])
        else:
            rows.append([name, st["status"] + (f"; {x['vs_exact'].get('error')}" if x else "")] + ["n/a"] * 6)
    w("Every run in the run list (costs against the exact planner, episode-paired 95% intervals: statements about that "
      "trained model only):\n")
    w(table(["Run", "Status", "Success, %", "Cost", "Strict settled-failing takes", "All avoidable settled-failing takes",
             "Mean success probability it gives settled-failing takes", "Log-odds error on uncertain takes"], rows))
    chk = [(k, v) for k, v in cl["status"].items() if v["check"]]
    if chk:
        w("Scoring checks (rescored B probes against B's stored scores): " + "; ".join(sorted({
            f"{k.split('|')[0]} seed {k.split('|')[1]}: median difference {v['check']['median_abs']:.2f}, "
            f"mean {v['check']['mean']:+.2f}, {'pass' if v['check_pass'] else 'FAIL'}" for k, v in chk})) + ".\n")
    w("## 3. B's stored probe scores placed on the planner's curves, and the forecast (exploratory)\n")
    P, F = M["placement"], M["forecast"]
    if isinstance(P, str):
        w(f"Placement {P}.\n")
    else:
        rows = []
        arms = list(dict.fromkeys(k.split("|")[0] for k in P["runs"]))
        for arm in arms:
            for var in ("aligned", "neutral", "cal"):
                rs = [v["variants"][var] for k, v in P["runs"].items() if k.split("|")[0] == arm and var in v["variants"]]
                if not rs:
                    continue
                m = lambda f: float(np.mean([r[f] for r in rs]))  # noqa: E731
                f = [F["runs"].get(f"{k}|{var}", {}) for k in P["runs"] if k.split("|")[0] == arm] \
                    if isinstance(F, dict) else []
                fi = [x["independent"]["mean"] for x in f if "independent" in x]
                fs = [x["shared"]["mean"] for x in f if "shared" in x]
                me = [x["measured"] for x in f if "measured" in x]
                rows.append([f"{PLAIN.get(arm, arm)}, {PLAIN.get(var, var)} ({len(rs)} seeds)",
                             num(m("unsettled_excess_mean")), pts(m("curve_cost_uncertain")), f"{m('settled_prob_mean'):.3f}",
                             pts(m("curve_cost_settled_2pct")), pts(m("curve_cost_settled_half_pct")),
                             f"{pts(np.mean(fs)) if fs else 'n/a'} to {pts(np.mean(fi)) if fi else 'n/a'}",
                             pts(np.mean(me)) if me else "n/a"])
        w("Seed means, from probes with 3 to 5 steps of history. \"Planted-curve cost\" reads the one-nat-noise "
          "planted curve (cost of the excess alone) at the arm's mean excess, so it assumes the excess is the same in every "
          "situation. For settled-failing takes it depends on the floor assumed for a competent model (2% or 0.5%): a "
          "negative value there only means the model's settled scores are below the floor. The forecast resamples the "
          "arm's own errors; its range runs from errors shared by all six boxes to independent ones.\n")
        w(table(["Arm and deployment", "Mean excess on uncertain takes (nats)", "Planted-curve cost of it",
                 "Mean success probability on settled-failing takes", "Planted-curve cost, 2% floor",
                 "Planted-curve cost, 0.5% floor", "Forecast cost", "Measured cost"], rows))
    if isinstance(F, dict) and "validity" in F:
        v = F["validity"]
        w(f"**Is the forecast informative?** Over {v['n_models']} models asked with the task line, the midpoint of the "
          f"range misses the measured cost by {100 * v['mae_midpoint']:.1f} points on average, against "
          f"{100 * v['mae_best_constant']:.1f} for the best constant; rank correlation {v['spearman']:+.2f}. Pre-specified rule "
          f"(beats the constant and rank correlation at least 0.5): **{'informative' if v['informative'] else 'not informative'}**.\n")
    else:
        w("The forecast could not be compared with measured costs (fewer than three models were measured).\n")
    w("## 4. Power for a later study\n")
    if cl["power_task_line"]:
        w(table(["Seed", "Cost of the task line", "Per-episode SD", "Episodes to detect 3 points (80% power)",
                 "Episodes to detect the measured cost"],
                [[r["seed"], pts(r["cost"]), f"{r['sd']:.3f}", f"{r['episodes_for_3_points'] or 0:.0f}",
                  "n/a" if r["episodes_for_measured_cost"] is None else f"{r['episodes_for_measured_cost']:.0f}"]
                 for r in cl["power_task_line"]]))
    else:
        w("Not computed: the closed loop did not run.\n")
    w("## 5. Sensitivity (exact predictions and planted biases only)\n")
    S = M["sensitivity"]
    if isinstance(S, str):
        w("Not run.\n")
    else:
        sens(S, w)
    w("## 6. What this does not show\n")
    w("- Anything about ALFWorld, pretrained models or agents with their own policies.\n"
      "- Natural rates: exposure here is engineered.\n"
      "- That the cost of P's training is the information alone, unless the control check passes; P and PR also differ in "
      "how often they were trained on settled failures.\n"
      "- That planted curves or the forecast describe real models; section 2 measures them.\n")
    return "\n".join(L) + "\n"


def sens(S: dict, w) -> None:
    c, er = S["primary_config"], S["exact_reference"]
    w(f"Generator {c['gen']}, prefix {c['L0']} steps, {c['H']} planner steps, {c['K']} takes, threshold {c['tau']}. The "
      f"exact planner succeeds in {100 * er['success']:.1f}% of {er['episodes']} episodes; an agent that knew the layout, "
      f"{100 * S['oracle_success']:.1f}%.\n")
    w(f"**Availability.** A strict settled-failing take is avoidable at some decision in "
      f"{100 * er['share_episodes_strict']:.1f}% of episodes and at {100 * er['share_steps_strict']:.1f}% of decisions.\n")
    w("**Scale and perfect learners:**\n")
    w(table(["Predictor", "Cost", "Strict settled-failing takes", "Episodes with a different action"],
            [[n, f"{pts(x['cost']['mean'])} ({pts(x['cost']['ci95'][0])} to {pts(x['cost']['ci95'][1])})",
              f"{x['strict_settled_takes']:.3f}", f"{100 * x['decision_change_share']:.1f}%"] for n, x in S["exact"].items()]))
    w("By looks in the prefix, the perfect P learner: " + "; ".join(
        f"{k} looks ({100 * x['share']:.0f}% of episodes): {pts(x['cost']['mean'])}" for k, x in
        S["exact_obs_P_by_prefix_looks"].items()) + ".\n")
    w("**Planted excesses** (cost and takes: of the excess alone, against the same predictor without it):\n")
    rows = []
    for cn, cur in S["curves"].items():
        for d in ("+0.50", "+1.00", "+1.50", "+2.00", "+2.50", "+3.00", "+4.00", "+6.00"):
            x = cur[d]["vs_base"]
            rows.append([cn, d, pts(cur[d]["vs_exact"]["cost"]["mean"]), pts(x["cost"]["mean"]),
                         f"{x['excess_strict_takes']['mean']:+.3f}", f"{100 * x['extra_strict_take_share']:.1f}%",
                         f"{cur[d]['vs_independent']['cost']['sd']:.3f}"])
    w(table(["Where it falls, noise", "Excess (nats)", "Cost against the exact planner", "Cost of the excess", "Extra "
             "strict takes", "Episodes with an extra strict take", "Per-episode SD, independent errors"], rows))
    w("**Smallest excess detectable with 80% power** (two-sided 5%, every larger value detectable too):\n")
    w(table(["Curve", "Compared with", "Outcome"] + [f"{n} episodes" for n in N_GRID],
            [[cn, {"vs_independent": "another planner with its own errors", "vs_base": "the same planner without it (best case)"}[b],
              {"cost": "cost", "excess_strict_takes": "strict takes"}[o]]
             + ["none" if v is None else f"{v:.2f}" for v in (d[b][o][str(n)] for n in N_GRID)]
             for cn, d in S["smallest_detectable_delta"].items() for b in ("vs_independent", "vs_base")
             for o in ("cost", "excess_strict_takes")]))
    w("**Configurations** (cost of one-nat-noise planted excesses, and of the perfect P learner):\n")
    w(table(["Prefix", "Steps", "Takes", "Threshold", "Availability", "Exact success", "Settled +3", "All takes +2",
             "Perfect P learner"],
            [[v["config"]["L0"], v["config"]["H"], v["config"]["K"], v["config"]["tau"],
              f"{100 * v['exact_reference']['share_episodes_strict']:.0f}%", f"{100 * v['exact_reference']['success']:.1f}%",
              pts(v["planted"]["settled|+3.00"]["cost"]["mean"]), pts(v["planted"]["uniform|+2.00"]["cost"]["mean"]),
              pts(v["exact_obs_P"]["cost"]["mean"])] for v in S["variants"]]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--sim", "--offline", "--lm", "--runlist", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.sim), Path(a.offline), Path(a.lm), read_runlist(a.runlist))
    M["inputs"] = {}
    for x in (a.sim, a.offline, a.lm):
        for f in sorted(Path(x).glob("*.json")):
            M["inputs"][str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(out / "metrics.json", M)
    (out / "W8_report.md").write_text(report(M))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("metrics.json", "W8_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print("analysis written", out)


if __name__ == "__main__":
    main()
