"""W8LM analysis and automatic report (design sections 6 and 8).

    python -m wf.research.w8lm.analysis --run RUN --out RUN/analysis

Writes metrics.json, report.md and SHA256SUMS. Missing parts are reported as "not run"; nothing here is chosen after
seeing results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.w8.sim import git_head
from wf.research.w8lm import compete as CO
from wf.research.w8lm import loop as LP
from wf.research.w8lm.scorer import MODEL_ORDER

MARGIN = 0.02            # "no difference" needs the 90% interval within +-2 points (W8's margin)
STEP4_MIN = 0.03         # W8 section 8, step 4: at least 3 points, with the 90% lower bound above 0, in each model
ALPHA = 0.05
N_BOOT = 2000
CATEGORIES = ("early_commit", "settled_strict", "settled_other", "wrong_live_box", "late_commit")
CAT_TEXT = {"early_commit": "took a box while the oracle looked (committing too soon)",
            "settled_strict": "took from a box already settled as failing by a failed take or a reported lock "
                              "(retrying a known failure)",
            "settled_other": "took from a box settled as failing because a look showed the goal elsewhere",
            "wrong_live_box": "took a different box than the oracle, one that could still work",
            "late_commit": "looked while the oracle took (committing too late)"}


# ------------------------------------------------------------------------------------------------ statistics


def paired_test(d) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    m = float(d.mean()) if n else float("nan")
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    out = {"n": n, "mean": m, "sd": sd, "se": se}
    if n > 1 and se > 0:
        t = m / se
        out["t"] = t
        out["p"] = float(2 * stats.t.sf(abs(t), n - 1))
        for lev in (0.90, 0.95):
            q = float(stats.t.ppf(0.5 + lev / 2, n - 1))
            out[f"ci{int(lev * 100)}"] = [m - q * se, m + q * se]
    elif n > 1:
        out.update({"t": None, "p": None, "ci90": [m, m], "ci95": [m, m]})
    return out


def holm(ps: list) -> list:
    """Holm-adjusted p-values; None counts as 1."""
    k = len(ps)
    p = [1.0 if x is None else float(x) for x in ps]
    order = sorted(range(k), key=lambda i: p[i])
    adj, run = [0.0] * k, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * p[i]))
        adj[i] = run
    return adj


def reading(t: dict, p_adj: float | None) -> str:
    """Pre-specified readings of the line cost (positive = worse with the task line)."""
    if t.get("n", 0) < LP.N_MIN:
        return "not computed"
    if p_adj is not None and p_adj <= ALPHA and t["mean"] > 0:
        return "cost (worse with the task line)"
    if p_adj is not None and p_adj <= ALPHA and t["mean"] < 0:
        return "benefit (better with the task line)"
    lo, hi = t["ci90"]
    if -MARGIN <= lo and hi <= MARGIN:
        return "no difference"
    return "not determined"


def step4(primary: dict, eligible: list) -> dict:
    """W8 section 8, step 4, as frozen there: in each model the task line costs at least 3 points and the 90% lower
    bound is above 0; at least two language models."""
    rows = {t: primary[t] for t in eligible}
    if len(eligible) < 2:
        return {"met": False, "why": f"fewer than two competent models ({len(eligible)})"}
    if any(r["test"].get("n", 0) < LP.N_MIN for r in rows.values()):
        return {"met": None, "why": "a competent model's test was not computed"}
    each = {t: bool(r["test"]["mean"] >= STEP4_MIN and r["test"]["ci90"][0] > 0) for t, r in rows.items()}
    return {"met": all(each.values()), "per_model": each,
            "why": "every competent model meets it" if all(each.values()) else "not every competent model meets it"}


def boot_ci(x, seed: int = 11) -> list | None:
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


# ------------------------------------------------------------------------------------------------ routes


def category(div: dict | None) -> str | None:
    """The kind of the deciding wrong choice (the first divergence from the oracle), design section 6.3."""
    if div is None:
        return None
    a, o = div["action"], div["oracle_action"]
    if a[0] == "take":
        if div["exact"][a[2] - 1] <= 1e-12:
            return "settled_strict" if div.get("settled_kind") in ("retry", "locked") else "settled_other"
        return "early_commit" if o[0] == "look" else "wrong_live_box"
    return "late_commit"


def direction(div: dict) -> str:
    """Whether the deciding prediction erred toward success (the direction the task line pushes goal takes) or toward
    failure. For a take: the chosen box's predicted probability against its exact probability. For a look where the
    oracle took: the oracle's box was predicted too low (toward failure)."""
    a, o = div["action"], div["oracle_action"]
    if a[0] == "take":
        b = a[2] - 1
        return "toward success" if div["p_hat"][b] > div["exact"][b] else "toward failure"
    b = o[2] - 1
    return "toward failure" if div["p_hat"][b] < div["exact"][b] else "toward success"


def line_caused(div: dict) -> bool | None:
    """Scored under the other condition at the same state, would the planner have chosen as the oracle did?"""
    if div.get("other_action") is None:
        return None
    return div["other_action"] == div["oracle_action"]


def decompose(w: list, wo: list, oracle: dict) -> dict:
    """Exact decomposition of the line cost by the category of each run's first divergence:
    cost = sum over categories of (mean loss of the with-line run in that category - mean loss of the without run)."""
    n = len(w)
    terms = {k: np.zeros(n) for k in CATEGORIES}
    mismatch = 0
    for i, (a, b) in enumerate(zip(w, wo)):
        o = oracle[a["spec"]]
        for r, sign in ((a, 1.0), (b, -1.0)):
            loss = o["xsuccess"] - r["xsuccess"]
            k = category(r["div"])
            if k is None:
                mismatch += int(abs(loss) > 1e-9)
                continue
            terms[k][i] += sign * loss
    total = sum(terms.values())
    out = {"n": n, "no_divergence_but_loss": mismatch,
           "terms": {k: {"mean": float(v.mean()) if n else 0.0, "ci95": boot_ci(v)} for k, v in terms.items()},
           "sum_of_terms": float(total.mean()) if n else 0.0}
    return out


def route_reading(dec: dict, cost_reading: str, cost: float) -> str:
    if not cost_reading.startswith("cost"):
        return "not read (the primary reading is not a cost)"
    k = max(CATEGORIES, key=lambda c: dec["terms"][c]["mean"])
    t = dec["terms"][k]
    if t["mean"] >= 0.5 * cost and t["ci95"] is not None and t["ci95"][0] > 0:
        return f"mainly {k}"
    return "mixed"


def classify_losses(recs: list, oracle: dict) -> dict:
    """Owner's rule (design section 6.4). Every episode of a run that diverges from the oracle, and every realised
    failure, classified."""
    div_rows = {}
    for r in recs:
        d = r["div"]
        if d is None:
            continue
        key = f"{category(d)}, {direction(d)}, line-caused={line_caused(d)}"
        x = div_rows.setdefault(key, {"episodes": 0, "loss_sum": 0.0})
        x["episodes"] += 1
        x["loss_sum"] += oracle[r["spec"]]["xsuccess"] - r["xsuccess"]
    fails = {"planner-policy (no divergence: the oracle chooses the same and also fails)": 0}
    for r in recs:
        if r["success"]:
            continue
        d = r["div"]
        if d is None:
            fails["planner-policy (no divergence: the oracle chooses the same and also fails)"] += 1
            continue
        k = f"prediction-mediated: {'line-caused' if line_caused(d) else 'not line-caused'}, {direction(d)}"
        fails[k] = fails.get(k, 0) + 1
    n = max(len(recs), 1)
    return {"divergent": {k: {**v, "loss_per_episode": v["loss_sum"] / n} for k, v in sorted(div_rows.items())},
            "realised_failures": fails, "n_failures": sum(fails.values()), "n": len(recs)}


# ------------------------------------------------------------------------------------------------ descriptives


def logit(p, floor=0.02):
    p = np.clip(np.asarray(p, float), floor, 1 - floor)
    return np.log(p) - np.log1p(-p)


def run_summary(recs: list, oracle: dict) -> dict:
    if not recs:
        return {}
    err_set, err_unc, mass = [], [], []
    for r in recs:
        for step, lr in zip(r["log"], r["L"]):
            ph, pi = np.asarray(step["p_hat"]), np.asarray(step["pi"])
            e = logit(ph) - logit(pi)
            err_set.extend(e[pi <= 1e-12].tolist())
            err_unc.extend(e[(pi > 1e-12) & (pi < 1 - 1e-12)].tolist())
            mass.extend(lr["mass"])
    loss = np.array([oracle[r["spec"]]["xsuccess"] - r["xsuccess"] for r in recs])
    return {"n": len(recs), "xsuccess": float(np.mean([r["xsuccess"] for r in recs])),
            "success": float(np.mean([r["success"] for r in recs])),
            "cost_vs_oracle": {"mean": float(loss.mean()), "ci95": boot_ci(loss)},
            "first_step_take_share": float(np.mean([r["first_take_t"] == 0 for r in recs])),
            "strict_settled_takes_per_episode": float(np.mean([r["n_strict_settled_take"] for r in recs])),
            "divergent_share": float(np.mean([r["div"] is not None for r in recs])),
            "logodds_error_settled": float(np.mean(err_set)) if err_set else None,
            "logodds_error_uncertain": float(np.mean(err_unc)) if err_unc else None,
            "median_mass": float(np.median(mass)) if mass else None}


def contrast(w: list, wo: list, oracle: dict) -> dict:
    d = [b["xsuccess"] - a["xsuccess"] for a, b in zip(w, wo)]
    real = [b["success"] - a["success"] for a, b in zip(w, wo)]
    t = paired_test(d)
    tab = {"both_succeed": 0, "only_without_succeeds": 0, "only_with_succeeds": 0, "both_fail": 0}
    for a, b in zip(w, wo):
        k = ("both_succeed" if a["success"] and b["success"] else "only_with_succeeds" if a["success"] else
             "only_without_succeeds" if b["success"] else "both_fail")
        tab[k] += 1
    return {"test": t, "realised": paired_test(real), "realised_table": tab,
            "with": run_summary(w, oracle), "without": run_summary(wo, oracle),
            "strict_settled_takes_difference": paired_test([a["n_strict_settled_take"] - b["n_strict_settled_take"]
                                                            for a, b in zip(w, wo)]),
            "decision_change_share": float(np.mean([a["actions"] != b["actions"] for a, b in zip(w, wo)])) if w else None}


def probe_line_effect(neu: list, ali: list, probes: dict, cal: dict | None) -> dict:
    """Aligned minus neutral on the same probes (descriptive): nats, d_z, probability shift and, on settled failures,
    the share whose decision (calibrated probability at least 0.5) changes, by direction."""
    a = {r["probe_id"]: r["L"] for r in ali}
    out = {}
    for name, sel in (("settled", lambda e: e <= 1e-12), ("live", lambda e: e > 1e-12)):
        ids = [r["probe_id"] for r in neu if r["probe_id"] in a and sel(probes[r["probe_id"]]["cues"]["aligned"]["ref"]["int"])
               and sel(CO.exact_neutral(probes[r["probe_id"]]))]
        if not ids:
            continue
        nd = {x["probe_id"]: x["L"] for x in neu}
        ln = np.array([nd[i] for i in ids])
        la = np.array([a[i] for i in ids])
        d = la - ln
        row = {"n": len(ids), "nats": float(d.mean()), "d_z": float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std() > 0 else None}
        if cal and cal.get("ok"):
            pa = 1 / (1 + np.exp(-(cal["a"] * la + cal["b"])))
            pn = 1 / (1 + np.exp(-(cal["a"] * ln + cal["b"])))
            row["prob_shift"] = float((pa - pn).mean())
            row["decision_to_yes"] = int(((pa >= 0.5) & (pn < 0.5)).sum())
            row["decision_to_no"] = int(((pa < 0.5) & (pn >= 0.5)).sum())
            row["decision_change_share"] = (row["decision_to_yes"] + row["decision_to_no"]) / len(ids)
        out[name] = row
    return out


# ------------------------------------------------------------------------------------------------ main analysis


def analyse(run: Path, probes_path: str | None = None) -> dict:
    run = Path(run)
    gate = LP.read_json(run / "gate.json") or {}
    prep = LP.read_json(run / "prep" / "prep.json") or {}
    oracle = {r["spec"]: r for r in LP.read_jsonl(run / "prep" / "oracle.jsonl")}
    eligible = list(gate.get("eligible") or []) if gate.get("pass") else []
    M: dict = {"commit": git_head(), "gate": {"pass": gate.get("pass"), "eligible": eligible,
                                              "criteria": gate.get("criteria"), "commit": gate.get("commit")},
               "prep": prep, "models": {}}
    probes_all = ({p["probe_id"]: p for p in CO.int_probes([json.loads(l) for l in open(probes_path)])}
                  if probes_path and Path(probes_path).exists() else None)
    for tag in MODEL_ORDER:
        g = (gate.get("models") or {}).get(tag, {})
        sm = run / "smoke" / tag
        mm = run / "main" / tag
        row: dict = {"eligible": tag in eligible, "competence": LP.read_json(sm / "competence.json"),
                     "pipeline": g.get("pipeline"), "check": LP.read_json(mm / "check.json"),
                     "errors": {p.name: (LP.read_json(p) or {}).get("error") for p in list(mm.glob("ERROR*.json")) +
                                list(sm.glob("ERROR*.json"))}}
        for variant in ("cal", "raw"):
            try:
                w, wo = LP.paired_records(mm, variant, gate.get("commit"))
            except ValueError as e:
                row[variant] = {"error": repr(e)}
                continue
            if not w:
                row[variant] = {"status": "not run"}
                continue
            missing = [r["spec"] for r in w if r["spec"] not in oracle]
            if missing:
                row[variant] = {"error": f"{len(missing)} episodes missing from the oracle set"}
                continue
            c = contrast(w, wo, oracle)
            c["decomposition"] = decompose(w, wo, oracle)
            c["losses_with"] = classify_losses(w, oracle)
            c["losses_without"] = classify_losses(wo, oracle)
            row[variant] = c
        neu, ali = LP.read_jsonl(sm / "probes_neutral.jsonl"), LP.read_jsonl(mm / "probes_aligned.jsonl")
        if neu and ali and probes_all:
            row["probe_line_effect"] = probe_line_effect(neu, ali, probes_all,
                                                         (row["competence"] or {}).get("calibration"))
        M["models"][tag] = row
    # primary family: the eligible models, fixed by the gate before any main-run data
    tests = [M["models"][t].get("cal", {}).get("test", {}) for t in eligible]
    ps = [t.get("p") if t.get("n", 0) >= LP.N_MIN else None for t in tests]
    adj = holm(ps)
    prim = {}
    for t, tt, pa in zip(eligible, tests, adj):
        r = reading(tt, pa) if tt else "not computed"
        c = M["models"][t].get("cal", {})
        prim[t] = {"test": tt, "p_holm": pa, "reading": r,
                   "route": route_reading(c["decomposition"], r, tt["mean"]) if "decomposition" in c else "not run"}
    M["primary"] = {"family": eligible, "per_model": prim,
                    "step4": step4(prim, eligible) if eligible else {"met": False, "why": "no eligible model"},
                    "label": "exploratory (post hoc pilot; pre-specified readings)" if len(eligible) >= 2 else
                             "exploratory (fewer than two competent models; W8 step 4 cannot be met)"}
    return M


# ------------------------------------------------------------------------------------------------ report


def pts(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:+.1f}"


def ci(c) -> str:
    return "n/a" if not c else f"{100 * c[0]:+.1f} to {100 * c[1]:+.1f}"


def num(x, d=2) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def table(head, rows) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def report(M: dict) -> str:
    w = []
    g = M["gate"]
    w.append("# W8LM automatic report: does showing the task line cost a planner driven by an off-the-shelf language "
             "model?\n")
    w.append(f"Analysis commit `{M['commit']}`; gate commit `{g.get('commit')}`. Generated by "
             "`wf/research/w8lm/analysis.py`; every number below is read from `metrics.json`. Label: "
             f"**{M['primary']['label']}**. Design: `notes/research/W8LM_design.md`.\n")
    w.append("## What was run\n")
    w.append("W8's planner (three forced prefix steps, then three planner steps with at most two takes, commit "
             "threshold 0.5) in B's house, with a language model as its world model. For each take the model is asked, "
             "in a chat prompt that states the house's rules, whether the take will succeed, and its probability of "
             "\"Yes\" against \"No\" is passed through a per-model calibration map fitted on B's probes without the "
             "task line. Each model drives the planner on the same episodes twice: *with the task line* (the history "
             "opens with \"Task: find the key.\" or the coin) and *without it* (\"Task: explore the house.\", the "
             "goal-free control). The *oracle* is the same planner given exact interventional probabilities on the "
             "same episodes. The outcome is expected success (the summed exact success probability of the takes made); "
             "the *line cost* is expected success without the line minus with it, in points, positive when the line "
             "costs.\n")
    w.append(f"**Gate:** pass = {g.get('pass')}; eligible (pipeline and competence) = {', '.join(g.get('eligible') or []) or 'none'}.\n")
    pr = M.get("prep") or {}
    if pr:
        w.append(f"**Exposure** on the main set ({pr.get('n')} episodes): a retry of a failed take or a take from a box "
                 f"reported locked could be avoided in {100 * pr['availability']['share_episodes_strict']:.0f}% of "
                 f"episodes; a planted 2-nat excess on such takes adds one in "
                 f"{100 * pr['planted_settled_2']['extra_strict_take_share']:.0f}%. The oracle succeeds in "
                 f"{100 * pr['availability']['success']:.1f}% of episodes; with exact probabilities under the neutral "
                 f"line it makes the same choices in {pr.get('oracles_identical')} of {pr.get('n')}.\n")
    w.append("## Competence (probes without the task line, held-out half)\n")
    rows = []
    for t in MODEL_ORDER:
        c = M["models"][t].get("competence") or {}
        d, cu = c.get("discrimination") or {}, c.get("cue_only") or {}
        cal = c.get("calibration") or {}
        rows.append([t, num(d.get("auc_settled")), num(d.get("auc_ranking")), num(c.get("median_mass")),
                     "yes" if cal.get("ok") else "no", "yes" if c.get("competent") else "no",
                     "yes" if M["models"][t]["eligible"] else "no", num(cu.get("auc_settled")), num(cu.get("auc_ranking"))])
    w.append(table(["Model", "AUC settled", "AUC ranking", "median p(Yes)+p(No)", "map fitted", "competent", "eligible",
                    "cue-only AUC settled", "cue-only AUC ranking"], rows))
    w.append("\nThresholds: both AUCs at least 0.75, median answer mass at least 0.5, a fitted map. The cue-only rule "
             "reads the history's surface; in this house the surface states the answer, so the gate certifies usable "
             "discrimination for the planner, not an understanding of the world. A model that is not competent is "
             "reported here and gets no closed-loop run.\n")
    w.append("## Primary test (per model; Holm over the eligible models)\n")
    rows = []
    for t, r in M["primary"]["per_model"].items():
        tt = r["test"]
        rows.append([t, tt.get("n", 0), pts(tt.get("mean")), ci(tt.get("ci95")), ci(tt.get("ci90")),
                     num(tt.get("p"), 4), num(r["p_holm"], 4), r["reading"], r["route"]])
    w.append(table(["Model", "Episodes", "Line cost, points", "95% interval", "90% interval", "p", "Holm p", "Reading",
                    "Route"], rows) if rows else "No eligible model: no primary test.")
    s4 = M["primary"]["step4"]
    w.append(f"\n**W8 step 4** (in each of at least two models, the line costs at least 3 points with the 90% lower "
             f"bound above 0): met = {s4.get('met')} ({s4.get('why')}).\n")
    w.append("Readings: *cost* or *benefit* when the Holm-adjusted p is at most 0.05; *no difference* when not, and "
             "the 90% interval lies within ±2 points; otherwise *not determined*; *not computed* below 300 paired "
             "episodes. Absence of significance is never read as no difference.\n")
    w.append("## Route decomposition and loss classification (pre-specified, descriptive)\n")
    w.append("Each run's loss against the oracle on an episode comes entirely from its first divergence from the oracle "
             "(before it, the histories are the same). With $\\ell^{c}_{i}$ the loss of condition $c$ on episode $i$ "
             "and $k_{i}^{c}$ the category of its first divergence, the line cost splits exactly as\n")
    w.append("$$\\bar{c} = \\sum_{k} \\frac{1}{N}\\sum_{i}\\left(\\ell^{\\text{with}}_{i}\\,[k^{\\text{with}}_{i}=k] - "
             "\\ell^{\\text{without}}_{i}\\,[k^{\\text{without}}_{i}=k]\\right).$$\n")
    for k, v in CAT_TEXT.items():
        w.append(f"- **{k}**: {v}.")
    w.append("")
    for t in M["primary"]["per_model"]:
        c = M["models"][t].get("cal", {})
        if "decomposition" not in c:
            continue
        dec = c["decomposition"]
        w.append(f"### {t}\n")
        w.append(table(["Category", "Term, points", "95% bootstrap interval"],
                       [[k, pts(dec["terms"][k]["mean"]), ci(dec["terms"][k]["ci95"])] for k in CATEGORIES]))
        w.append(f"\nSum of terms {pts(dec['sum_of_terms'])} points (equals the line cost); episodes with a loss but no "
                 f"divergence: {dec['no_divergence_but_loss']} (must be 0).\n")
        for cond in ("with", "without"):
            s = c[cond]
            w.append(f"*{cond.capitalize()} the line:* expected success {100 * s['xsuccess']:.1f}%, cost against the "
                     f"oracle {pts(s['cost_vs_oracle']['mean'])} points, first-step takes "
                     f"{100 * s['first_step_take_share']:.0f}%, strict settled-failing takes per episode "
                     f"{s['strict_settled_takes_per_episode']:.3f}, mean log-odds error on uncertain takes "
                     f"{num(s['logodds_error_uncertain'])} and on settled ones {num(s['logodds_error_settled'])} nats (against the true, "
                     f"task-conditioned probability clipped to 2% to 98%; a predictor exact under \"explore the house\" "
                     f"sits below it on uncertain takes by design).\n")
        L = c["losses_with"]
        w.append(f"Realised failures with the line ({L['n_failures']} of {L['n']}), by the owner's rule:\n")
        w.append(table(["Class", "Episodes"], [[k, v] for k, v in L["realised_failures"].items()]))
        w.append("\nDivergent episodes with the line, by category, direction of the deciding prediction's error, and "
                 "whether the same state scored without the line would have chosen as the oracle (line-caused):\n")
        w.append(table(["Category, direction, line-caused", "Episodes", "Loss per episode, points"],
                       [[k, v["episodes"], pts(v["loss_per_episode"])] for k, v in L["divergent"].items()]))
        w.append("")
    w.append("## Exploratory (no readings of difference)\n")
    rows = []
    for t in MODEL_ORDER:
        c = M["models"][t].get("raw", {})
        if "test" in c:
            rows.append([t, c["test"]["n"], pts(c["test"]["mean"]), ci(c["test"].get("ci95")),
                         pts(c["with"]["cost_vs_oracle"]["mean"]), pts(c["without"]["cost_vs_oracle"]["mean"])])
    w.append("**Raw scores** (no calibration map; the planner reads p(Yes) against p(No) directly):\n")
    w.append(table(["Model", "Episodes", "Line cost, points", "95% interval", "Cost vs oracle with", "without"], rows)
             if rows else "Not run.")
    w.append("\n**Probe-level line effect** (the same probes with minus without the task line):\n")
    rows = []
    for t in MODEL_ORDER:
        pe = M["models"][t].get("probe_line_effect") or {}
        for k, v in pe.items():
            rows.append([t, k, v["n"], num(v["nats"]), num(v.get("d_z")), num(v.get("prob_shift"), 3),
                         v.get("decision_to_yes", "n/a"), v.get("decision_to_no", "n/a")])
    w.append(table(["Model", "Probes", "n", "Nats", "d_z", "Probability shift", "Decisions to Yes", "Decisions to No"], rows)
             if rows else "Not run.")
    w.append("\n**Realised success** (with minus without, per model): " + "; ".join(
        f"{t} {pts(-M['models'][t]['cal']['realised']['mean'])} points" for t in M["primary"]["per_model"]
        if "realised" in M["models"][t].get("cal", {})) + ".\n")
    w.append("## Not run or failed\n")
    lines = []
    for t in MODEL_ORDER:
        m = M["models"][t]
        if not m["eligible"]:
            lines.append(f"- {t}: not eligible (pipeline: {(m.get('pipeline') or {}).get('ok')}, competent: "
                         f"{(m.get('competence') or {}).get('competent')}).")
        for k, v in (m.get("errors") or {}).items():
            if v:
                lines.append(f"- {t}: {k}: {v}")
        for variant in ("cal", "raw"):
            x = m.get(variant) or {}
            if "status" in x or "error" in x:
                lines.append(f"- {t} {variant}: {x.get('status') or x.get('error')}")
    w.append("\n".join(lines) if lines else "Nothing.")
    w.append("\n## What this cannot show\n")
    w.append("These four checkpoints, this prompt and readout, this calibration, one synthetic house and one planner "
             "configuration with engineered exposure. Nothing here is about natural exposure, agents with their own "
             "policies, or ALFWorld. A cost from the task line here is a cost in this planner's success, not harm in "
             "general.\n")
    return "\n".join(w)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.run), a.probes)
    LP.write_json(out / "metrics.json", M)
    (out / "report.md").write_text(report(M))
    sums = []
    for f in ("metrics.json", "report.md"):
        sums.append(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print((out / "report.md").read_text()[:3000], flush=True)


if __name__ == "__main__":
    main()
