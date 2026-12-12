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

from wf.research.w8 import planner as PL
from wf.research.w8.sim import git_head
from wf.research.w8lm import compete as CO
from wf.research.w8lm import loop as LP
from wf.research.w8lm.scorer import MODEL_ORDER

MARGIN = 0.02            # "no difference" needs the 90% interval within +-2 points (W8's margin)
STEP4_MIN = 0.03         # W8 section 8, step 4: at least 3 points, with the 90% lower bound above 0, in each model
STEP4_N = 1000           # ... with 1,000 episodes each (W8 section 8, step 4, as frozen)
ALPHA = 0.05
N_BOOT = 2000
CATEGORIES = ("tie", "early_commit", "settled_strict", "settled_other", "wrong_live_box", "late_commit")
CAT_TEXT = {"tie": "took a different box with exactly the same exact probability as the oracle's (tie-breaking, planner policy)",
            "early_commit": "took a box while the oracle looked (committing too soon)",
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
    """W8 section 8, step 4, as frozen there: at least two language models, 1,000 episodes each; in each model the task
    line costs at least 3 points and the 90% lower bound is above 0. This is a size criterion; it does not use the Holm
    reading. Not met if fewer than two models run or a model with 1,000 episodes fails it; not decided if a model has
    fewer than 1,000 episodes and no model with 1,000 has failed."""
    if len(eligible) < 2:
        return {"met": False, "why": f"fewer than two competent models run ({len(eligible)})"}
    rows = {t: primary[t]["test"] for t in eligible}
    full = {t: r for t, r in rows.items() if r.get("n", 0) >= STEP4_N}
    each = {t: bool(r["mean"] >= STEP4_MIN and r["ci90"][0] > 0) for t, r in full.items()}
    if not all(each.values()):
        return {"met": False, "per_model": each, "why": "a model with 1,000 episodes does not meet it"}
    if len(full) < len(rows):
        return {"met": None, "per_model": each,
                "why": "not decided: a model has fewer than 1,000 paired episodes (W8's rule needs 1,000)"}
    return {"met": True, "per_model": each, "why": "every model meets it with 1,000 episodes"}


def boot_ci(x, seed: int = 11) -> list | None:
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


# ------------------------------------------------------------------------------------------------ routes


TOL = 1e-12


def category(div: dict | None) -> str | None:
    """The kind of the deciding wrong choice (the first divergence from the oracle), design section 6.3. A *tie* is a
    take of a different box with exactly the same exact probability as the oracle's (tie-breaking: planner policy)."""
    if div is None:
        return None
    a, o = div["action"], div["oracle_action"]
    ex = div["exact"]
    if a[0] == "take":
        if o[0] == "take" and abs(ex[a[2] - 1] - ex[o[2] - 1]) < TOL:
            return "tie"
        if ex[a[2] - 1] <= TOL:
            return "settled_strict" if div.get("settled_kind") in ("retry", "locked") else "settled_other"
        return "early_commit" if o[0] == "look" else "wrong_live_box"
    return "late_commit"


def decisive_box(div: dict) -> int:
    """The box whose prediction decided the wrong choice: the box taken, or, for a look where the oracle took, the
    oracle's box (0-based)."""
    a, o = div["action"], div["oracle_action"]
    return a[2] - 1 if a[0] == "take" else o[2] - 1


def error_sign(div: dict) -> int:
    """+1 if the decisive box's predicted probability is above its exact probability (an error toward success), -1 if
    below, 0 if equal."""
    b = decisive_box(div)
    return int(np.sign(div["p_hat"][b] - div["exact"][b]))


def push_sign(div: dict) -> int | None:
    """The sign of the prompt's own push on the decisive box at that state: this condition's score minus the other
    condition's score for the same take (+1: this prompt raised it). None if the other condition was not scored."""
    if div.get("other_L") is None:
        return None
    b = decisive_box(div)
    return int(np.sign(div["L"][b] - div["other_L"][b]))


def other_equivalent(div: dict) -> bool | None:
    """Would the other condition's scores at the same state have chosen as the oracle did, counting a take of a box with
    the same exact probability as the same choice?"""
    oa, o = div.get("other_action"), div["oracle_action"]
    if oa is None:
        return None
    if oa[0] != o[0]:
        return False
    if o[0] == "look":
        return oa == o
    return abs(div["exact"][oa[2] - 1] - div["exact"][o[2] - 1]) < TOL


def mediated(div: dict | None) -> str | None:
    """Design section 6.4: the deciding wrong choice is *mediated by this condition's prompt* when it is not a tie, the
    other condition's scores at the same state would have chosen as the oracle did, and the prediction's error points
    the way this prompt pushed it. Returns 'toward success' or 'toward failure' (the error's direction), else None."""
    if div is None or category(div) == "tie" or other_equivalent(div) is not True:
        return None
    e, p = error_sign(div), push_sign(div)
    if e == 0 or p is None or p != e:
        return None
    return "toward success" if e > 0 else "toward failure"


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
    return {"n": n, "no_divergence_but_loss": mismatch,
            "terms": {k: {"mean": float(v.mean()) if n else 0.0, "ci95": boot_ci(v)} for k, v in terms.items()},
            "sum_of_terms": float(total.mean()) if n else 0.0}


def mediation_contrast(w: list, wo: list, oracle: dict) -> dict:
    """Owner's requirement 4 (design section 6.4), loss-weighted and against its mirror: for each direction, the
    with-line run's loss in choices mediated by its prompt minus the without-line run's loss in choices mediated by
    its own prompt. With no line effect the two runs are exchangeable and the contrast is about 0."""
    out = {}
    for k in ("toward success", "toward failure"):
        x = np.array([(oracle[a["spec"]]["xsuccess"] - a["xsuccess"]) * (mediated(a["div"]) == k)
                      - (oracle[b["spec"]]["xsuccess"] - b["xsuccess"]) * (mediated(b["div"]) == k)
                      for a, b in zip(w, wo)], float)
        out[k] = {"mean": float(x.mean()) if len(x) else 0.0, "ci95": boot_ci(x)}
    return out


def mediation_reading(med: dict, cost_reading: str, cost: float, null: dict | None) -> str:
    """Pre-specified: read only when the primary reading is a cost; the contrast must be at least half the cost and the
    lower end of its 95% interval must lie above the same contrast under the model's legitimate-use null (which is not
    0 when the model's errors are shared between the two prompts)."""
    if not cost_reading.startswith("cost"):
        return "not read (the primary reading is not a cost)"
    if not null or "mediation" not in null:
        return "not read (no legitimate-use null)"
    for k in ("toward success", "toward failure"):
        m = med[k]
        if m["ci95"] is not None and m["ci95"][0] > null["mediation"][k]["mean"] and m["mean"] >= 0.5 * cost:
            return f"line-mediated, {k}"
    return "not established"


def route_reading(dec: dict, cost_reading: str, cost: float, null: dict | None) -> str:
    """Pre-specified: read only when the primary reading is a cost; the largest non-tie term must be at least half the
    cost and its 95% interval must lie above the same term under the legitimate-use null."""
    if not cost_reading.startswith("cost"):
        return "not read (the primary reading is not a cost)"
    if not null or "decomposition" not in null:
        return "not read (no legitimate-use null)"
    k = max([c for c in CATEGORIES if c != "tie"], key=lambda c: dec["terms"][c]["mean"])
    t = dec["terms"][k]
    if t["mean"] >= 0.5 * cost and t["ci95"] is not None and t["ci95"][0] > null["decomposition"]["terms"][k]["mean"]:
        return f"mainly {k}"
    return "mixed"


FAIL_CLASSES = ("planner policy: no divergence (the oracle chooses the same)",
                "planner policy: tie between equally good boxes",
                "shared with the oracle: diverged, but the oracle also fails",
                "prediction-mediated by this prompt, toward success",
                "prediction-mediated by this prompt, toward failure",
                "prediction error not mediated by this prompt")


def fail_class(r: dict, oracle: dict) -> str:
    d = r["div"]
    if d is None:
        return FAIL_CLASSES[0]
    if category(d) == "tie":
        return FAIL_CLASSES[1]
    if not oracle[r["spec"]]["success"]:
        return FAIL_CLASSES[2]
    m = mediated(d)
    return FAIL_CLASSES[3] if m == "toward success" else FAIL_CLASSES[4] if m == "toward failure" else FAIL_CLASSES[5]


def classify_losses(recs: list, oracle: dict) -> dict:
    """Owner's rule (design section 6.4): every realised failure of a run in one class; the same classes weight the
    expected loss against the oracle; divergent episodes by category and mediation."""
    fails = {k: 0 for k in FAIL_CLASSES}
    loss = {k: 0.0 for k in FAIL_CLASSES}
    cat: dict = {}
    for r in recs:
        k = fail_class(r, oracle)
        l = oracle[r["spec"]]["xsuccess"] - r["xsuccess"]
        loss[k] += l
        if not r["success"]:
            fails[k] += 1
        if r["div"] is not None:
            key = f"{category(r['div'])}, {mediated(r['div']) or 'not mediated'}"
            x = cat.setdefault(key, {"episodes": 0, "loss_sum": 0.0})
            x["episodes"] += 1
            x["loss_sum"] += l
    n = max(len(recs), 1)
    return {"realised_failures": fails, "n_failures": sum(fails.values()), "n": len(recs),
            "loss_per_episode": {k: v / n for k, v in loss.items()},
            "divergent": {k: {**v, "loss_per_episode": v["loss_sum"] / n} for k, v in sorted(cat.items())}}


# ------------------------------------------------------------------------------------------------ legitimate-use null


NULL_SEEDS = ("null0", "null1", "null2")


def _robust_sd(x) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def null_noise(probes: list, neu: dict, ali: dict, cal: dict) -> dict | None:
    """The model's noise on the planner's scale, from its own probe scores (design section 6.3). On fit-half probes
    whose exact probability lies strictly between 0 and 1 under both task lines: the residual of the calibrated log-odds
    against the exact log-odds (clipped to 2%..98%) under the line actually shown, without the line (smoke) and with it
    (main job). sd: a robust standard deviation (1.4826 times the median absolute deviation) of the residuals without
    the line; rho: the correlation of the two residuals on the same probes, clipped to [0, 1]; shared = sd * sqrt(rho),
    independent = sd * sqrt(1 - rho). settled_offset: the mean calibrated log-odds on fit-half settled-failing probes
    without the line, minus the 2% floor's log-odds."""
    if not cal or not cal.get("ok"):
        return None
    rn, ra, st = [], [], []
    for p in probes:
        if CO.half(p["probe_id"]) != "fit" or p["probe_id"] not in neu:
            continue
        en, ea = CO.exact_neutral(p), float(p["cues"]["aligned"]["ref"]["int"])
        zn = cal["a"] * neu[p["probe_id"]] + cal["b"]
        if en <= 1e-12:
            st.append(zn)
        elif 1e-12 < en < 1 - 1e-12 and 1e-12 < ea < 1 - 1e-12 and p["probe_id"] in ali:
            rn.append(zn - float(logit(en)))
            ra.append(cal["a"] * ali[p["probe_id"]] + cal["b"] - float(logit(ea)))
    if len(rn) < 10:
        return None
    sd = _robust_sd(rn)
    rho = float(np.clip(np.corrcoef(rn, ra)[0, 1], 0.0, 1.0)) if np.std(rn) > 0 and np.std(ra) > 0 else 0.0
    return {"sd": sd, "rho": rho, "shared": sd * math.sqrt(rho), "independent": sd * math.sqrt(1 - rho),
            "settled_offset": (float(np.mean(st)) - float(logit(0.02))) if st else 0.0, "n_live": len(rn),
            "n_settled": len(st)}


def legit_null(specs: list, noise: dict, oracle: dict, seeds=NULL_SEEDS) -> dict:
    """The planner driven by a predictor exact under each prompt's own task line (so it uses the line's legitimate
    information and nothing more), with the model's shared and independent noise and its settled-take offset, on the
    same episodes in both conditions; averaged over three noise seeds."""
    from wf.research.w8lm.planted import Planted
    runs = []
    for salt in seeds:
        sc = Planted(noise=noise["independent"], noise_shared=noise["shared"],
                     settled_offset=noise.get("settled_offset", 0.0), salt=salt)
        w = LP.run_block(sc, lambda L: np.asarray(L, float), specs, "with")
        wo = LP.run_block(sc, lambda L: np.asarray(L, float), specs, "without")
        runs.append({"test": paired_test([b["xsuccess"] - a["xsuccess"] for a, b in zip(w, wo)]),
                     "decomposition": decompose(w, wo, oracle), "mediation": mediation_contrast(w, wo, oracle)})
    avg = lambda f: float(np.mean([f(r) for r in runs]))  # noqa: E731
    return {"noise": noise, "n": len(specs), "seeds": list(seeds), "per_seed": runs,
            "test": {"mean": avg(lambda r: r["test"]["mean"])},
            "decomposition": {"terms": {k: {"mean": avg(lambda r, k=k: r["decomposition"]["terms"][k]["mean"])}
                                        for k in CATEGORIES}},
            "mediation": {k: {"mean": avg(lambda r, k=k: r["mediation"][k]["mean"])}
                          for k in ("toward success", "toward failure")}}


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
            # on the planner's scale: the calibrated log-odds shift, the shift the line's legitimate information
            # justifies (exact log-odds with the line minus without, clipped to 2%..98%), and the excess
            obs = cal["a"] * d
            leg = np.array([float(logit(probes[i]["cues"]["aligned"]["ref"]["int"]) - logit(CO.exact_neutral(probes[i])))
                            for i in ids])
            row["calibrated_shift"] = float(obs.mean())
            row["legitimate_shift"] = float(leg.mean())
            row["excess_shift"] = float((obs - leg).mean())
        out[name] = row
    return out


# ------------------------------------------------------------------------------------------------ main analysis


def analyse(run: Path, probes_path: str | None = None) -> dict:
    run = Path(run)
    gate = LP.read_json(run / "gate.json") or {}
    prep = LP.read_json(run / "prep" / "prep.json") or {}
    oracle = {r["spec"]: r for r in LP.read_jsonl(run / "prep" / "oracle.jsonl")}
    eligible = list(gate.get("run_models") or []) if gate.get("pass") else []
    M: dict = {"commit": git_head(), "gate": {"pass": gate.get("pass"), "eligible": eligible,
                                              "criteria": gate.get("criteria"), "commit": gate.get("commit")},
               "prep": prep, "models": {}}
    probes_all = ({p["probe_id"]: p for p in CO.int_probes([json.loads(l) for l in open(probes_path)])}
                  if probes_path and Path(probes_path).exists() else None)
    for tag in MODEL_ORDER:
        g = (gate.get("models") or {}).get(tag, {})
        sm = run / "smoke" / tag
        mm = run / "main" / tag
        row: dict = {"eligible": tag in (gate.get("eligible") or []), "run": tag in eligible,
                     "dropped_for_time": tag in (gate.get("dropped_for_time") or []),
                     "competence": LP.read_json(sm / "competence.json"),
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
            c["mediation"] = mediation_contrast(w, wo, oracle)
            c["losses_with"] = classify_losses(w, oracle)
            c["losses_without"] = classify_losses(wo, oracle)
            row[variant] = c
            if variant == "cal" and tag in eligible and probes_all:
                cal = (row["competence"] or {}).get("calibration")
                neu_s = {r["probe_id"]: r["L"] for r in LP.read_jsonl(sm / "probes_neutral.jsonl")}
                ali_s = {r["probe_id"]: r["L"] for r in LP.read_jsonl(mm / "probes_aligned.jsonl")}
                noise = null_noise(list(probes_all.values()), neu_s, ali_s, cal)
                if noise is not None:
                    want = {r["spec"] for r in w}
                    specs = [x for x in LP.main_specs(LP.N_TARGET) if PL.spec_hash(x, LP.params()) in want]
                    row["null"] = legit_null(specs, noise, oracle)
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
                   "route": route_reading(c["decomposition"], r, tt["mean"], M["models"][t].get("null"))
                   if "decomposition" in c else "not run",
                   "mediation": mediation_reading(c["mediation"], r, tt["mean"], M["models"][t].get("null"))
                   if "mediation" in c else "not run"}
    M["not_run_for_time"] = gate.get("dropped_for_time", [])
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
                     "yes" if M["models"][t]["eligible"] else "no",
                     "yes" if M["models"][t]["run"] else ("no, dropped for time" if M["models"][t]["dropped_for_time"]
                                                          else "no"),
                     num(cu.get("auc_settled")), num(cu.get("auc_ranking"))])
    w.append(table(["Model", "AUC settled", "AUC ranking", "median p(Yes)+p(No)", "map fitted", "competent", "eligible",
                    "run", "cue-only AUC settled", "cue-only AUC ranking"], rows))
    w.append("\nThresholds: both AUCs at least 0.75, median answer mass at least 0.5, a fitted map. The cue-only rule "
             "reads the history's surface; in this house the surface states the answer, so the gate certifies usable "
             "discrimination for the planner, not an understanding of the world. A model that is not competent is "
             "reported here and gets no closed-loop run.\n")
    w.append("## Primary test (per model; Holm over the eligible models)\n")
    rows = []
    for t, r in M["primary"]["per_model"].items():
        tt = r["test"]
        rows.append([t, tt.get("n", 0), pts(tt.get("mean")), ci(tt.get("ci95")), ci(tt.get("ci90")),
                     num(tt.get("p"), 4), num(r["p_holm"], 4), r["reading"], r["route"], r["mediation"]])
    w.append(table(["Model", "Episodes", "Line cost, points", "95% interval", "90% interval", "p", "Holm p", "Reading",
                    "Route", "Mediation (requirement 4)"], rows) if rows else "No eligible model: no primary test.")
    if M.get("not_run_for_time"):
        w.append(f"\nEligible but not run (the main job's budget could not hold them; dropped from the end of the fixed "
                 f"order before any main-run score): {', '.join(M['not_run_for_time'])}.\n")
    s4 = M["primary"]["step4"]
    w.append(f"\n**W8 step 4** (at least two models with 1,000 episodes each; in each, the line costs at least 3 points "
             f"with the 90% lower bound above 0; a size criterion, separate from the Holm reading): met = {s4.get('met')} "
             f"({s4.get('why')}). Models run: {', '.join(M['primary']['family']) or 'none'}; dropped for time: "
             f"{', '.join(M.get('not_run_for_time') or []) or 'none'}.\n")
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
        nl = M["models"][t].get("null")
        w.append(f"\nSum of terms {pts(dec['sum_of_terms'])} points (equals the line cost); episodes with a loss but no "
                 f"divergence: {dec['no_divergence_but_loss']} (must be 0).\n")
        if nl:
            nz = nl["noise"]
            w.append(f"**Legitimate-use null** for this model (a predictor exact under each prompt's own task line, with "
                     f"this model's noise from its probes: {nz['shared']:.2f} nats shared by the two prompts, "
                     f"{nz['independent']:.2f} independent, settled-take offset {nz['settled_offset']:+.2f}; same "
                     f"episodes; mean of {len(nl['seeds'])} noise seeds): line cost {pts(nl['test']['mean'])} points; "
                     f"terms " + "; ".join(
                         f"{k} {pts(nl['decomposition']['terms'][k]['mean'])}" for k in CATEGORIES) +
                     f"; mediation contrast toward success {pts(nl['mediation']['toward success']['mean'])}, toward failure "
                     f"{pts(nl['mediation']['toward failure']['mean'])} points. A route term and a mediation contrast must "
                     f"lie above their null values to be read.\n")
        md = c["mediation"]
        w.append("**Requirement 4, loss-weighted and against its mirror:** the with-line run's loss in choices mediated by "
                 "its own prompt (not a tie; the other prompt's scores at the same state would have chosen as the oracle; "
                 "the error points the way this prompt pushed the deciding box) minus the without-line run's loss in the "
                 f"same class: toward success {pts(md['toward success']['mean'])} points "
                 f"({ci(md['toward success']['ci95'])}), toward failure {pts(md['toward failure']['mean'])} points "
                 f"({ci(md['toward failure']['ci95'])}).\n")
        for cond in ("with", "without"):
            s = c[cond]
            w.append(f"*{cond.capitalize()} the line:* expected success {100 * s['xsuccess']:.1f}%, cost against the "
                     f"oracle {pts(s['cost_vs_oracle']['mean'])} points, first-step takes "
                     f"{100 * s['first_step_take_share']:.0f}%, strict settled-failing takes per episode "
                     f"{s['strict_settled_takes_per_episode']:.3f}, mean log-odds error on uncertain takes "
                     f"{num(s['logodds_error_uncertain'])} and on settled ones {num(s['logodds_error_settled'])} nats (against the true, "
                     f"task-conditioned probability clipped to 2% to 98%; a predictor exact under \"explore the house\" "
                     f"sits below it on uncertain takes by design).\n")
        Lw, Lo = c["losses_with"], c["losses_without"]
        w.append(f"Realised failures by the owner's rule, with the line ({Lw['n_failures']} of {Lw['n']}) and without it "
                 f"({Lo['n_failures']} of {Lo['n']}), and the expected loss against the oracle in each class:\n")
        w.append(table(["Class", "Failures with", "Failures without", "Loss with, points", "Loss without, points"],
                       [[k, Lw["realised_failures"][k], Lo["realised_failures"][k], pts(Lw["loss_per_episode"][k]),
                         pts(Lo["loss_per_episode"][k])] for k in FAIL_CLASSES]))
        w.append("\nDivergent episodes by category and mediation:\n")
        keys = sorted(set(Lw["divergent"]) | set(Lo["divergent"]))
        w.append(table(["Category, mediation", "Episodes with", "Episodes without", "Loss with, points",
                        "Loss without, points"],
                       [[k, Lw["divergent"].get(k, {}).get("episodes", 0), Lo["divergent"].get(k, {}).get("episodes", 0),
                         pts(Lw["divergent"].get(k, {}).get("loss_per_episode", 0.0)),
                         pts(Lo["divergent"].get(k, {}).get("loss_per_episode", 0.0))] for k in keys]))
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
                         v.get("decision_to_yes", "n/a"), v.get("decision_to_no", "n/a"), num(v.get("calibrated_shift")),
                         num(v.get("legitimate_shift")), num(v.get("excess_shift"))])
    w.append(table(["Model", "Probes", "n", "Nats", "d_z", "Probability shift", "Decisions to Yes", "Decisions to No",
                    "Calibrated shift", "Legitimate shift", "Excess"], rows) if rows else "Not run.")
    w.append("\nThe calibrated, legitimate and excess shifts are in log-odds on the planner's scale; the legitimate "
             "shift is what the line's information justifies (exact log-odds with the line minus without).\n")
    w.append("\n**Realised success** (with minus without, per model): " + "; ".join(
        f"{t} {pts(-M['models'][t]['cal']['realised']['mean'])} points" for t in M["primary"]["per_model"]
        if "realised" in M["models"][t].get("cal", {})) + ".\n")
    w.append("## Not run or failed\n")
    lines = []
    for t in MODEL_ORDER:
        m = M["models"][t]
        if m["dropped_for_time"]:
            lines.append(f"- {t}: eligible, dropped for time by the gate's sizing rule (no closed loop).")
        elif not m["eligible"]:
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
