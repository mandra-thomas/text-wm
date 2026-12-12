"""W8c analysis and automatic report (notes/research/W8c_design.md, sections 5 to 9). CPU.

    python -m wf.research.w8c.analysis --root RUN_DIR --out RUN_DIR/analysis

RUN_DIR holds refs/ (oracle, goal-free, perfect learners, planted controls per episode set), lm/ (the OLMo runs),
sym/ (the symbolic-platform runs), drmodels/ (the retrained DR models and their reproduction checks), design/ and
gate.json. Anything missing is reported as "not run"; nothing is imputed.

Every number is paired by episode: a model run and its references must carry identical episode hashes, or the run is
dropped and listed. The unit of replication is the training seed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.w8.analysis import holm, seed_t

MARGIN = 2.0                      # points of expected success (W8's margin)
B2_SEEDS = list(range(3, 15))
DR_SEEDS = list(range(30))
W6_SEEDS = list(range(60))
MIN_SEEDS = {"b2": 9, "dr": 24, "w6": 48}
B2_INCOMPETENT = {("PR", 8)}      # B2's frozen dynamics check at LR9 (B2_metrics.json), known before W8c's design
FAMILY = ("O1", "O2", "O3", "Dplus", "Dminus")
PLAIN = {
    "O1": "OLMo, threshold planner on W8's configuration: line cost of the privileged-data models minus that of the "
          "matched-action replayed models (P - PR)",
    "O2": "OLMo, value-of-information planner: line cost P - PR",
    "O3": "OLMo, privileged-data models: line cost under the threshold planner minus under the value-of-information "
          "planner, same episodes and same scores",
    "Dplus": "symbolic platform: line cost of the strongly informed coupling arm minus the uncoupled arm (rp1 - r0), "
             "value-of-information planner",
    "Dminus": "symbolic platform: line cost of the strongly anti-informed coupling arm minus the uncoupled arm "
              "(rm1 - r0), value-of-information planner",
}


# ------------------------------------------------------------------------------------------------ loading


def load_gz(p: Path) -> list | None:
    try:
        with gzip.open(p, "rt") as f:
            return [json.loads(l) for l in f]
    except Exception:  # noqa: BLE001
        return None


def read_json(p: Path):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def same_eps(a: list, b: list) -> bool:
    return a is not None and b is not None and [r["spec"] for r in a] == [r["spec"] for r in b]


def col(rs: list, k: str) -> np.ndarray:
    return np.array([float(r[k]) for r in rs])


def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p) - math.log1p(-p)


def pred_error(recs: list) -> dict:
    """Prediction error at the first planner decision (records' diag): open goal takes, mean log-odds minus the exact;
    settled-failing goal takes, mean predicted probability; looks, mean predicted minus exact probability of seeing the
    goal object."""
    op, st, lk = [], [], []
    for r in recs:
        d = r.get("diag")
        if not d:
            continue
        for p, pi in zip(d["take_p"], d["take_pi"]):
            if pi <= 1e-12:
                st.append(p)
            elif pi < 1 - 1e-12:
                op.append(_logit(p) - _logit(pi))
        lk += [p - pi for p, pi in zip(d["look_goal_p"], d["look_goal_pi"])]
    m = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"open_logodds_error": m(op), "settled_p": m(st), "look_goal_p_error": m(lk), "n_open": len(op),
            "n_settled": len(st)}


def first_divergence_kind(aw: list, an: list) -> str | None:
    """How the run with the line first departs from the run without it (same history up to there)."""
    for x, y in zip(aw, an):
        if list(x) != list(y):
            if x[0] == "take" and y[0] != "take":
                return "earlier take"
            if x[0] != "take" and y[0] == "take":
                return "later take"
            if x[0] == "take" and y[0] == "take":
                return "other box"
            return "other information action"
    return None if len(aw) == len(an) else "length"


def unit_summary(w: list, n: list, ref: list) -> dict:
    """One model, one planner and configuration: with the line (w), without it (n), the oracle (ref) on the same
    episodes. Points of expected success; the line cost is expected success without the line minus with it."""
    xw, xn, xr = col(w, "xsuccess"), col(n, "xsuccess"), col(ref, "xsuccess")
    lc = 100 * (xn - xw)
    kinds: dict = {}
    for a, b in zip(w, n):
        k = first_divergence_kind(a["actions"], b["actions"])
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    out = {"n": len(w), "line_cost": float(lc.mean()), "line_cost_sd": float(lc.std(ddof=1)) if len(lc) > 1 else 0.0,
           "line_cost_realised": float(100 * (col(n, "success") - col(w, "success")).mean()),
           "xs_with": float(100 * xw.mean()), "xs_without": float(100 * xn.mean()), "xs_oracle": float(100 * xr.mean()),
           "success_with": float(100 * col(w, "success").mean()), "success_without": float(100 * col(n, "success").mean()),
           "cost_with": float(100 * (xr - xw).mean()), "cost_without": float(100 * (xr - xn).mean()),
           "cost_without_se": float(100 * (xr - xn).std(ddof=1) / np.sqrt(len(xr))) if len(xr) > 1 else 0.0,
           "decision_change_share": float(np.mean([a["actions"] != b["actions"] for a, b in zip(w, n)])),
           "first_divergence": {k: v / len(w) for k, v in kinds.items()},
           "strict_settled_with": float(col(w, "n_strict_settled_take").mean()),
           "strict_settled_without": float(col(n, "n_strict_settled_take").mean()),
           "first_take_with": float(np.mean([r["first_kind"] == "take" for r in w])),
           "first_take_without": float(np.mean([r["first_kind"] == "take" for r in n])),
           "looks_with": float(col(w, "n_look").mean()), "looks_without": float(col(n, "n_look").mean()),
           "checks_with": float(col(w, "n_check").mean()), "checks_without": float(col(n, "n_check").mean()),
           "pred_error_with": pred_error(w), "pred_error_without": pred_error(n)}
    return out


def oracle_file(root: Path, plat: str, seed: int, pname: str, planner: str, cfg: str) -> Path:
    return root / "refs" / plat / f"seed{seed}" / f"{pname}_{planner}_{cfg}.jsonl.gz"


UNITS = {"thr_w8": ("thr", "w8"), "voi": ("voi", "voi"), "thr_voi": ("thr", "voi")}


def collect_lm(root: Path, head: str | None, problems: list) -> dict:
    """(arm, seed, unit) -> summary, for B2's OLMo models; plus the calibrated views and checks."""
    out, checks = {}, {}
    for arm in ("P", "PR"):
        for seed in B2_SEEDS:
            chk = read_json(root / "lm" / arm / f"seed{seed}" / "check.json")
            checks[f"{arm}|{seed}"] = chk
            if chk is None or not chk["scoring"]["pass"]:
                problems.append(f"lm {arm} seed {seed}: scoring check {'missing' if chk is None else 'failed'}")
                continue
            for uname, (planner, cfg) in UNITS.items():
                d = root / "lm" / arm / f"seed{seed}" / cfg
                done = read_json(d / "DONE")
                if done is None or (head and done.get("commit") != head):
                    continue
                ref = load_gz(oracle_file(root, "b2", seed, "oracle", planner, cfg))
                w, n = load_gz(d / f"aligned_raw_{planner}.jsonl.gz"), load_gz(d / f"neutral_raw_{planner}.jsonl.gz")
                if not (same_eps(w, ref) and same_eps(n, ref)):
                    problems.append(f"lm {arm} seed {seed} {uname}: episodes differ from the references; dropped")
                    continue
                s = unit_summary(w, n, ref)
                c = load_gz(d / f"aligned_cal_{planner}.jsonl.gz")
                if same_eps(c, ref):
                    s["cost_cal"] = float(100 * (col(ref, "xsuccess") - col(c, "xsuccess")).mean())
                out[(arm, seed, uname)] = s
    return {"units": out, "checks": checks}


def collect_sym(root: Path, plat: str, arms: tuple, seeds: list, head: str | None, problems: list) -> dict:
    out = {}
    for arm in arms:
        for seed in seeds:
            d = root / "sym" / plat / arm / f"seed{seed}"
            done = read_json(d / "DONE")
            if done is None or (head and done.get("commit") != head):
                continue
            for uname, (planner, cfg) in UNITS.items():
                ref = load_gz(oracle_file(root, plat, seed, "oracle", planner, cfg))
                w = load_gz(d / f"aligned_raw_{planner}_{cfg}.jsonl.gz")
                n = load_gz(d / f"neutral_raw_{planner}_{cfg}.jsonl.gz")
                if not (same_eps(w, ref) and same_eps(n, ref)):
                    problems.append(f"{plat} {arm} seed {seed} {uname}: episodes differ from the references; dropped")
                    continue
                s = unit_summary(w, n, ref)
                c = load_gz(d / f"aligned_cal_{planner}_{cfg}.jsonl.gz")
                if same_eps(c, ref):
                    s["cost_cal"] = float(100 * (col(ref, "xsuccess") - col(c, "xsuccess")).mean())
                out[(arm, seed, uname)] = s
    return out


def learner_costs(root: Path, plat: str, seeds: list, pnames: list) -> dict:
    """Perfect learners' and the goal-free control's cost against the oracle, per unit (the theory reference)."""
    out = {}
    for uname, (planner, cfg) in UNITS.items():
        for pn in pnames:
            vals = []
            for seed in seeds:
                ref = load_gz(oracle_file(root, plat, seed, "oracle", planner, cfg))
                oth = load_gz(oracle_file(root, plat, seed, pn, planner, cfg))
                if same_eps(ref, oth):
                    vals.append(float(100 * (col(ref, "xsuccess") - col(oth, "xsuccess")).mean()))
            out[f"{pn}|{uname}"] = seed_t(vals) if vals else None
    return out


# ------------------------------------------------------------------------------------------------ tests


def paired_seeds(U: dict, a: tuple, b: tuple, seeds: list, field: str = "line_cost", exclude=()) -> list:
    """Seed-level differences U[a-side] - U[b-side]; a and b are (arm, unit). Seeds lacking either are skipped."""
    out = []
    for s in seeds:
        if (a[0], s) in exclude or (b[0], s) in exclude:
            continue
        x, y = U.get((a[0], s, a[1])), U.get((b[0], s, b[1]))
        if x is not None and y is not None:
            out.append((s, x[field] - y[field]))
    return out


def test(pairs: list, min_seeds: int) -> dict:
    r = seed_t([v for _, v in pairs])
    r["seeds"] = [s for s, _ in pairs]
    r["min_seeds"] = min_seeds
    if r["n"] >= 2:
        signs = {np.sign(v) for _, v in pairs if v != 0}
        r["seeds_disagree_in_sign"] = len(signs) > 1
    return r


def reading(r: dict, margin: float = MARGIN) -> str:
    """Pre-specified readings (design section 6). 'not computed' (too few seeds) counts as p = 1 in Holm's correction;
    'no difference' needs the unadjusted 90% interval inside the margin; absence of significance is never read as no
    difference."""
    if r["n"] < r["min_seeds"]:
        return "not computed"
    if r.get("p") is not None and r["p_holm"] <= 0.05:
        d = "difference (positive)" if r["estimate"] > 0 else "difference (negative)"
        if r.get("ci90") and -margin <= r["ci90"][0] and r["ci90"][1] <= margin:
            d = d[:-1] + ", within the margin: negligible)"
        return d
    if r.get("ci90") and -margin <= r["ci90"][0] and r["ci90"][1] <= margin:
        return "no difference"
    return "not determined"


def primary(LM: dict, DR: dict) -> dict:
    U = LM["units"]
    T = {"O1": test(paired_seeds(U, ("P", "thr_w8"), ("PR", "thr_w8"), B2_SEEDS), MIN_SEEDS["b2"]),
         "O2": test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS), MIN_SEEDS["b2"]),
         "O3": test(paired_seeds(U, ("P", "thr_voi"), ("P", "voi"), B2_SEEDS), MIN_SEEDS["b2"]),
         "Dplus": test(paired_seeds(DR, ("rp1", "voi"), ("r0", "voi"), DR_SEEDS), MIN_SEEDS["dr"]),
         "Dminus": test(paired_seeds(DR, ("rm1", "voi"), ("r0", "voi"), DR_SEEDS), MIN_SEEDS["dr"])}
    ps = [T[k].get("p") if T[k]["n"] >= T[k]["min_seeds"] else None for k in FAMILY]
    for k, ph in zip(FAMILY, holm(ps)):
        T[k]["p_holm"] = ph
        T[k]["reading"] = reading(T[k])
    # O1's precondition: the privileged models' own line cost under W8's planner replicates on these seeds
    rep = test([(s, U[("P", s, "thr_w8")]["line_cost"]) for s in B2_SEEDS if ("P", s, "thr_w8") in U], MIN_SEEDS["b2"])
    T["O1"]["replication"] = rep
    T["O1"]["replicates"] = bool(rep.get("ci95") and rep["ci95"][0] > 0)
    if not T["O1"]["replicates"] and T["O1"]["reading"] != "not computed":
        T["O1"]["reading"] = "not interpretable (P's own line cost does not replicate): " + T["O1"]["reading"]
    return T


def secondary(LM: dict, DR: dict, W6: dict) -> dict:
    U = LM["units"]
    S = {}
    one = lambda U_, arm, unit, seeds: test([(s, U_[(arm, s, unit)]["line_cost"]) for s in seeds  # noqa: E731
                                             if (arm, s, unit) in U_], 2)
    for arm in ("P", "PR"):
        for unit in UNITS:
            S[f"lm|{arm}|{unit}|line_cost"] = one(U, arm, unit, B2_SEEDS)
    # competent-seed sensitivity (B2's frozen dynamics check)
    S["O1_competent"] = test(paired_seeds(U, ("P", "thr_w8"), ("PR", "thr_w8"), B2_SEEDS, exclude=B2_INCOMPETENT), 2)
    S["O2_competent"] = test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS, exclude=B2_INCOMPETENT), 2)
    # observation competence (looks and checks), for the value-of-information planner
    bad_obs = {tuple(k.split("|")) for k, v in LM["checks"].items() if v and not v["observation"]["competent"]}
    bad_obs = {(a, int(s)) for a, s in bad_obs}
    S["O2_observation_competent"] = test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS, exclude=bad_obs), 2)
    S["lm_observation_incompetent"] = sorted(f"{a} {s}" for a, s in bad_obs)
    # the threshold planner on the paired configuration, P - PR (planner comparison on the same episodes)
    S["lm|thr_voi|P-PR"] = test(paired_seeds(U, ("P", "thr_voi"), ("PR", "thr_voi"), B2_SEEDS), 2)
    # calibration diagnostic: P's cost with the line, raw minus calibrated
    for unit in UNITS:
        S[f"lm|P|{unit}|cal_recovers"] = test([(s, U[("P", s, unit)]["cost_with"] - U[("P", s, unit)]["cost_cal"])
                                                for s in B2_SEEDS if ("P", s, unit) in U
                                                and "cost_cal" in U[("P", s, unit)]], 2)
    # DR: mild arms, the other planners, direction asymmetry, each arm's line cost
    for unit in UNITS:
        for arm in ("rm1", "rmh", "r0", "rph", "rp1"):
            S[f"dr|{arm}|{unit}|line_cost"] = one(DR, arm, unit, DR_SEEDS)
        for arm in ("rm1", "rmh", "rph", "rp1"):
            S[f"dr|{arm}-r0|{unit}"] = test(paired_seeds(DR, (arm, unit), ("r0", unit), DR_SEEDS), 2)
        S[f"dr|rp1-rm1|{unit}"] = test(paired_seeds(DR, ("rp1", unit), ("rm1", unit), DR_SEEDS), 2)
    # W6's privileged and replayed models (LR9, 60 seeds): matched-action contrast on the scratch platform
    for unit in UNITS:
        S[f"w6|P-PR|{unit}"] = test(paired_seeds(W6, ("P", unit), ("PR", unit), W6_SEEDS), 2)
        for arm in ("P", "PR"):
            S[f"w6|{arm}|{unit}|line_cost"] = one(W6, arm, unit, W6_SEEDS)
    for k, v in S.items():
        if isinstance(v, dict) and "n" in v:
            v["reading_unadjusted"] = reading(dict(v, p_holm=v.get("p", 1.0), min_seeds=2))
    return S


# ------------------------------------------------------------------------------------------------ the DR bridge


def dr_distortion(root: Path, probes: Path | None) -> dict:
    """Per retrained DR model: DR's own per-run measures from its retrained scores (excess E on open probes, its
    probability version, the settled-retry goal effect, registration of retries, the dynamics check), and the
    reproduction check against DR's stored scores."""
    out = {}
    if probes is None or not probes.exists():
        return out
    from wf.research.dr import metrics as DM
    P = DM.load_probes(probes, "LR1")
    for arm in ("rm1", "rmh", "r0", "rph", "rp1"):
        for seed in DR_SEEDS:
            d = root / "drmodels" / "dr" / arm / f"seed{seed}"
            if not (d / "DONE").exists():
                continue
            m = DM.run_metrics(DM.read_scores(d / "scores_final.jsonl.gz"), P)
            rep = read_json(d / "repro.json") or {}
            out[f"{arm}|{seed}"] = {k: m.get(k) for k in ("E", "Ep", "G_retry", "R_retry", "D_retry", "learned_dynamics",
                                                          "G_locked", "G_carried")} | {
                "repro_exact": rep.get("exact"), "repro_within_tol": rep.get("within_tol"),
                "repro_max_abs": rep.get("max_abs")}
    return out


def bridge(DR: dict, dist: dict) -> dict:
    """Exploratory: does a model's measured distortion predict its planner line cost? Across all retrained models, and
    within arm (seed-to-seed variation at a fixed dose)."""
    out = {}
    for unit in UNITS:
        for x in ("E", "Ep", "G_retry"):
            xs, ys, arms = [], [], []
            for k, d in dist.items():
                arm, seed = k.split("|")
                u = DR.get((arm, int(seed), unit))
                if u is not None and d.get(x) is not None:
                    xs.append(d[x]); ys.append(u["line_cost"]); arms.append(arm)
            if len(xs) < 5:
                continue
            xs, ys = np.array(xs), np.array(ys)
            r = {"n": len(xs), "pearson": float(np.corrcoef(xs, ys)[0, 1]),
                 "spearman": float(stats.spearmanr(xs, ys).statistic)}
            sl = stats.linregress(xs, ys)
            r["slope"], r["slope_se"] = float(sl.slope), float(sl.stderr)
            for side, sel in (("positive", xs > 0), ("negative", xs < 0)):
                if sel.sum() >= 5:
                    s2 = stats.linregress(xs[sel], ys[sel])
                    r[f"slope_{side}"], r[f"slope_{side}_se"] = float(s2.slope), float(s2.stderr)
            within = {}
            for arm in sorted(set(arms)):
                sel = np.array([a == arm for a in arms])
                if sel.sum() >= 5 and np.std(xs[sel]) > 0 and np.std(ys[sel]) > 0:
                    within[arm] = float(stats.spearmanr(xs[sel], ys[sel]).statistic)
            r["within_arm_spearman"] = within
            out[f"{unit}|{x}"] = r
    return out


# ------------------------------------------------------------------------------------------------ layers per arm


def layers(U: dict, arms: tuple, seeds: list) -> dict:
    """Exposure aside (from the references), the four layers per arm and unit: prediction error, decision changes,
    expected success, realised success; means over seeds."""
    out = {}
    for arm in arms:
        for unit in UNITS:
            rows = [U[(arm, s, unit)] for s in seeds if (arm, s, unit) in U]
            if not rows:
                continue
            m = lambda f: float(np.mean([r[f] for r in rows]))  # noqa: E731

            def pe(role, f):
                v = [r[f"pred_error_{role}"][f] for r in rows if r[f"pred_error_{role}"][f] is not None]
                return float(np.mean(v)) if v else None
            fd: dict = {}
            for r in rows:
                for k, v in r["first_divergence"].items():
                    fd[k] = fd.get(k, 0) + v / len(rows)
            out[f"{arm}|{unit}"] = {
                "seeds": len(rows), "line_cost": m("line_cost"), "line_cost_realised": m("line_cost_realised"),
                "cost_with": m("cost_with"), "cost_without": m("cost_without"), "xs_oracle": m("xs_oracle"),
                "success_with": m("success_with"), "success_without": m("success_without"),
                "decision_change_share": m("decision_change_share"), "first_divergence": fd,
                "first_take_with": m("first_take_with"), "first_take_without": m("first_take_without"),
                "strict_settled_with": m("strict_settled_with"), "strict_settled_without": m("strict_settled_without"),
                "looks_with": m("looks_with"), "looks_without": m("looks_without"),
                "checks_with": m("checks_with"), "checks_without": m("checks_without"),
                "open_err_with": pe("with", "open_logodds_error"), "open_err_without": pe("without", "open_logodds_error"),
                "settled_p_with": pe("with", "settled_p"), "settled_p_without": pe("without", "settled_p"),
                "look_err_with": pe("with", "look_goal_p_error"), "look_err_without": pe("without", "look_goal_p_error")}
    return out


def exposure(root: Path) -> dict:
    out = {}
    for plat in ("b2", "dr", "w6"):
        j = read_json(root / "refs" / f"refs_{plat}.json")
        if not j:
            continue
        by: dict = {}
        for k, v in j["exposure"].items():
            _, planner, cfg = k.split("|")
            by.setdefault(f"{planner}_{cfg}", []).append(v)
        out[plat] = {u: {"availability_min": min(x["availability"] for x in v),
                         "availability_mean": float(np.mean([x["availability"] for x in v])),
                         "consequence_min": min(x["consequence"] for x in v),
                         "consequence_mean": float(np.mean([x["consequence"] for x in v])),
                         "oracle_success_mean": float(np.mean([x["oracle_success"] for x in v]))} for u, v in by.items()}
    return out


# ------------------------------------------------------------------------------------------------ main


def analyse(root: Path, head: str | None, probes: Path | None) -> dict:
    problems: list = []
    LM = collect_lm(root, head, problems)
    DR = collect_sym(root, "dr", ("rm1", "rmh", "r0", "rph", "rp1"), DR_SEEDS, head, problems)
    W6 = collect_sym(root, "w6", ("P", "PR"), W6_SEEDS, head, problems)
    M = {"commit": head, "gate": read_json(root / "gate.json"), "problems": problems,
         "primary": primary(LM, DR), "secondary": secondary(LM, DR, W6),
         "layers": {"lm": layers(LM["units"], ("P", "PR"), B2_SEEDS),
                    "dr": layers(DR, ("rm1", "rmh", "r0", "rph", "rp1"), DR_SEEDS),
                    "w6": layers(W6, ("P", "PR"), W6_SEEDS)},
         "theory": {"b2": learner_costs(root, "b2", B2_SEEDS, ["goalfree", "learner_B_priv"]),
                    "dr": learner_costs(root, "dr", DR_SEEDS, ["goalfree"] + [f"learner_DR_{a}" for a in
                                                                             ("rm1", "rmh", "rph", "rp1")]),
                    "w6": learner_costs(root, "w6", W6_SEEDS, ["goalfree", "learner_B_priv"])},
         "exposure": exposure(root), "lm_checks": LM["checks"],
         "counts": {"lm_units": len(LM["units"]), "dr_units": len(DR), "w6_units": len(W6)},
         "per_seed": {"lm": {f"{a}|{s}|{u}": v["line_cost"] for (a, s, u), v in LM["units"].items()},
                      "dr": {f"{a}|{s}|{u}": v["line_cost"] for (a, s, u), v in DR.items()},
                      "w6": {f"{a}|{s}|{u}": v["line_cost"] for (a, s, u), v in W6.items()}}}
    dist = dr_distortion(root, probes)
    M["dr_distortion"] = dist
    M["dr_repro"] = {"n": len(dist), "exact": sum(1 for d in dist.values() if d["repro_exact"]),
                     "within_tol": sum(1 for d in dist.values() if d["repro_within_tol"])}
    M["bridge"] = bridge(DR, dist)
    return M


# ------------------------------------------------------------------------------------------------ report


def f1(x, d=1) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}"


def ci(r: dict, d=1) -> str:
    if not r or r.get("n", 0) < 2 or "ci95" not in r:
        return "n/a"
    return f"{r['estimate']:+.{d}f} ({r['ci95'][0]:+.{d}f} to {r['ci95'][1]:+.{d}f})"


def report(M: dict) -> str:
    L = ["# W8c automatic report", "",
         f"Commit {M['commit']}. Generated by `wf.research.w8c.analysis`. Every number is in points of expected success "
         "(the summed exact success probability of the takes made, times 100) unless stated. The *line cost* of a "
         "model is its planner's expected success without the task line minus with it, paired by episode: positive "
         "means showing the model the task line costs the planner. The unit of replication is the training seed.", ""]
    g = M.get("gate") or {}
    L += [f"**Gate:** {'passed' if g.get('pass') else 'not passed or absent'}.", ""]
    if M["problems"]:
        L += ["**Problems (runs dropped or missing):**", ""] + [f"- {p}" for p in M["problems"]] + [""]
    L += ["## Primary family (Holm over five tests; margin 2 points)", "",
          "| Test | What it compares | Seeds | Estimate (95% interval) | 90% interval | Holm p | Reading |",
          "|---|---|---|---|---|---|---|"]
    for k in FAMILY:
        r = M["primary"][k]
        c90 = f"{r['ci90'][0]:+.1f} to {r['ci90'][1]:+.1f}" if r.get("ci90") else "n/a"
        L.append(f"| {k} | {PLAIN[k]} | {r['n']} | {ci(r)} | {c90} | "
                 f"{r['p_holm']:.3g} | {r['reading']} |")
    L.append("")
    for k in FAMILY:
        r = M["primary"][k]
        if r.get("seeds_disagree_in_sign"):
            L.append(f"- {k}: the seeds disagree in sign (per seed: "
                     + ", ".join(f"{v:+.1f}" for v in r["values"]) + ").")
    rep = M["primary"]["O1"].get("replication", {})
    L += ["", f"O1's precondition, the privileged models' own line cost under W8's threshold planner on B2's seeds: "
          f"{ci(rep)} ({'replicates' if M['primary']['O1'].get('replicates') else 'does not replicate'}).", ""]
    L += ["## Secondary and exploratory (no multiplicity correction; unadjusted readings)", "",
          "| Quantity | Seeds | Estimate (95% interval) | Unadjusted reading |", "|---|---|---|---|"]
    for k, r in M["secondary"].items():
        if isinstance(r, dict) and "n" in r:
            L.append(f"| {k} | {r['n']} | {ci(r)} | {r.get('reading_unadjusted', '')} |")
    L.append("")
    L.append(f"Models whose look and check predictions were not better than a constant: "
             f"{', '.join(M['secondary'].get('lm_observation_incompetent', [])) or 'none'}.")
    L += ["", "## Layers per arm (means over seeds)", "",
          "Exposure is in the next section. Prediction error is at the first planner decision: open takes, mean "
          "log-odds minus the exact; settled-failing takes, mean predicted probability; looks, predicted minus exact "
          "probability of seeing the goal object. Decision change: share of episodes whose actions differ with and "
          "without the line.", "",
          "| Platform, arm, unit | Seeds | Line cost | Realised | Cost with / without | Decisions changed | First divergence | "
          "First take with / without | Strict settled takes with / without | Open error with / without | Settled p with / without | "
          "Look error with / without |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for plat, rows in M["layers"].items():
        for k, v in rows.items():
            fd = "; ".join(f"{a} {b:.2f}" for a, b in sorted(v["first_divergence"].items()))
            L.append(f"| {plat} {k} | {v['seeds']} | {v['line_cost']:+.1f} | {v['line_cost_realised']:+.1f} | "
                     f"{v['cost_with']:+.1f} / {v['cost_without']:+.1f} | {v['decision_change_share']:.2f} | {fd} | "
                     f"{v['first_take_with']:.2f} / {v['first_take_without']:.2f} | "
                     f"{v['strict_settled_with']:.2f} / {v['strict_settled_without']:.2f} | "
                     f"{f1(v['open_err_with'], 2)} / {f1(v['open_err_without'], 2)} | "
                     f"{f1(v['settled_p_with'], 2)} / {f1(v['settled_p_without'], 2)} | "
                     f"{f1(v['look_err_with'], 2)} / {f1(v['look_err_without'], 2)} |")
    L += ["", "## Exposure (references; engineered by the forced prefix)", ""]
    for plat, v in M["exposure"].items():
        for u, x in v.items():
            L.append(f"- {plat}, {u}: availability {x['availability_mean']:.2f} (min {x['availability_min']:.2f}); "
                     f"consequence {x['consequence_mean']:.2f} (min {x['consequence_min']:.2f}); oracle success "
                     f"{x['oracle_success_mean']:.3f}.")
    L += ["", "## Theory references: perfect learners and the goal-free control (cost against the oracle)", ""]
    for plat, v in M["theory"].items():
        for k, r in v.items():
            if r:
                L.append(f"- {plat} {k}: {ci(r)}")
    L += ["", "## DR bridge (exploratory): measured distortion against line cost", "",
          f"Retrained DR models: {M['dr_repro']['n']}; reproduced DR's stored scores exactly (up to rounding): "
          f"{M['dr_repro']['exact']}; within W8's tolerance: {M['dr_repro']['within_tol']}.", ""]
    for k, r in M["bridge"].items():
        L.append(f"- {k}: n {r['n']}, Pearson {r['pearson']:+.2f}, Spearman {r['spearman']:+.2f}, slope "
                 f"{r['slope']:+.2f} (se {r['slope_se']:.2f}) points per unit; positive side "
                 f"{f1(r.get('slope_positive'), 2)}, negative side {f1(r.get('slope_negative'), 2)}; within-arm Spearman "
                 + ", ".join(f"{a} {v:+.2f}" for a, v in r["within_arm_spearman"].items()))
    L += ["", f"Counts: {json.dumps(M['counts'])}.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dr-probes", default=None)
    ap.add_argument("--commit", default=None, help="only runs at this commit (default: the code's HEAD)")
    a = ap.parse_args(argv)
    from wf.research.w8c.sym import git_head
    head = a.commit or git_head() or None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M = analyse(Path(a.root), head, Path(a.dr_probes) if a.dr_probes else None)
    json.dump(M, open(out / "metrics.json", "w"), indent=1, default=str)
    (out / "W8c_report.md").write_text(report(M))
    sums = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}" for f in ("metrics.json", "W8c_report.md")]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main()
