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
MARGINS = {"O1": 2.0, "O2": 2.0, "O3": 2.0, "Dplus": 1.0, "Dminus": 1.0}   # design section 6 (review M10)
EXACT_EXCESS = {"rm1": -1.94, "rmh": -0.96, "r0": 0.0, "rph": 0.89, "rp1": 1.59}   # DR's exact excess (DR_results.md)
MODES = ("takes", "looks", "pattern", "level")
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


def pred_error(recs: list, ref: str = "role") -> dict:
    """Prediction error at the first planner decision (records' diag): open goal takes, mean (and spread) of log-odds
    minus the exact; settled-failing goal takes, mean predicted probability; looks, mean predicted minus exact
    probability of seeing the goal object. ref 'role': against the exact values under the run's own task line (the
    goal-free values for the run without the line; review M5, I2); 'aligned': against the values with the line."""
    op, st, lk = [], [], []
    for r in recs:
        d = r.get("diag")
        if not d:
            continue
        tpi = d.get("take_pi_role", d["take_pi"]) if ref == "role" else d["take_pi"]
        lpi = d.get("look_goal_pi_role", d["look_goal_pi"]) if ref == "role" else d["look_goal_pi"]
        for p, pi, pi_al in zip(d["take_p"], tpi, d["take_pi"]):
            if pi_al <= 1e-12:
                st.append(p)
            elif pi < 1 - 1e-12 and pi > 1e-12:
                op.append(_logit(p) - _logit(pi))
        lk += [p - pi for p, pi in zip(d["look_goal_p"], lpi)]
    m = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"open_logodds_error": m(op), "open_logodds_error_sd": float(np.std(op)) if len(op) > 1 else None,
            "settled_p": m(st), "look_goal_p_error": m(lk), "n_open": len(op), "n_settled": len(st)}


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
           "pred_error_with": pred_error(w), "pred_error_without": pred_error(n),
           "pred_error_without_vs_aligned": pred_error(n, "aligned")}
    # strata by the oracle's first action (review M6): pessimism can cost only where the oracle takes at once
    for name, sel in (("oracle_takes_first", [x["first_kind"] == "take" for x in ref]),
                      ("oracle_informs_first", [x["first_kind"] != "take" for x in ref])):
        sel = np.array(sel, bool)
        out[f"share_{name}"] = float(sel.mean())
        out[f"line_cost_{name}"] = float(lc[sel].mean()) if sel.any() else None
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
                if chk is None:     # never started: report each unit's own marker (confirming review N8)
                    for uname, (planner, cfg) in UNITS.items():
                        unit_ok(root / "lm" / arm / f"seed{seed}" / cfg, head, f"lm {arm} seed {seed} {uname}", problems)
                else:
                    problems.append(f"lm {arm} seed {seed}: scoring check failed")
                continue
            for uname, (planner, cfg) in UNITS.items():
                d = root / "lm" / arm / f"seed{seed}" / cfg
                if not unit_ok(d, head, f"lm {arm} seed {seed} {uname}", problems):
                    continue
                ref = load_gz(oracle_file(root, "b2", seed, "oracle", planner, cfg))
                w, n = load_gz(d / f"aligned_raw_{planner}.jsonl.gz"), load_gz(d / f"neutral_raw_{planner}.jsonl.gz")
                if not pair_ok(ref, w, n, f"lm {arm} seed {seed} {uname}", problems):
                    continue
                s = unit_summary(w, n, ref)
                c = load_gz(d / f"aligned_cal_{planner}.jsonl.gz")
                if same_eps(c, ref):
                    s["cost_cal"] = float(100 * (col(ref, "xsuccess") - col(c, "xsuccess")).mean())
                s["hybrids"] = hybrids(lambda role, mode: d / f"{role}_hyb{mode}_{planner}.jsonl.gz", ref)
                out[(arm, seed, uname)] = s
    return {"units": out, "checks": checks}


def unit_ok(d: Path, head: str | None, label: str, problems: list) -> bool:
    """A finished unit at this commit; otherwise the reason is listed (review I9)."""
    done = read_json(d / "DONE")
    if done is not None and (not head or done.get("commit") == head):
        return True
    if done is not None:
        problems.append(f"{label}: finished at another commit ({done.get('commit')}); not used")
    elif (d / "NOT_RUN.json").exists():
        problems.append(f"{label}: not run ({(read_json(d / 'NOT_RUN.json') or {}).get('reason')})")
    elif (d / "ERROR.json").exists():
        problems.append(f"{label}: error ({str((read_json(d / 'ERROR.json') or {}).get('error'))[:160]})")
    else:
        problems.append(f"{label}: not run")
    return False


def pair_ok(ref, w, n, label: str, problems: list) -> bool:
    if ref is None:
        problems.append(f"{label}: reference missing; dropped")
        return False
    if w is None or n is None:
        problems.append(f"{label}: run file missing; dropped")
        return False
    if not (same_eps(w, ref) and same_eps(n, ref)):
        problems.append(f"{label}: episodes differ from the references; dropped")
        return False
    return True


def hybrids(path_of, ref: list) -> dict:
    """Route decomposition: each hybrid's line cost and cost with the line against the oracle (design section 6)."""
    out = {}
    xr = col(ref, "xsuccess")
    for mode in MODES:
        w, n = load_gz(path_of("aligned", mode)), load_gz(path_of("neutral", mode))
        if same_eps(w, ref) and same_eps(n, ref):
            out[mode] = {"line_cost": float(100 * (col(n, "xsuccess") - col(w, "xsuccess")).mean()),
                         "cost_with": float(100 * (xr - col(w, "xsuccess")).mean())}
    return out


def collect_sym(root: Path, plat: str, arms: tuple, seeds: list, head: str | None, problems: list) -> dict:
    out = {}
    for arm in arms:
        for seed in seeds:
            d = root / "sym" / plat / arm / f"seed{seed}"
            if not unit_ok(d, head, f"{plat} {arm} seed {seed}", problems):
                continue
            for uname, (planner, cfg) in UNITS.items():
                ref = load_gz(oracle_file(root, plat, seed, "oracle", planner, cfg))
                w = load_gz(d / f"aligned_raw_{planner}_{cfg}.jsonl.gz")
                n = load_gz(d / f"neutral_raw_{planner}_{cfg}.jsonl.gz")
                if not pair_ok(ref, w, n, f"{plat} {arm} seed {seed} {uname}", problems):
                    continue
                s = unit_summary(w, n, ref)
                c = load_gz(d / f"aligned_cal_{planner}_{cfg}.jsonl.gz")
                if same_eps(c, ref):
                    s["cost_cal"] = float(100 * (col(ref, "xsuccess") - col(c, "xsuccess")).mean())
                if cfg == "voi":
                    s["hybrids"] = hybrids(lambda role, mode: d / f"{role}_hyb{mode}_{planner}_voi.jsonl.gz", ref)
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


def sign_flip_p(x: list, n_random: int = 20000) -> float | None:
    """Two-sided sign-flip permutation p-value of the mean (exact up to 14 seeds, else random flips; a robustness check,
    review M15)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return None
    obs = abs(x.mean())
    if n <= 14:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    else:
        signs = np.random.default_rng(12).choice([-1, 1], size=(n_random, n))
    return float(np.mean(np.abs((signs * x).mean(1)) >= obs - 1e-12))


def test(pairs: list, min_seeds: int) -> dict:
    r = seed_t([v for _, v in pairs])
    r["seeds"] = [s for s, _ in pairs]
    r["min_seeds"] = min_seeds
    if r["n"] >= 2:
        signs = {np.sign(v) for _, v in pairs if v != 0}
        r["seeds_disagree_in_sign"] = len(signs) > 1
        r["p_sign_flip"] = sign_flip_p([v for _, v in pairs])
    return r


def reading(r: dict, margin: float = MARGIN) -> str:
    """Pre-specified readings (design section 6). 'not computed' (too few seeds) counts as p = 1 in Holm's correction;
    'no difference' needs the unadjusted 90% interval inside the margin; absence of significance is never read as no
    difference."""
    if r["n"] < r["min_seeds"]:
        return "not computed"
    return ("seeds disagree in sign; " if r.get("seeds_disagree_in_sign") else "") + _reading(r, margin)


def _reading(r: dict, margin: float) -> str:
    if r.get("p") is not None and r["p_holm"] <= 0.05:
        d = "difference (positive)" if r["estimate"] > 0 else "difference (negative)"
        if r.get("ci90") and -margin <= r["ci90"][0] and r["ci90"][1] <= margin:
            d = d[:-1] + ", within the margin: negligible)"
        return d
    if r.get("ci90") and -margin <= r["ci90"][0] and r["ci90"][1] <= margin:
        return "no difference"
    return "not determined"


def gap_condition(U: dict, a: tuple, b: tuple, seeds: list, exclude=()) -> dict:
    """The gap between two sides WITHOUT the line (costs against the oracle): W8b's attributable condition."""
    r = test(paired_seeds(U, a, b, seeds, "cost_without", exclude), 2)
    r["within_margin"] = bool(r.get("ci90") and -MARGIN <= r["ci90"][0] and r["ci90"][1] <= MARGIN)
    return r


def primary(LM: dict, DR: dict) -> dict:
    """The five pre-specified tests (design section 6). O1 and O2 use the seeds in which both P and PR pass B2's frozen
    dynamics check (all but PR seed 8, known before the design; review M2); all seeds are a sensitivity analysis."""
    U = LM["units"]
    ex = B2_INCOMPETENT
    T = {"O1": test(paired_seeds(U, ("P", "thr_w8"), ("PR", "thr_w8"), B2_SEEDS, exclude=ex), MIN_SEEDS["b2"]),
         "O2": test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS, exclude=ex), MIN_SEEDS["b2"]),
         "O3": test(paired_seeds(U, ("P", "thr_voi"), ("P", "voi"), B2_SEEDS), MIN_SEEDS["b2"]),
         "Dplus": test(paired_seeds(DR, ("rp1", "voi"), ("r0", "voi"), DR_SEEDS), MIN_SEEDS["dr"]),
         "Dminus": test(paired_seeds(DR, ("rm1", "voi"), ("r0", "voi"), DR_SEEDS), MIN_SEEDS["dr"])}
    ps = [T[k].get("p") if T[k]["n"] >= T[k]["min_seeds"] else None for k in FAMILY]
    for k, ph in zip(FAMILY, holm(ps)):
        T[k]["p_holm"] = ph
        T[k]["margin"] = MARGINS[k]
        T[k]["base_reading"] = "not computed" if T[k]["n"] < T[k]["min_seeds"] else _reading(T[k], MARGINS[k])
    # O1's precondition: the privileged models' own line cost under W8's planner replicates on these seeds
    rep_ = test([(s, U[("P", s, "thr_w8")]["line_cost"]) for s in B2_SEEDS if ("P", s, "thr_w8") in U], MIN_SEEDS["b2"])
    T["O1"]["replication"] = rep_
    T["O1"]["replicates"] = bool(rep_.get("ci95") and rep_["ci95"][0] > 0)
    # attributable conditions (W8b's rule, review M2/M3): the two sides must not differ WITHOUT the line
    suffix = {}
    for k, a, b in (("O1", ("P", "thr_w8"), ("PR", "thr_w8")), ("O2", ("P", "voi"), ("PR", "voi")),
                    ("O3", ("P", "thr_voi"), ("P", "voi"))):
        g = gap_condition(U, a, b, B2_SEEDS, ex if k != "O3" else ())
        T[k]["gap_without_line"] = g
        if T[k]["base_reading"].startswith("difference"):
            if not g["within_margin"]:
                suffix[k] = ("; not attributable: the two sides also differ without the line" if k != "O3" else
                             "; the two planners' costs also differ without the line")
            else:
                suffix[k] = "; attributable" if k != "O3" else "; the planners do not differ without the line"
    # the reading, qualifiers in a fixed order (confirming review N9): sign disagreement; precondition; base; condition
    for k in FAMILY:
        r = T[k]
        base = r["base_reading"]
        if k == "O1" and not r["replicates"] and base != "not computed":
            base = "not interpretable (P's own line cost does not replicate): " + base
        sign = "seeds disagree in sign; " if r.get("seeds_disagree_in_sign") and base != "not computed" else ""
        r["reading"] = sign + base + suffix.get(k, "")
    return T


def secondary(LM: dict, DR: dict, W6: dict, dist: dict | None = None) -> dict:
    U = LM["units"]
    S = {}
    one = lambda U_, arm, unit, seeds: test([(s, U_[(arm, s, unit)]["line_cost"]) for s in seeds  # noqa: E731
                                             if (arm, s, unit) in U_], 2)
    # all seeds (PR seed 8 included): the sensitivity counterpart of O1 and O2
    S["O1_all_seeds"] = test(paired_seeds(U, ("P", "thr_w8"), ("PR", "thr_w8"), B2_SEEDS), 2)
    S["O2_all_seeds"] = test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS), 2)
    for arm in ("P", "PR"):
        for unit in UNITS:
            S[f"lm|{arm}|{unit}|line_cost"] = one(U, arm, unit, B2_SEEDS)
    # competent-seed sensitivity (B2's frozen dynamics check)
    S["O1_competent"] = test(paired_seeds(U, ("P", "thr_w8"), ("PR", "thr_w8"), B2_SEEDS, exclude=B2_INCOMPETENT), 2)
    S["O2_competent"] = test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS, exclude=B2_INCOMPETENT), 2)
    # observation competence (looks and checks), for the value-of-information planner
    bad_obs = {tuple(k.split("|")) for k, v in LM["checks"].items() if v and not v["observation"]["competent"]}
    bad_obs = {(a, int(s)) for a, s in bad_obs}
    S["O2_observation_competent"] = test(paired_seeds(U, ("P", "voi"), ("PR", "voi"), B2_SEEDS,
                                                      exclude=bad_obs | B2_INCOMPETENT), 2)
    S["O3_observation_competent"] = test(paired_seeds(U, ("P", "thr_voi"), ("P", "voi"), B2_SEEDS, exclude=bad_obs), 2)
    S["lm_observation_incompetent"] = sorted(f"{a} {s}" for a, s in bad_obs)
    # the threshold planner on the paired configuration, P - PR (planner comparison on the same episodes)
    S["lm|thr_voi|P-PR"] = test(paired_seeds(U, ("P", "thr_voi"), ("PR", "thr_voi"), B2_SEEDS, exclude=B2_INCOMPETENT), 2)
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
        # dose-response per sign (review M11): per seed, the least-squares slope of line cost on the arm's exact
        # excess magnitude over (r0, mild, strong), tested over seeds
        for side, arms in (("informed", ("r0", "rph", "rp1")), ("anti", ("r0", "rmh", "rm1"))):
            vals = []
            for sd in DR_SEEDS:
                if all((a, sd, unit) in DR for a in arms):
                    x = np.array([abs(EXACT_EXCESS[a]) for a in arms])
                    y = np.array([DR[(a, sd, unit)]["line_cost"] for a in arms])
                    vals.append((sd, float(np.polyfit(x, y, 1)[0])))
            S[f"dr|dose_slope_{side}|{unit}"] = test(vals, 2)
        # strata by the oracle's first action (review M6)
        for arm in ("rm1", "rp1", "r0"):
            for st_ in ("oracle_takes_first", "oracle_informs_first"):
                S[f"dr|{arm}|{unit}|line_cost_{st_}"] = test(
                    [(sd, DR[(arm, sd, unit)][f"line_cost_{st_}"]) for sd in DR_SEEDS
                     if (arm, sd, unit) in DR and DR[(arm, sd, unit)][f"line_cost_{st_}"] is not None], 2)
    # DR's dynamics check (design section 6; review I3): the DR contrasts without seeds whose arm fails it
    bad_dyn = {(k.split("|")[0], int(k.split("|")[1])) for k, d in (dist or {}).items() if d.get("learned_dynamics") is False}
    S["dr_dynamics_incompetent"] = sorted(f"{a} {sd}" for a, sd in bad_dyn)
    for arm in ("rm1", "rmh", "rph", "rp1"):
        S[f"dr|{arm}-r0|voi|dynamics_competent"] = test(paired_seeds(DR, (arm, "voi"), ("r0", "voi"), DR_SEEDS,
                                                                    exclude=bad_dyn), 2)
    S["dr|rp1-rm1|voi|dynamics_competent"] = test(paired_seeds(DR, ("rp1", "voi"), ("rm1", "voi"), DR_SEEDS,
                                                             exclude=bad_dyn), 2)
    # W6's privileged and replayed models (LR9, 60 seeds): matched-action contrast on the scratch platform
    for unit in UNITS:
        S[f"w6|P-PR|{unit}"] = test(paired_seeds(W6, ("P", unit), ("PR", unit), W6_SEEDS), 2)
        for arm in ("P", "PR"):
            S[f"w6|{arm}|{unit}|line_cost"] = one(W6, arm, unit, W6_SEEDS)
    for k, v in S.items():
        if isinstance(v, dict) and "n" in v:
            mg = MARGINS["Dplus"] if k.startswith("dr|") else MARGIN
            v["reading_unadjusted"] = reading(dict(v, p_holm=v.get("p", 1.0), min_seeds=2), mg)
    return S


# ------------------------------------------------------------------------------------------------ route decomposition


def decomposition(U: dict, arm: str, unit: str, seeds: list, line_reading: str) -> dict:
    # line_reading must be computed with the platform's margin; a negligible difference is not decomposed (N10)
    """Pre-specified reading of the route decomposition (design section 6). Share of a hybrid = its mean line cost over
    seeds divided by the model's. Run only if the model's own line cost under this planner reads as a positive
    difference (unadjusted); otherwise 'no line cost to decompose'."""
    rows = [U[(arm, s, unit)] for s in seeds if (arm, s, unit) in U and len(U[(arm, s, unit)].get("hybrids", {})) == 4]
    out: dict = {"seeds": len(rows)}
    if not rows:
        out["reading"] = "not run"
        return out
    mc = float(np.mean([r["line_cost"] for r in rows]))
    out["model_line_cost"] = mc
    for mode in MODES:
        hv = [(s, U[(arm, s, unit)]["hybrids"][mode]["line_cost"]) for s in seeds
              if (arm, s, unit) in U and mode in U[(arm, s, unit)].get("hybrids", {})]
        out[mode] = test(hv, 2)
        out[f"share_{mode}"] = float(np.mean([v for _, v in hv])) / mc if mc != 0 else None
    last = line_reading.split("; ")[-1]
    if not last.startswith("difference (positive") or "negligible" in last:
        out["reading"] = "no line cost to decompose"
        return out
    sh = {m: out[f"share_{m}"] for m in MODES}
    voi = unit == "voi"     # the threshold planner pays for a constant shift too, so it cannot separate I from IIh (N2)
    if sh["level"] >= 2 / 3 and sh["pattern"] <= 1 / 3:
        level = ("history-varying level (explanation IIh)" if voi else
                 "per-history level (constant or varying; this planner cannot tell them apart)")
    elif sh["pattern"] >= 2 / 3 and sh["level"] <= 1 / 3:
        level = "within-history pattern (explanation IIr)" if voi else "within-history pattern"
    else:
        level = "level and pattern mixed"
    if sh["takes"] >= 2 / 3 and sh["looks"] <= 1 / 3:
        obs = "through take predictions"
    elif sh["looks"] >= 2 / 3 and sh["takes"] <= 1 / 3:
        obs = "through look and check predictions (explanation IIo)"
    else:
        obs = "takes and looks jointly"
    out["reading"] = f"{level}; {obs}"
    return out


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
            try:
                m = DM.run_metrics(DM.read_scores(d / "scores_final.jsonl.gz"), P)
            except Exception as e:  # noqa: BLE001  (one bad model must not stop the report; review I11.9)
                out[f"{arm}|{seed}"] = {"error": repr(e)}
                continue
            rep = read_json(d / "repro.json") or {}
            lens = [(k, m.get(f"E_len{k}")) for k in range(6) if m.get(f"E_len{k}") is not None]
            hs = float(np.polyfit([k for k, _ in lens], [v for _, v in lens], 1)[0]) if len(lens) >= 3 else None
            out[f"{arm}|{seed}"] = {k: m.get(k) for k in ("E", "Ep", "G_retry", "R_retry", "D_retry", "learned_dynamics",
                                                          "G_locked", "G_carried")} | {
                "E_history_slope": hs, "repro_exact": rep.get("exact"), "repro_within_tol": rep.get("within_tol"),
                "repro_max_abs": rep.get("max_abs")}
    return out


def bridge(DR: dict, dist: dict) -> dict:
    """Exploratory: does a model's measured distortion predict its planner line cost? Across all retrained models, and
    within arm (seed-to-seed variation at a fixed dose)."""
    out = {}
    for unit in UNITS:
        for x in ("E", "Ep", "G_retry", "E_history_slope", "look_error"):
            xs, ys, arms = [], [], []
            for k, d in dist.items():
                arm, seed = k.split("|")
                u = DR.get((arm, int(seed), unit))
                v = (u or {}).get("pred_error_with", {}).get("look_goal_p_error") if x == "look_error" else d.get(x)
                if u is not None and v is not None:
                    xs.append(v); ys.append(u["line_cost"]); arms.append(arm)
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
                v = [r[f"pred_error_{role}"][f] for r in rows if r.get(f"pred_error_{role}", {}).get(f) is not None]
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
                "look_err_with": pe("with", "look_goal_p_error"), "look_err_without": pe("without", "look_goal_p_error"),
                "open_err_sd_with": pe("with", "open_logodds_error_sd"),
                "open_err_sd_without": pe("without", "open_logodds_error_sd"),
                "open_err_without_vs_aligned": pe("without_vs_aligned", "open_logodds_error"),
                "look_err_without_vs_aligned": pe("without_vs_aligned", "look_goal_p_error")}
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
    dist = dr_distortion(root, probes)
    M = {"commit": head, "gate": read_json(root / "gate.json"), "problems": problems,
         "primary": primary(LM, DR), "secondary": secondary(LM, DR, W6, dist),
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
    M["dr_distortion"] = dist
    one = lambda U_, arm, unit, seeds: test([(s, U_[(arm, s, unit)]["line_cost"]) for s in seeds  # noqa: E731
                                             if (arm, s, unit) in U_], 2)
    M["decomposition"] = {}
    for plat, U_, arms, seeds in (("lm", LM["units"], ("P",), B2_SEEDS), ("dr", DR, ("rm1", "rmh", "rph", "rp1"), DR_SEEDS),
                                  ("w6", W6, ("P", "PR"), W6_SEEDS)):
        for arm in arms:
            for unit in ("voi", "thr_voi"):
                r1 = one(U_, arm, unit, seeds)
                mg = MARGINS["Dplus"] if plat == "dr" else MARGIN
                rd = reading(dict(r1, p_holm=r1.get("p", 1.0), min_seeds=2), mg) if r1["n"] >= 2 else "not computed"
                M["decomposition"][f"{plat}|{arm}|{unit}"] = decomposition(U_, arm, unit, seeds, rd)
    M["dr_repro"] = {"n": len(dist), "exact": sum(1 for d in dist.values() if d.get("repro_exact")),
                     "within_tol": sum(1 for d in dist.values() if d.get("repro_within_tol")),
                     "metric_errors": sum(1 for d in dist.values() if "error" in d)}      # confirming review N1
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
    L += ["## Primary family (Holm over five tests; margins: 2 points for O1 to O3, 1 point for D+ and D-)", "",
          "| Test | What it compares | Seeds | Estimate (95% interval) | 90% interval | Holm p | Sign-flip p | Reading |",
          "|---|---|---|---|---|---|---|---|"]
    for k in FAMILY:
        r = M["primary"][k]
        c90 = f"{r['ci90'][0]:+.1f} to {r['ci90'][1]:+.1f}" if r.get("ci90") else "n/a"
        sf = "n/a" if r.get("p_sign_flip") is None else f"{r['p_sign_flip']:.3g}"
        L.append(f"| {k} | {PLAIN[k]} | {r['n']} | {ci(r)} | {c90} | "
                 f"{r['p_holm']:.3g} | {sf} | {r['reading']} |")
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
          "First take with / without | Strict settled takes with / without | Open error with / without (spread) | "
          "Settled p with / without | Look error with / without | Without the line, against the values with it: open, look |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for plat, rows in M["layers"].items():
        for k, v in rows.items():
            fd = "; ".join(f"{a} {b:.2f}" for a, b in sorted(v["first_divergence"].items()))
            L.append(f"| {plat} {k} | {v['seeds']} | {v['line_cost']:+.1f} | {v['line_cost_realised']:+.1f} | "
                     f"{v['cost_with']:+.1f} / {v['cost_without']:+.1f} | {v['decision_change_share']:.2f} | {fd} | "
                     f"{v['first_take_with']:.2f} / {v['first_take_without']:.2f} | "
                     f"{v['strict_settled_with']:.2f} / {v['strict_settled_without']:.2f} | "
                     f"{f1(v['open_err_with'], 2)} / {f1(v['open_err_without'], 2)} "
                     f"({f1(v['open_err_sd_with'], 2)} / {f1(v['open_err_sd_without'], 2)}) | "
                     f"{f1(v['settled_p_with'], 2)} / {f1(v['settled_p_without'], 2)} | "
                     f"{f1(v['look_err_with'], 2)} / {f1(v['look_err_without'], 2)} | "
                     f"{f1(v['open_err_without_vs_aligned'], 2)}, {f1(v['look_err_without_vs_aligned'], 2)} |")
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
    L += ["", "## Route decomposition (pre-specified reading, design section 6)", "",
          "Each hybrid replaces part of the model's predictions with exact ones and replays the planner on the same "
          "episodes; the share is the hybrid's line cost over the model's.", "",
          "| Platform, arm, planner | Seeds | Model line cost | Takes only | Looks only | Pattern only | Level only | Reading |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in M.get("decomposition", {}).items():
        sh = lambda m: "n/a" if r.get(f"share_{m}") is None else f"{r[f'share_{m}']:.2f}"  # noqa: E731
        L.append(f"| {k} | {r['seeds']} | {f1(r.get('model_line_cost'))} | {sh('takes')} | {sh('looks')} | "
                 f"{sh('pattern')} | {sh('level')} | {r['reading']} |")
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
    import os
    import time
    M = analyse(Path(a.root), head, Path(a.dr_probes) if a.dr_probes else None)
    M["written"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    files = {"metrics.json": json.dumps(M, indent=1, default=str), "W8c_report.md": report(M)}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n" for k, v in files.items())
    # each analysis writes its own folder, then replaces the shared one file by file, atomically (review I8)
    for out in (Path(a.out + f"_{os.environ.get('SLURM_JOB_ID') or 'local'}"), Path(a.out)):
        out.mkdir(parents=True, exist_ok=True)
        for k, v in files.items():
            tmp = out / f".{k}.tmp{os.getpid()}"
            tmp.write_text(v)
            os.replace(tmp, out / k)
    print(files["SHA256SUMS"])


if __name__ == "__main__":
    main()
