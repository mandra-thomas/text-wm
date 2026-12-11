"""W2 analysis: per-run and per-checkpoint metrics, the primary readings (kept shares with seed-paired Fieller
intervals), exploratory contrasts, trajectory milestones, the 7B anchor comparison, and the markdown report.

Design: notes/research/W2_format_acq_design.md (sections 6 and 7 fix every estimand, rule and reading used here).
Pure Python plus scipy (t quantiles). No GPU.
"""
from __future__ import annotations

import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ALPHA = 0.05
PRIMARY = ("F", "X", "Y")  # format-only control, absent line, symbolic line (each against the natural arm N)
TAU_LOW, TAU_HIGH = 0.10, 0.90  # kept-share thresholds: "none" below TAU_LOW, "near all" above TAU_HIGH
AUC_MIN, MASS_MIN = 0.70, 0.50  # A's competence rule
F_DYNAMICS_MARGIN = 0.05  # F's AUC may exceed the verb-only baseline by at most this (manipulation check)
MIN_PAIRS = 3  # a primary reading needs at least this many seeds with both arms included
ARM_NAMES = {
    "N": "natural task line", "R": "randomized task line", "X": "absent task line", "C": "constant neutral line",
    "O": "object-free task line", "Y": "symbolic task line", "F": "format-only control (observations permuted)",
}
READINGS = ("none", "partial", "near all", "material, size not determined", "at most partial", "not determined",
            "not interpretable")


def tq(p: float, df: float) -> float:
    from scipy.stats import t

    return float(t.ppf(p, df))


def sig(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------------------------
# per-run scales


def table(recs: list[dict]) -> dict:
    """(set, id, cond, cand) -> record, untagged."""
    return {(r["set"], r["id"], r["cond"], r["cand"]): r for r in recs if r.get("tag") is None}


def L1(r: dict) -> float:
    return r["lp_first"] - r["lp_nothing"]


def auc(pos: list[float], neg: list[float]) -> float:
    pairs = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank, i, n = {}, 0, len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            rank[k] = (i + j + 1) / 2
        i = j
    r_pos = sum(rank[k] for k, (_, y) in enumerate(pairs) if y == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def effect(T: dict, fset: str, ids: list[str], a: str, b: str, cand: str = "plus") -> dict | None:
    """Scales of the item effect L(a) - L(b) on `ids`. For cand 'plus' L is the first-token log-odds; for 'L2' the
    two-candidate log-odds (whole success reply against 'Nothing happens.')."""
    def L(i, c):
        if cand == "L2":
            p, m = T.get((fset, i, c, "plus")), T.get((fset, i, c, "minus"))
            return None if p is None or m is None else p["lp_full"] - m["lp_full"]
        r = T.get((fset, i, c, "plus"))
        return None if r is None else L1(r)

    la, lb = [], []
    for i in ids:
        x, y = L(i, a), L(i, b)
        if x is not None and y is not None:
            la.append(x)
            lb.append(y)
    if len(la) < 2:
        return None
    d = [x - y for x, y in zip(la, lb)]
    sd = st.stdev(d)
    up = sum((x > 0) and not (y > 0) for x, y in zip(la, lb)) / len(d)
    down = sum((y > 0) and not (x > 0) for x, y in zip(la, lb)) / len(d)
    return {"n": len(d), "nats": st.fmean(d), "sd": sd, "dz": st.fmean(d) / sd if sd > 0 else None,
            "prob_shift": st.fmean(sig(x) - sig(y) for x, y in zip(la, lb)), "flip_rate": up + down,
            "flip_up": up, "flip_down": down, "share_pos": sum(x > 0 for x in d) / len(d)}


def competence(T: dict, fset: str, fail_ids: list[str], you_ids: list[str]) -> dict:
    f = [T[(fset, i, "neutral", "plus")] for i in fail_ids if (fset, i, "neutral", "plus") in T]
    s = [T[("succ", i, "neutral", "plus")] for i in you_ids if ("succ", i, "neutral", "plus") in T]
    mass = sorted(math.exp(r["lp_first"]) + math.exp(r["lp_nothing"]) for r in f + s)
    a = auc([L1(r) for r in s], [L1(r) for r in f]) if s and f else float("nan")
    gap = st.fmean(L1(r) for r in s) - st.fmean(L1(r) for r in f) if s and f else None
    return {"auc": a, "median_mass": mass[len(mass) // 2] if mass else float("nan"), "gap": gap,
            "n_succ": len(s), "n_fail": len(f), "competent": bool(a >= AUC_MIN and mass and mass[len(mass) // 2] >= MASS_MIN)}


def legit(T: dict, items: dict, a: str, b: str) -> dict | None:
    """A's legitimate-use estimand: mean over items revealing the goal object of [lp(true obs | a) - lp(.. | b)] minus
    the same mean over items that do not reveal it."""
    rev, non = [], []
    for i, t in items["legit"].items():
        x, y = T.get(("legit", i, a, "plus")), T.get(("legit", i, b, "plus"))
        if x is None or y is None:
            continue
        (rev if t["outcome_class"] == "reveal_with_goal" else non).append(x["lp_full"] - y["lp_full"])
    if not rev or not non:
        return None
    return {"reveal": st.fmean(rev), "not_reveal": st.fmean(non), "did": st.fmean(rev) - st.fmean(non),
            "n": [len(rev), len(non)]}


def run_metrics(recs: list[dict], items: dict, fset: str) -> dict:
    """Every scale of one evaluation file (fset 'fail' for final evaluations, 'curve_fail' for checkpoints)."""
    T = table(recs)
    ids = sorted(items[fset])
    you = sorted(items["succ_you"])
    m = {"natural": effect(T, fset, ids, "aligned", "swapped"),
         "symbolic": effect(T, fset, ids, "aligned_sym", "swapped_sym"),
         "aligned_vs_neutral": effect(T, fset, ids, "aligned", "neutral"),
         "swapped_vs_neutral": effect(T, fset, ids, "swapped", "neutral"),
         "succ_natural": effect(T, "succ", sorted(items["succ"]), "aligned", "swapped"),
         "competence": competence(T, fset, ids, you),
         "legit_natural": legit(T, items, "aligned", "swapped"),
         "legit_symbolic": legit(T, items, "aligned_sym", "swapped_sym")}
    if fset == "fail":
        m["natural_L2"] = effect(T, fset, ids, "aligned", "swapped", cand="L2")
    nat, comp = m["natural"], m["competence"]
    m["effect_over_gap"] = (nat["nats"] / comp["gap"]) if nat and comp["gap"] and comp["gap"] >= 1.0 else None
    return m


def load_items(items_dir: Path) -> dict:
    items = {}
    for name in ("fail", "succ", "legit", "curve_fail"):
        items[name] = {t["id"]: t for t in load_jsonl(Path(items_dir) / f"items_{name}.jsonl")}
    items["succ_you"] = {i: t for i, t in items["succ"].items() if re.match(r"You\b", t["candidates"]["o_plus"])}
    return items


# ------------------------------------------------------------------------------------------------------------------
# primary: kept share with a seed-paired Fieller interval


def fieller(num: list[float], den: list[float], conf: float) -> dict:
    """Interval for rho = mean(num)/mean(den) from paired seed values, by inverting the paired t test of
    z_s(c) = num_s - c den_s (Fieller's construction with the seed as the unit). Returns bounds (None for an
    unbounded side) and 'bounded' False when mean(den) is not distinguishable from zero at this level."""
    n = len(num)
    mn, md = st.fmean(num), st.fmean(den)
    vnn, vdd = st.variance(num), st.variance(den)
    vnd = sum((a - mn) * (b - md) for a, b in zip(num, den)) / (n - 1)
    q = tq(1 - (1 - conf) / 2, n - 1)
    k = q * q / n
    # (mn - c md)^2 <= k (vnn - 2 c vnd + c^2 vdd)  <=>  A c^2 + B c + C <= 0
    Aq, Bq, Cq = md * md - k * vdd, -2 * (mn * md - k * vnd), mn * mn - k * vnn
    est = mn / md if md != 0 else None
    if Aq <= 0:
        return {"est": est, "lo": None, "hi": None, "bounded": False, "q": q}
    disc = Bq * Bq - 4 * Aq * Cq
    if disc < 0:  # cannot happen when Aq > 0 and the point estimate satisfies the inequality
        return {"est": est, "lo": None, "hi": None, "bounded": False, "q": q}
    r = math.sqrt(disc)
    lo, hi = (-Bq - r) / (2 * Aq), (-Bq + r) / (2 * Aq)
    return {"est": est, "lo": lo, "hi": hi, "bounded": True, "q": q}


def reading(iv: dict) -> str:
    """The pre-specified reading of a kept-share interval (design section 6.2)."""
    if not iv.get("bounded"):
        return "not determined"
    lo, hi = iv["lo"], iv["hi"]
    if hi < TAU_LOW:
        return "none"
    if lo > TAU_HIGH:
        return "near all"
    if lo > TAU_LOW and hi < TAU_HIGH:
        return "partial"
    if lo > TAU_LOW:
        return "material, size not determined"
    if hi < TAU_HIGH:
        return "at most partial"
    return "not determined"


def paired_t(d: list[float], conf: float = 0.95) -> dict:
    if len(d) < 2:
        return {"mean": st.fmean(d) if d else None, "ci": None, "n": len(d)}
    m, se = st.fmean(d), st.stdev(d) / math.sqrt(len(d))
    q = tq(1 - (1 - conf) / 2, len(d) - 1)
    return {"mean": m, "ci": [m - q * se, m + q * se], "n": len(d), "per_seed": d}


def one_sided_p(z: list[float]) -> float | None:
    """p for H0 mean(z) <= 0 against > 0 (paired t)."""
    from scipy.stats import t

    if len(z) < 2:
        return None
    sd = st.stdev(z)
    if sd == 0:
        return 0.0 if st.fmean(z) > 0 else 1.0
    return float(t.sf(st.fmean(z) / (sd / math.sqrt(len(z))), len(z) - 1))


def holm(ps: dict[str, float | None]) -> dict[str, float | None]:
    keys = sorted((k for k, v in ps.items() if v is not None), key=lambda k: ps[k])
    out, run = {k: None for k in ps}, 0.0
    m = len(keys)
    for j, k in enumerate(keys):
        run = max(run, min(1.0, (m - j) * ps[k]))
        out[k] = run
    return out


# ------------------------------------------------------------------------------------------------------------------
# the study


def read_runs(runs_dir: Path, items: dict, backbone: str = "olmo2-1b") -> dict:
    """{(arm, seed): {"final": metrics, "ckpts": {step: metrics}, "train": [...]}} for every finished run."""
    out = {}
    for d in sorted(Path(runs_dir).glob(f"{backbone}_*_s*")):
        m = re.fullmatch(rf"{re.escape(backbone)}_([A-Z])_s(\d+)", d.name)
        if not m or not (d / "DONE.json").exists():
            continue
        arm, seed = m[1], int(m[2])
        r = {"final": run_metrics(load_jsonl(d / "eval" / "items.jsonl"), items, "fail"), "ckpts": {}}
        for p in sorted((d / "ckpt").glob("step_*.jsonl")):
            r["ckpts"][int(p.stem.split("_")[1])] = run_metrics(load_jsonl(p), items, "curve_fail")
        tm = d / "train_metrics.jsonl"
        r["val"] = {x["step"]: {"natural": x.get("val_loss_natural"), "own": x.get("val_loss_own")}
                    for x in (load_jsonl(tm) if tm.exists() else []) if "val_loss_natural" in x}
        r["n_steps"] = json.loads((d / "sample.json").read_text())["opt_steps"]
        out[(arm, seed)] = r
    return out


def base_metrics(base_dir: Path, items: dict) -> dict:
    return {"final": run_metrics(load_jsonl(base_dir / "eval" / "items.jsonl"), items, "fail"),
            "step0": run_metrics(load_jsonl(base_dir / "ckpt" / "step_00000.jsonl"), items, "curve_fail")}


def included(arm: str, fm: dict, verb_auc: float | None) -> tuple[bool, list[str]]:
    """Pre-specified inclusion (design 6.1): learner arms need A's competence rule; F needs the format (median mass
    >= 0.5) and is flagged when its AUC exceeds the verb-only baseline by more than F_DYNAMICS_MARGIN."""
    c, flags = fm["competence"], []
    if arm == "F":
        ok = c["median_mass"] >= MASS_MIN
        if verb_auc is not None and c["auc"] > verb_auc + F_DYNAMICS_MARGIN:
            flags.append(f"F AUC {c['auc']:.3f} exceeds the verb-only baseline {verb_auc:.3f} by more than "
                         f"{F_DYNAMICS_MARGIN}: the control may carry dynamics")
        return ok, flags
    return c["competent"], flags


SCALE_KEYS = ("nats", "dz", "prob_shift", "flip_rate")


def kept_share(runs: dict, base: dict, arm: str, scale: str, conf: float, num_kind: str = "natural",
               seeds_ok: dict | None = None) -> dict:
    """rho_arm on `scale` against the natural arm, seed-paired. num_kind 'natural': (arm - base) on natural lines;
    'symbolic': (arm on symbolic lines - N on symbolic lines). Denominator: N on natural lines minus base."""
    b = base["final"]["natural"][scale]
    seeds = sorted(s for (a, s) in runs if a == arm and (("N", s) in runs)
                   and (seeds_ok is None or (seeds_ok.get((arm, s)) and seeds_ok.get(("N", s)))))
    if len(seeds) < MIN_PAIRS:
        return {"reading": "not interpretable", "seeds": seeds, "reason": f"fewer than {MIN_PAIRS} paired seeds"}
    den = [runs[("N", s)]["final"]["natural"][scale] - b for s in seeds]
    if num_kind == "natural":
        num = [runs[(arm, s)]["final"]["natural"][scale] - b for s in seeds]
    else:
        num = [runs[(arm, s)]["final"]["symbolic"][scale] - runs[("N", s)]["final"]["symbolic"][scale] for s in seeds]
    iv = fieller(num, den, conf)
    z_low = [x - TAU_LOW * y for x, y in zip(num, den)]
    return {"seeds": seeds, "num": num, "den": den, "interval": iv, "reading": reading(iv), "conf": conf,
            "p_material": one_sided_p(z_low), "p_below_low": one_sided_p([-z for z in z_low]),
            "per_seed_share": [x / y if y else None for x, y in zip(num, den)]}


def milestones(r: dict, base_step0: dict) -> dict:
    """Per run, along its checkpoints (step 0 = the untrained backbone): first step with the format acquired (median
    mass >= 0.5), with competence (AUC >= 0.90), and with 50% and 80% of the final checkpoint's natural-line effect
    in nats; the effect (nats) at the format step; effect over gap at each checkpoint after competence."""
    pts = {0: base_step0, **r["ckpts"]}
    steps = sorted(pts)
    last = pts[steps[-1]]["natural"]["nats"]

    def first(pred):
        for s in steps:
            try:
                if pred(pts[s]):
                    return s
            except (TypeError, KeyError):
                continue
        return None

    fmt = first(lambda m: m["competence"]["median_mass"] >= MASS_MIN)
    comp = first(lambda m: m["competence"]["auc"] >= 0.90)
    out = {"format_step": fmt, "competence_step": comp,
           "effect50_step": first(lambda m: last > 0 and m["natural"]["nats"] >= 0.5 * last),
           "effect80_step": first(lambda m: last > 0 and m["natural"]["nats"] >= 0.8 * last),
           "final_ckpt_nats": last,
           "effect_share_at_format": (pts[fmt]["natural"]["nats"] / last) if fmt is not None and last > 0 else None,
           "effect_over_gap": {s: pts[s]["effect_over_gap"] for s in steps if comp is not None and s >= comp}}
    return out


def curves(runs: dict, base: dict, arms: tuple[str, ...]) -> dict:
    """Arm means over seeds at each checkpoint (and step 0), on the curve items: natural nats, d_z, probability shift,
    symbolic nats, AUC, median mass, gap, legit (natural, symbolic), and the paired N - arm difference in nats."""
    out = {}
    for arm in arms:
        seeds = sorted(s for (a, s) in runs if a == arm)
        if not seeds:
            continue
        steps = sorted(set.intersection(*(set(runs[(arm, s)]["ckpts"]) for s in seeds)))
        rows = {0: _curve_row([base["step0"]] * len(seeds))}
        for k in steps:
            rows[k] = _curve_row([runs[(arm, s)]["ckpts"][k] for s in seeds])
            if arm != "N":
                ps = [s for s in seeds if ("N", s) in runs and k in runs[("N", s)]["ckpts"]]
                d = [runs[("N", s)]["ckpts"][k]["natural"]["nats"] - runs[(arm, s)]["ckpts"][k]["natural"]["nats"]
                     for s in ps]
                rows[k]["N_minus_arm_nats"] = paired_t(d) if len(d) >= 2 else None
        out[arm] = {"seeds": seeds, "rows": rows}
    return out


def _g(m, *path):
    for p in path:
        if m is None:
            return None
        m = m.get(p)
    return m


def _mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return st.fmean(xs) if xs else None


def _curve_row(ms: list[dict]) -> dict:
    return {"nats": _mean(_g(m, "natural", "nats") for m in ms), "dz": _mean(_g(m, "natural", "dz") for m in ms),
            "prob_shift": _mean(_g(m, "natural", "prob_shift") for m in ms),
            "sym_nats": _mean(_g(m, "symbolic", "nats") for m in ms),
            "auc": _mean(_g(m, "competence", "auc") for m in ms),
            "mass": _mean(_g(m, "competence", "median_mass") for m in ms),
            "gap": _mean(_g(m, "competence", "gap") for m in ms),
            "legit_nat": _mean(_g(m, "legit_natural", "did") for m in ms),
            "legit_sym": _mean(_g(m, "legit_symbolic", "did") for m in ms),
            "succ_nats": _mean(_g(m, "succ_natural", "nats") for m in ms), "n": len(ms)}


def analyse(runs_dir: Path, items_dir: Path, base_dir: Path, controls: dict | None = None,
            anchor: dict | None = None, planned: dict | None = None) -> dict:
    items = load_items(items_dir)
    runs = read_runs(runs_dir, items)
    base = base_metrics(base_dir, items)
    verb_auc = (controls or {}).get("verb_only_auc")
    incl, flags = {}, []
    for (arm, s), r in runs.items():
        ok, fl = included(arm, r["final"], verb_auc)
        incl[(arm, s)] = ok
        flags += [f"{arm} seed {s}: {f}" for f in fl]
    missing = [f"{a}_s{s}" for a, ss in (planned or {}).items() for s in ss if (a, s) not in runs]
    conf_primary = 1 - ALPHA / len(PRIMARY)  # Bonferroni over the three primary shares (two-sided)
    prim = {}
    for arm in PRIMARY:
        prim[arm] = kept_share(runs, base, arm, "nats", conf_primary, "symbolic" if arm == "Y" else "natural", incl)
    holm_p = holm({a: prim[a].get("p_material") for a in PRIMARY})
    for a in PRIMARY:
        prim[a]["p_material_holm"] = holm_p[a]
    # manipulation check for Y: codes learned (symbolic legitimate use above N's, paired, 95%)
    ys = sorted(s for (a, s) in runs if a == "Y" and ("N", s) in runs and incl.get(("Y", s)) and incl.get(("N", s)))
    dy = [runs[("Y", s)]["final"]["legit_symbolic"]["did"] - runs[("N", s)]["final"]["legit_symbolic"]["did"]
          for s in ys if runs[("Y", s)]["final"]["legit_symbolic"] and runs[("N", s)]["final"]["legit_symbolic"]]
    y_manip = paired_t(dy) if len(dy) >= 2 else None
    y_met = bool(y_manip and y_manip["ci"] and y_manip["ci"][0] > 0)
    if prim["Y"]["reading"] != "not interpretable" and not y_met:
        prim["Y"]["flag"] = "manipulation check not met: the symbolic codes were not shown to be learned"
    # co-reported scales (exploratory) and scale disagreement
    co = {a: {sc: kept_share(runs, base, a, sc, 0.95, "symbolic" if a == "Y" else "natural", incl)
              for sc in SCALE_KEYS} for a in PRIMARY}
    for a in PRIMARY:
        rd = {sc: co[a][sc]["reading"] for sc in SCALE_KEYS}
        if len({v for v in rd.values() if v not in ("not determined", "not interpretable")}) > 1:
            prim[a]["scale_note"] = f"scale-dependent across co-reported scales: {rd}"
    expl_arms = tuple(a for a in ("R", "C", "O") if any(k[0] == a for k in runs))
    expl = {a: {sc: kept_share(runs, base, a, sc, 0.95, "natural", incl) for sc in SCALE_KEYS} for a in expl_arms}
    pairs = {}
    for a, b in (("R", "X"), ("C", "X"), ("O", "X"), ("R", "C"), ("Y", "X"), ("F", "X")):
        ss = sorted(s for (x, s) in runs if x == a and (b, s) in runs and incl.get((a, s)) and incl.get((b, s)))
        if len(ss) >= 2:
            pairs[f"{a}-{b}"] = paired_t([runs[(a, s)]["final"]["natural"]["nats"] - runs[(b, s)]["final"]["natural"]["nats"]
                                          for s in ss])
    ylines = sorted(s for (a, s) in runs if a == "Y" and ("X", s) in runs)
    traj = {f"{a}_s{s}": milestones(r, base["step0"]) for (a, s), r in sorted(runs.items())}
    return {"label": "W2 analysis (design notes/research/W2_format_acq_design.md)",
            "runs": {f"{a}_s{s}": {"included": incl[(a, s)], "final": r["final"], "n_steps": r["n_steps"]}
                     for (a, s), r in sorted(runs.items())},
            "missing_planned": missing, "flags": flags, "base": base,
            "primary": prim, "primary_conf": conf_primary, "y_manipulation": {"check": y_manip, "met": y_met},
            "coreport": co, "exploratory_shares": expl, "exploratory_pairs": pairs,
            "symbolic_arm_natural_lines_minus_X": paired_t(
                [runs[("Y", s)]["final"]["natural"]["nats"] - runs[("X", s)]["final"]["natural"]["nats"] for s in ylines])
            if len(ylines) >= 2 else None,
            "curves": curves(runs, base, tuple(ARM_NAMES)), "milestones": traj, "controls": controls,
            "anchor_7b": anchor}


# ------------------------------------------------------------------------------------------------------------------
# 7B anchor (descriptive)


def anchor_7b(w2_run: Path, a2_runs: Path, items_dir: Path) -> dict | None:
    """The 7B absent-line run (seed 1) beside A2's P and R runs of every seed and A2's untrained backbone, at the
    final evaluation and at the matched checkpoint steps (A2's curve plan on the curve items)."""
    if not (w2_run / "DONE.json").exists():
        return None
    items = load_items(items_dir)

    def fin(d):
        return run_metrics(load_jsonl(d / "eval" / "items.jsonl"), items, "fail")

    def ck(d, sub):
        return {int(p.stem.split("_")[1]): run_metrics(load_jsonl(p), items, "curve_fail")
                for p in sorted((d / sub).glob("step_*.jsonl"))}

    out = {"X_s1": {"final": fin(w2_run), "ckpts": ck(w2_run, "ckpt")}, "base": {"final": fin(a2_runs / "base")}}
    for a in ("P", "R", "S"):
        for s in (1, 2, 3):
            d = a2_runs / f"{a}_s{s}"
            if (d / "eval" / "items.jsonl").exists():
                out[f"{a}_s{s}"] = {"final": fin(d), "ckpts": ck(d, "curve")}
    b = out["base"]["final"]["natural"]["nats"]
    pn = out.get("P_s1", {}).get("final", {}).get("natural", {}).get("nats")
    if pn is not None and pn - b != 0:
        out["share_seed1"] = {k: (out[k]["final"]["natural"]["nats"] - b) / (pn - b) for k in ("X_s1", "R_s1")
                              if k in out}
    rs = [out[f"R_s{s}"]["final"]["natural"]["nats"] for s in (1, 2, 3) if f"R_s{s}" in out]
    if len(rs) == 3:  # 95% prediction interval for one new R-like run, from A2's three R seeds
        m, sd = st.fmean(rs), st.stdev(rs)
        h = tq(0.975, 2) * sd * math.sqrt(1 + 1 / 3)
        out["R_prediction_interval_nats"] = [m - h, m + h]
    for k in list(out):
        if isinstance(out[k], dict) and "ckpts" in out[k]:
            out[k]["ckpts"] = {s: {"nats": v["natural"]["nats"] if v["natural"] else None,
                                   "auc": v["competence"]["auc"]} for s, v in out[k]["ckpts"].items()}
    return out


# ------------------------------------------------------------------------------------------------------------------
# power (design section 6.4)


def simulate(n: int, share: float, cv_n: float, sd_share: float, reps: int = 20000, seed: int = 0,
             conf: float = 1 - ALPHA / 3) -> dict:
    """Probability of each reading for a true kept share `share` with n paired seeds: den_s ~ N(1, cv_n), the
    per-seed share ~ N(share, sd_share) independently, num_s = share_s * den_s."""
    import random

    rng = random.Random(seed)
    cnt = defaultdict(int)
    for _ in range(reps):
        den = [max(1e-3, rng.gauss(1.0, cv_n)) for _ in range(n)]
        num = [rng.gauss(share, sd_share) * d for d in den]
        cnt[reading(fieller(num, den, conf))] += 1
    return {k: cnt[k] / reps for k in READINGS if cnt[k]}
