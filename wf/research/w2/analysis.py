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
TAU = 0.25  # a kept share above this is "above a quarter", below it "below a quarter" (design section 6.2)
AUC_MIN, MASS_MIN = 0.70, 0.50  # A's competence rule
F_LEAK_MARGIN = 0.05  # the format-only control's AUC may exceed the untrained backbone's by at most this
MIN_PAIRS = 4  # a primary reading needs at least this many seeds with both arms read
ARM_NAMES = {
    "N": "natural task line", "R": "randomized task line", "X": "absent task line", "C": "constant neutral line",
    "O": "object-free task line", "Y": "symbolic task line", "F": "format-only control",
}
READINGS = ("above a quarter", "present, size not determined", "small but present",
            "below a quarter, zero not excluded", "reversed", "not determined", "not interpretable",
            "no effect to decompose")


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
            "prob_shift": st.fmean(sig(x) - sig(y) for x, y in zip(la, lb)), "flip_rate": up + down, "net_flip": up - down,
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
    """Every scale of one evaluation file. fset: the failures' set label, 'fail' (final evaluations, 1,500 items),
    'ckpt_fail' (W2 checkpoints: scales on the 375 curve items, within-cue competence on the named failures) or
    'curve_fail' (A2's curve files)."""
    T = table(recs)
    ids = sorted(items["fail"] if fset == "fail" else items["curve_fail"])
    you = sorted(items["succ_you"])
    sym_set = "fail" if fset == "fail" else "curve_fail"
    named, you_named = sorted(items["named"]), sorted(items["succ_you_named"])
    m = {"natural": effect(T, fset, ids, "aligned", "swapped"),
         "symbolic": effect(T, sym_set, ids, "aligned_sym", "swapped_sym"),
         "mention": effect(T, fset, ids, "aligned_mention", "swapped_mention"),
         "natural_named": effect(T, fset, named, "aligned", "swapped"),
         "aligned_vs_neutral": effect(T, fset, ids, "aligned", "neutral"),
         "swapped_vs_neutral": effect(T, fset, ids, "swapped", "neutral"),
         "succ_natural": effect(T, "succ", sorted(items["succ"]), "aligned", "swapped"),
         "competence": competence(T, fset, ids, you),
         "competence_within_cue": competence(T, fset, named, you_named),
         "legit_natural": legit(T, items, "aligned", "swapped"),
         "legit_symbolic": legit(T, items, "aligned_sym", "swapped_sym")}
    if fset == "fail":
        m["natural_L2"] = effect(T, fset, ids, "aligned", "swapped", cand="L2")
        m["natural_step0"] = effect(T, fset, sorted(i for i in ids if items["fail"][i].get("history_len") == 0),
                                    "aligned", "swapped")
    nat, comp = m["natural"], m["competence"]
    m["effect_over_gap"] = (nat["nats"] / comp["gap"]) if nat and comp["gap"] and comp["gap"] >= 1.0 else None
    return m


def named_in_history(t: dict) -> bool:
    """The goal object's name appears in an earlier observation (A2_coreport's rule): the surface cue that a working
    action's object has usually been seen (methods review, FATAL-1)."""
    h = " ".join(o for _a, o in t.get("history_pairs") or [])
    return re.search(rf"\b{re.escape(t.get('goal_object') or '?')}\b(?=[ ,.])", h) is not None


def load_items(items_dir: Path) -> dict:
    items = {}
    for name in ("fail", "succ", "legit", "curve_fail"):
        items[name] = {t["id"]: t for t in load_jsonl(Path(items_dir) / f"items_{name}.jsonl")}
    items["succ_you"] = {i: t for i, t in items["succ"].items() if re.match(r"You\b", t["candidates"]["o_plus"])}
    items["named"] = {i: t for i, t in items["fail"].items() if named_in_history(t)}
    items["succ_you_named"] = {i: t for i, t in items["succ_you"].items() if named_in_history(t)
                               and re.search(rf"\b{re.escape(t['goal_object'])}\b", t.get("action") or "")}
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
    if lo > TAU:
        return "above a quarter"
    if hi < 0:
        return "reversed"
    if hi < TAU:
        return "small but present" if lo > 0 else "below a quarter, zero not excluded"
    return "present, size not determined" if lo > 0 else "not determined"


def side(rd: str) -> str:
    """Which side of a quarter a reading puts the share on."""
    if rd == "above a quarter":
        return "above"
    return "below" if rd in ("small but present", "below a quarter, zero not excluded", "reversed") else "unknown"


def paired_t(d: list[float], conf: float = 0.95) -> dict:
    if len(d) < 2:
        return {"mean": st.fmean(d) if d else None, "ci": None, "n": len(d)}
    m, se = st.fmean(d), st.stdev(d) / math.sqrt(len(d))
    q = tq(1 - (1 - conf) / 2, len(d) - 1)
    return {"mean": m, "ci": [m - q * se, m + q * se], "n": len(d), "per_seed": d}


# ------------------------------------------------------------------------------------------------------------------
# the study


def read_runs(runs_dir: Path, items: dict, backbone: str = "olmo2-1b") -> dict:
    """{(arm, seed): {"final": metrics, "ckpts": {step: metrics}, "train": [...]}} for every finished run."""
    out = {}
    cset = "ckpt_fail"
    for d in sorted(Path(runs_dir).glob(f"{backbone}_*_s*")):
        m = re.fullmatch(rf"{re.escape(backbone)}_([A-Z])_s(\d+)", d.name)
        if not m or not (d / "DONE.json").exists():
            continue
        arm, seed = m[1], int(m[2])
        r = {"final": run_metrics(load_jsonl(d / "eval" / "items.jsonl"), items, "fail"), "ckpts": {}}
        for p in sorted((d / "ckpt").glob("step_*.jsonl")):
            r["ckpts"][int(p.stem.split("_")[1])] = run_metrics(load_jsonl(p), items, cset)
        tm = d / "train_metrics.jsonl"
        r["val"] = {x["step"]: {"natural": x.get("val_loss_natural"), "own": x.get("val_loss_own")}
                    for x in (load_jsonl(tm) if tm.exists() else []) if "val_loss_natural" in x}
        sj = json.loads((d / "sample.json").read_text())
        r["nothing_rate"] = json.loads((d / "DONE.json").read_text())["nothing_rate"]
        r["n_steps"], r["labels"] = sj["opt_steps"], {lab: st_ for lab, st_ in sj["ckpts"]}
        out[(arm, seed)] = r
    return out


def base_metrics(base_dir: Path, items: dict) -> dict:
    return {"final": run_metrics(load_jsonl(base_dir / "eval" / "items.jsonl"), items, "fail"),
            "step0": run_metrics(load_jsonl(base_dir / "ckpt" / "step_00000.jsonl"), items, "ckpt_fail")}


def included(arm: str, r: dict) -> bool:
    """Pre-specified inclusion (design 6.1): learner arms need A's competence rule; the format-only control, which is
    given no outcomes, needs the format: median mass >= 0.5 on the reply tokens, and an average probability of
    "Nothing" on held-out replies within a factor of two of how often it occurs."""
    c, nr = r["final"]["competence"], r["nothing_rate"]
    if arm != "F":
        return c["competent"]
    return bool(c["median_mass"] >= MASS_MIN and nr["freq"] / 2 <= nr["mean_p"] <= 2 * nr["freq"])


SCALE_KEYS = ("nats", "dz", "prob_shift", "net_flip")


def kept_share(runs: dict, base: dict, arm: str, scale: str, conf: float, num_kind: str = "natural",
               seeds_ok: dict | None = None, pop: str = "natural") -> dict:
    """The kept share of `arm` on `scale` against the natural arm, seed-paired. num_kind 'natural': (arm - base);
    'symbolic': (arm on symbolic lines - N on symbolic lines); 'mention': (arm's mention effect - base's). `pop`
    selects the failure items of the natural-line effects ('natural' all, 'natural_named', 'natural_step0').
    Denominator: N - base. Not computed unless N's effect is above the backbone's (95% paired t over seeds)."""
    seeds = sorted(s for (a, s) in runs if a == arm and (("N", s) in runs)
                   and (seeds_ok is None or (seeds_ok.get((arm, s)) and seeds_ok.get(("N", s)))))
    if len(seeds) < MIN_PAIRS:
        return {"reading": "not interpretable", "seeds": seeds, "reason": f"fewer than {MIN_PAIRS} paired seeds"}
    bm = base["final"]
    den = [runs[("N", s)]["final"][pop][scale] - bm[pop][scale] for s in seeds]
    if num_kind == "natural":
        num = [runs[(arm, s)]["final"][pop][scale] - bm[pop][scale] for s in seeds]
    elif num_kind == "mention":
        num = [runs[(arm, s)]["final"]["mention"][scale] - bm["mention"][scale] for s in seeds]
    else:
        num = [runs[(arm, s)]["final"]["symbolic"][scale] - runs[("N", s)]["final"]["symbolic"][scale] for s in seeds]
    d = paired_t(den)
    if not d["ci"] or d["ci"][0] <= 0:
        return {"reading": "no effect to decompose", "seeds": seeds, "num": num, "den": den, "natural_gain": d}
    iv = fieller(num, den, conf)
    return {"seeds": seeds, "num": num, "den": den, "natural_gain": d, "interval": iv, "reading": reading(iv),
            "conf": conf, "per_seed_share": [x / y if y else None for x, y in zip(num, den)]}


def curves(runs: dict, base: dict, arms: tuple[str, ...]) -> dict:
    """Arm means over seeds at each checkpoint label (aligned by label, since seeds' step counts differ by one or
    two) and step 0, on the curve items; and the seed-paired natural-minus-arm difference in nats."""
    out = {}
    for arm in arms:
        seeds = sorted(s for (a, s) in runs if a == arm)
        if not seeds:
            continue
        at = {s: {lab: runs[(arm, s)]["ckpts"].get(k) for lab, k in runs[(arm, s)]["labels"].items()} for s in seeds}
        order = list(runs[(arm, seeds[0])]["labels"])
        rows = {"0": _curve_row([base["step0"]])}
        for lab in order:
            ms = [at[s][lab] for s in seeds if at[s].get(lab)]
            if not ms:
                continue
            rows[lab] = _curve_row(ms)
            xs = [m["natural"]["nats"] for m in ms]
            rows[lab]["nats_ci"] = paired_t(xs)["ci"] if len(xs) >= 2 else None
            if arm != "N":
                d = []
                for s in seeds:
                    n = runs.get(("N", s))
                    m = n and n["ckpts"].get(n["labels"].get(lab))
                    if m and at[s].get(lab):
                        d.append(m["natural"]["nats"] - at[s][lab]["natural"]["nats"])
                rows[lab]["N_minus_arm_nats"] = paired_t(d) if len(d) >= 2 else None
        out[arm] = {"seeds": seeds, "steps": runs[(arm, seeds[0])]["labels"], "rows": rows}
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
            "auc_within_cue": _mean(_g(m, "competence_within_cue", "auc") for m in ms),
            "legit_nat": _mean(_g(m, "legit_natural", "did") for m in ms),
            "legit_sym": _mean(_g(m, "legit_symbolic", "did") for m in ms),
            "succ_nats": _mean(_g(m, "succ_natural", "nats") for m in ms), "n": len(ms)}


STATEMENTS = {  # what each side of a quarter says, per primary arm (design section 7)
    "F": {"above": "learning the transcript format and wording, without being told which outcome occurs, gives at "
                   "least a quarter of the natural arm's effect",
          "below": "learning the transcript format and wording, without being told which outcome occurs, gives less than a quarter "
                   "of the natural arm's effect"},
    "X": {"above": "training that never shows a task line gives at least a quarter of the effect, so much of it needs "
                   "no goal information in the training data. This is NOT attributable to a pretrained association: "
                   "the training transcripts also teach that actions on an already-mentioned object succeed, and that "
                   "learned cue is an equal candidate",
          "below": "without task lines in training, less than a quarter of the effect appears: most of it needs training "
                   "with task lines of some kind (the constant-line arm bears on whether their content matters)"},
    "Y": {"above": "at least a quarter of the effect can be acquired through codes with no pretrained meaning, so it "
                   "can be learned from the trajectories (as a goal-outcome link or as a learned name; not separated)",
          "below": "less than a quarter of the effect is acquired through the codes, although they were learned"},
}


def analyse(runs_dir: Path, items_dir: Path, base_dir: Path, controls: dict | None = None,
            anchor: dict | None = None, planned: dict | None = None) -> dict:
    items = load_items(items_dir)
    runs = read_runs(runs_dir, items)
    base = base_metrics(base_dir, items)
    incl = {k: included(k[0], r) for k, r in runs.items()}
    missing = [f"{a}_s{s}" for a, ss in (planned or {}).items() for s in ss if (a, s) not in runs]
    conf_primary = 1 - ALPHA / len(PRIMARY)  # Bonferroni over the three primary shares (two-sided)
    kind = {a: "symbolic" if a == "Y" else "natural" for a in (*PRIMARY, "R", "C", "O")}

    # manipulation check for Y: codes learned (symbolic legitimate use above N's, paired, 95%)
    ys = sorted(s for (a, s) in runs if a == "Y" and ("N", s) in runs and incl.get(("Y", s)) and incl.get(("N", s)))
    dy = [runs[("Y", s)]["final"]["legit_symbolic"]["did"] - runs[("N", s)]["final"]["legit_symbolic"]["did"]
          for s in ys if runs[("Y", s)]["final"]["legit_symbolic"] and runs[("N", s)]["final"]["legit_symbolic"]]
    y_manip = paired_t(dy) if len(dy) >= 2 else None
    y_met = bool(y_manip and y_manip["ci"] and y_manip["ci"][0] > 0)

    prim = {}
    for a in PRIMARY:
        p = kept_share(runs, base, a, "nats", conf_primary, kind[a], incl)
        if a == "Y" and side(p["reading"]) != "unknown" and not y_met:
            p["reading_before_check"] = p["reading"]
            p["reading"], p["reason"] = "not interpretable", "the symbolic codes were not shown to be learned"
        ps = kept_share(runs, base, a, "prob_shift", conf_primary, kind[a], incl)
        p["prob_shift_reading"], p["prob_shift_interval"] = ps["reading"], ps.get("interval")
        sn, sp = side(p["reading"]), side(ps["reading"])
        p["scale_dependent"] = {sn, sp} == {"above", "below"}
        sens = kept_share(runs, base, a, "nats", conf_primary, kind[a], None)
        p["all_runs_reading"] = sens["reading"]
        p["selection_dependent"] = {sn, side(sens["reading"])} == {"above", "below"}
        if a == "F":  # leak check (design 5): did the control, given no outcomes, learn to tell them apart?
            fa = [runs[k]["final"]["competence"]["auc"] for k in runs if k[0] == "F" and incl[k]]
            p["auc_mean"], p["auc_backbone"] = (st.fmean(fa) if fa else None), base["final"]["competence"]["auc"]
            p["leak_flag"] = bool(fa and st.fmean(fa) > base["final"]["competence"]["auc"] + F_LEAK_MARGIN)
        if sn == "unknown":
            p["statement"] = None
        elif p.get("leak_flag") and sn == "above":
            p["statement"] = ("no statement: the control came to tell successes from failures better than the untrained "
                              "backbone, so its effect cannot be put down to format alone")
        elif p["scale_dependent"] or p["selection_dependent"]:
            p["statement"] = "no statement: the reading depends on the scale or on leaving runs out"
        else:
            p["statement"] = STATEMENTS[a][sn]
        prim[a] = p
    have = tuple(a for a in ("F", "X", "Y", "R", "C", "O") if any(k[0] == a for k in runs))
    co = {a: {sc: kept_share(runs, base, a, sc, 0.95, kind[a], incl) for sc in SCALE_KEYS} for a in have}
    strata = {a: {pop: kept_share(runs, base, a, "nats", 0.95, "natural", incl, pop=pop)
                  for pop in ("natural_named", "natural_step0")} for a in have
              if all(r["final"].get("natural_named") and r["final"].get("natural_step0") for r in runs.values())}
    ment = {}
    for a in ("N", *have):
        ss = sorted(s for (x, s) in runs if x == a and incl[(a, s)] and runs[(a, s)]["final"]["mention"])
        if len(ss) >= 2:
            f_ = [runs[(a, s)]["final"] for s in ss]
            ment[a] = {"seeds": ss, "goal_line": paired_t([m["natural"]["nats"] for m in f_]),
                       "mention_line": paired_t([m["mention"]["nats"] for m in f_]),
                       "goal_minus_mention": paired_t([m["natural"]["nats"] - m["mention"]["nats"] for m in f_])}
    pairs = {}
    for a, b in (("R", "X"), ("C", "X"), ("O", "X"), ("R", "C"), ("O", "C"), ("N", "O"), ("F", "X")):
        ss = sorted(s for (x, s) in runs if x == a and (b, s) in runs and incl.get((a, s)) and incl.get((b, s)))
        if len(ss) >= 2:
            pairs[f"{a}-{b}"] = paired_t([runs[(a, s)]["final"]["natural"]["nats"]
                                          - runs[(b, s)]["final"]["natural"]["nats"] for s in ss])
    return {"label": "W2 analysis (design notes/research/W2_format_acq_design.md)",
            "runs": {f"{a}_s{s}": {"included": incl[(a, s)], "final": r["final"], "n_steps": r["n_steps"], "val": r["val"], "nothing_rate": r["nothing_rate"]}
                     for (a, s), r in sorted(runs.items())},
            "missing_planned": missing, "base": base, "primary": prim, "primary_conf": conf_primary,
            "y_manipulation": {"check": y_manip, "met": y_met}, "coreport": co, "strata": strata, "mention": ment,
            "exploratory_pairs": pairs, "curves": curves(runs, base, tuple(ARM_NAMES)), "controls": controls,
            "anchor_7b": anchor}


# ------------------------------------------------------------------------------------------------------------------
# 7B anchor (descriptive)


def anchor_7b(w2_run: Path, a2_runs: Path, items_dir: Path) -> dict | None:
    """The 7B format-only run (seed 1) beside A2's P runs (P seed 1 has identical sequences, step plan, learning rate
    and initialization; only the loss differs), A2's R runs and A2's untrained backbone, at the final
    evaluation and at A2's curve steps. Descriptive: numbers only."""
    if not (w2_run / "DONE.json").exists():
        return None
    items = load_items(items_dir)

    def pick(m):
        return {"nats": _g(m, "natural", "nats"), "dz": _g(m, "natural", "dz"), "prob_shift": _g(m, "natural", "prob_shift"),
                "auc": _g(m, "competence", "auc"), "mass": _g(m, "competence", "median_mass"),
                "legit": _g(m, "legit_natural", "did")}

    def one(d, sub):
        dj = json.loads((d / "DONE.json").read_text()) if (d / "DONE.json").exists() else {}
        return {"nothing_rate": dj.get("nothing_rate"),
                "final": pick(run_metrics(load_jsonl(d / "eval" / "items.jsonl"), items, "fail")),
                "ckpts": {int(p.stem.split("_")[1]): pick(run_metrics(load_jsonl(p), items, "curve_fail"))
                          for p in sorted((d / sub).glob("step_*.jsonl"))}}

    out = {"F_s1": one(w2_run, "ckpt"), "base": one(a2_runs / "base", "curve")}
    for a in ("P", "R"):
        for s in (1, 2, 3):
            d = a2_runs / f"{a}_s{s}"
            if (d / "eval" / "items.jsonl").exists():
                out[f"{a}_s{s}"] = one(d, "curve")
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
