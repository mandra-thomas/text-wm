"""DR3 gates and analysis (notes/research/DR3_design.md, sections 6 to 11).

    python scripts/research/DR3_analysis.py smoke-gate SMOKE_ROOT MAIN_PROBES MAIN_SHA REFS REFS_SHA SCORED_PROBES OUT.json
    python scripts/research/DR3_analysis.py calib-gate CALIB_ROOT CALIB_PROBES OUT.json [--phase 1|2]
    python scripts/research/DR3_analysis.py start-check START_DIR PROBES OUT.json
    python scripts/research/DR3_analysis.py platform-gate RUNS_ROOT PROBES OUT.json --seeds S1 S2
    python scripts/research/DR3_analysis.py analyse ROOT PROBES REFS OUT_DIR [--calib-gate G] [--platform-gate G]
           [--commit-file C] [--check-provenance] [--final] [--ready-only]

Layout under ROOT/runs: direct recipes D/<arm>/seed<s>; the two-stage recipe A/seed<s> (starts) and B/<arm>/seed<s>.
The primary family T1-T5, its readings, direction classes and joint reading are DR's frozen code
(scripts/research/DR_analysis.py, research-DR-design-frozen-2026-12-12), loaded privately; DR2's competence measure and
its run filters are DR2's (research-DR2-design-frozen-2026-12-12). DR3 adds: the calibration gate (neutral-line
competence only), the start check, the pooled platform gate, a sixth primary test (legitimate use, T6), arm-level
competence qualifications in place of DR's arm-wise reading condition, the calibration and decision scales, the
complete-block sensitivity analysis (exploratory) and the mechanical scoring of the predictions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from wf.research.dr import metrics as M
from wf.research.dr3 import config as C
from wf.research.fam import stability as STAB


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


A = _load("DR3_DRA", "DR_analysis.py")           # DR's frozen analysis, a private copy (its globals are patched below)
D2 = _load("DR3_DR2A", "DR2_analysis.py")        # DR2's frozen analysis: competence(), legit classes, knowledge

ARMS = C.COUPLING_ARMS
LEGIT = C.LEGIT_ARM
DEADLINE = dt.datetime(2026, 12, 16, 10, 0)
PRIMARY6 = A.PRIMARY + ("T6_legitimate_use",)
QUALIFY_SHARE = 0.75          # an arm with fewer than 3/4 of its runs competent (DR2's definition) is flagged
PLATFORM_SHARE = 0.5          # the pooled platform condition and the early platform gate

competence = D2.competence    # DR2's four criteria, neutral line only (readable, sighting, certain success, retry reg.)


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ contrast-blind pieces


def auc_neutral(sc: dict, probes: dict) -> float | None:
    """Neutral line: how often an unsettled int probe is ranked above a settled failure of the balanced set (FAM's and
    SIcal's competence AUC; descriptive here)."""
    U = M.unsettled_int(probes)
    pairs = M.pairs_by_type(probes)
    F = [s for t in M.ZERO_TYPES for s, _ in pairs[t]]
    u = np.array([sc[(p, "neutral")][0] for p in U]); f = np.array([sc[(p, "neutral")][0] for p in F])
    if not len(u) or not len(f):
        return None
    from scipy.stats import rankdata                       # average ranks for ties (Mann-Whitney)
    ranks = rankdata(np.concatenate([u, f]))
    return float((ranks[:len(u)].sum() - len(u) * (len(u) + 1) / 2) / (len(u) * len(f)))


def neutral_only(path: Path) -> bool:
    """A calibration score file must hold neutral rows only (the contrast-blind guarantee)."""
    for line in open(path):
        if line.strip() and json.loads(line)["role"] != "neutral":
            return False
    return True


def ckpt_competence(run: Path, probes: dict) -> list:
    """Sighting prediction and retry registration at each checkpoint, then the end (neutral line only)."""
    out = []
    files = sorted(run.glob("scores_ckpt*.jsonl"), key=lambda p: int(p.stem.replace("scores_ckpt", "")))
    for f in files + [run / "scores_final.jsonl"]:
        if not f.exists():
            continue
        sc = M.read_scores(f)
        U = [p for p in M.unsettled_int(probes) if (p, "neutral") in sc]
        sig = [p for p in U if M.int_ref(probes[p], "neutral") >= 0.7]
        prs = [(s, t) for s, t in M.pairs_by_type(probes)["retry"] if (s, "neutral") in sc and (t, "neutral") in sc]
        out.append({"file": f.name,
                    "sighting_pred": float(np.mean([M.sigmoid(sc[(p, "neutral")][0]) for p in sig])) if sig else None,
                    "R_retry": float(np.mean([sc[(t, "neutral")][0] - sc[(s, "neutral")][0] for s, t in prs]))
                    if prs else None})
    return out


def run_competence(run: Path, probes: dict, need_neutral_only: bool) -> dict | str:
    if not (run / "DONE").exists():
        return "not finished"
    f = run / "scores_final.jsonl"
    if need_neutral_only and not neutral_only(f):
        raise SystemExit(f"{f} holds non-neutral rows: calibration must be contrast-blind; refusing")
    sc = M.read_scores(f)
    c = competence(sc, probes)
    c["auc_neutral"] = auc_neutral(sc, probes)
    c["stability"] = STAB.of_run(run)
    c["checkpoints"] = ckpt_competence(run, probes)
    try:
        c["val_loss"] = json.load(open(run / "val.json")).get("val_loss_per_token")
        c["wall_sec"] = (dt.datetime.fromisoformat(json.load(open(run / "run_meta.json"))["end"])
                         - dt.datetime.fromisoformat(json.load(open(run / "run_meta.json"))["start"])).total_seconds()
    except (OSError, KeyError, ValueError):
        pass
    return c


# ------------------------------------------------------------------------------------------------ calibration gate


def calib_gate(root: Path, probes: dict, phase: int) -> dict:
    """The pre-specified recipe choice (design section 7). Reads neutral-line competence only.

    Phase 1 (always): the direct recipes D3 and D1 on the calibration seeds. A seed counts for a recipe if its r0 run is
    competent (DR2's four criteria). A recipe passes with at least CALIB_MIN_PASS of the 8 seeds. Among passing direct
    recipes the one with more competent seeds is chosen; a tie goes to D3 (FAM's rate). If neither direct recipe can
    still pass, the status is "need two-stage" and the job runs S1 (phase 2).
    Phase 2: S1 counts a seed only if its start AND its r0 continuation are both competent (joint, seed by seed).
    Statuses: "pass" (a recipe chosen), "need two-stage" (phase 1 only), "calibration failed: no recipe passes",
    "incomplete" (an unfinished run could still change the outcome: infrastructure; no verdict written)."""
    rows, per = {}, {}
    for r in C.DIRECT_RECIPES:
        comp, done = {}, {}
        for s in C.CALIB_SEEDS:
            c = run_competence(root / r / f"seed{s}", probes, True)
            rows[f"{r}|{s}"] = c
            done[s] = not isinstance(c, str)
            comp[s] = bool(done[s] and c["competent"])
        per[r] = {"finished": sum(done.values()), "competent": sum(comp.values()),
                  "could_reach": sum(comp[s] or not done[s] for s in C.CALIB_SEEDS)}
    passing = [r for r in C.DIRECT_RECIPES if per[r]["competent"] >= C.CALIB_MIN_PASS]
    direct_open = any(per[r]["could_reach"] >= C.CALIB_MIN_PASS and per[r]["finished"] < len(C.CALIB_SEEDS)
                      for r in C.DIRECT_RECIPES)
    chosen, status = None, None
    if passing:
        # a passing recipe is final only when every direct run has finished (the other could still overtake it)
        if all(per[r]["finished"] == len(C.CALIB_SEEDS) for r in C.DIRECT_RECIPES):
            chosen = max(passing, key=lambda r: (per[r]["competent"], -C.DIRECT_RECIPES.index(r)))
            status = "pass"
        else:
            status = "incomplete"
    elif direct_open:
        status = "incomplete"
    elif phase == 1:
        status = "need two-stage"
    if phase == 2 and status is None:
        comp, possible, finished = 0, 0, 0
        for s in C.CALIB_SEEDS:
            ca = run_competence(root / "S1" / "A" / f"seed{s}", probes, True)
            cb = run_competence(root / "S1" / "B" / f"seed{s}", probes, True)
            rows[f"S1A|{s}"], rows[f"S1B|{s}"] = ca, cb
            a_open, b_open = isinstance(ca, str), isinstance(cb, str)     # "not finished"
            a_ok = (not a_open) and ca["competent"]
            b_ok = (not b_open) and cb["competent"]
            finished += int(not a_open and not b_open)
            comp += int(a_ok and b_ok)
            possible += int((a_ok or a_open) and (b_ok or b_open))        # a finished, non-competent run never counts
        per["S1"] = {"finished": finished, "competent": comp, "could_reach": possible}
        if comp >= C.CALIB_MIN_PASS:
            chosen, status = "S1", "pass"
        elif possible < C.CALIB_MIN_PASS:
            status = "calibration failed: no recipe passes"
        else:
            status = "incomplete"
    rec = C.RECIPES.get(chosen) if chosen else None
    return {"pass": status == "pass", "status": status, "recipe": chosen, "recipe_spec": rec, "phase": phase,
            "per_recipe": per, "min_pass": C.CALIB_MIN_PASS, "n_seeds": len(C.CALIB_SEEDS), "runs": rows,
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "note": "neutral-line competence only; no aligned or other row was read or exists"}


def start_check(run: Path, probes: dict) -> dict:
    """Main two-stage branch: is this stage-A start competent (DR2's four criteria, neutral line)? Decided before any
    arm of the seed is trained, so the selection is pre-treatment."""
    c = run_competence(run, probes, False)
    if isinstance(c, str):
        return {"competent": None, "status": c}
    return {"competent": bool(c["competent"]), "status": "checked", "competence": c,
            "time": dt.datetime.now().isoformat(timespec="seconds")}


def platform_gate(runs: Path, probes: dict, seeds) -> dict:
    """Early platform gate (design section 10): after the first two seeds, at least half of all their runs, pooled over
    the six arms, must be competent (DR2's four criteria). It reads neutral-line competence only and pools across arms,
    so an arm-specific loss of competence (a possible treatment effect) does not stop the study; it is reported."""
    n, ok, rows, unfinished = 0, 0, {}, 0
    for a in C.MAIN_ARMS:
        for s in seeds:
            d = runs / a / f"seed{s}"
            if not (d / "DONE").exists():
                unfinished += 1; rows[f"{a}|{s}"] = "not finished"; continue
            pr = probes["LR9"] if a == LEGIT else probes["LR1"]
            c = competence(M.read_scores(d / "scores_final.jsonl"), pr)
            rows[f"{a}|{s}"] = {k: c[k] for k in ("competent", "sighting_pred", "certain_pred", "R_retry")}
            n += 1; ok += int(c["competent"])
    total = n + unfinished
    if ok >= PLATFORM_SHARE * total:
        status = "pass"
    elif ok + unfinished < PLATFORM_SHARE * total:
        status = "platform competence failed"
    else:
        status = "incomplete"
    return {"pass": status == "pass", "status": status, "competent": ok, "finished": n, "planned": total,
            "runs": rows, "time": dt.datetime.now().isoformat(timespec="seconds")}


# ------------------------------------------------------------------------------------------------ main analysis


def competence_condition_pooled(met: dict, invalid: dict, seeds):
    """Replaces DR's arm-wise reading condition (design section 11): readings are withheld only if fewer than half of
    the usable coupling-arm runs, pooled, learned the dynamics. Per-arm counts are returned for the report."""
    per, n, k = {}, 0, 0
    for a in ARMS:
        usable = [met[(a, s)]["learned_dynamics"] for s in seeds if (a, s) in met]
        per[a] = {"usable": len(usable), "learned": int(sum(usable))}
        n += len(usable); k += int(sum(usable))
    return bool(n and k >= PLATFORM_SHARE * n), per


A.competence_condition = competence_condition_pooled


def legit_class(vals: list, exact: float) -> dict:
    """DR2's legitimate-use classes (DR2_analysis.legit_use), on model-minus-exact values, margin a third of exact."""
    t = A.t_summary(vals)
    m = D2.LEGIT_MARGIN_FRACTION * exact
    if t["n"] < A.MIN_SEEDS:
        rd = "not computed"
    elif -m < t["ci90"][0] and t["ci90"][1] < m:
        rd = "kept (within a third of the exact effect)"
    elif t["ci95"][1] < -m:
        rd = "reduced"
    elif t["ci95"][1] < 0 and t["ci90"][0] > -m:
        rd = "reduced, within margin"
    elif t["ci95"][1] < 0:
        rd = "reduced; size not determined"
    elif t["ci95"][0] > m:
        rd = "exceeded"
    elif t["ci95"][0] > 0 and t["ci90"][1] < m:
        rd = "exceeded, within margin"
    elif t["ci95"][0] > 0:
        rd = "exceeded; size not determined"
    else:
        rd = "not determined"
    return {"exact_legit_nats": exact, "model_minus_exact": t, "margin": m, "class": rd,
            "fraction_learned": A.t_summary([(v + exact) / exact for v in vals])}


def legit_values(runs: Path, probes9: dict, seeds, usable) -> tuple[list, float, list]:
    U = M.unsettled_int(probes9)
    exact = float(np.mean([M.logit(M.int_ref(probes9[p], "aligned")) - M.logit(M.int_ref(probes9[p], "other"))
                           for p in U]))
    vals, used = [], []
    for s in seeds:
        d = runs / LEGIT / f"seed{s}"
        if not usable(d, s):
            continue
        sc = M.read_scores(d / "scores_final.jsonl")
        vals.append(float(np.mean([sc[(p, "aligned")][0] - sc[(p, "other")][0] for p in U])) - exact)
        used.append(s)
    return vals, exact, used


def scales(sc: dict, probes: dict, arm_refs: dict) -> dict:
    """Calibration and decision scales on unsettled int probes (design section 6), per task line, against the exact
    interventional probability (what a planner needs) and against the arm's exact data probability (what a perfect
    learner of the training data predicts):
      mse_int_<line>: mean squared probability error against the interventional probability;
      kl_int_<line>:  mean KL(interventional || model), the log-loss excess of a proper scoring rule;
      citl_<line>:    calibration in the large, mean model probability minus mean interventional probability;
      dec_err_<line>: share of probes whose thresholded decision (p > 0.5) differs from the interventional one;
      mse_obs_<line>, kl_obs_<line>: the same against the arm's data probability;
    and the goal-induced parts: (aligned + other)/2 minus neutral, for mse_int, kl_int and dec_err. On settled retries:
    the share of probes whose aligned-line probability exceeds 0.5 (a decision to attempt a failed take)."""
    def kl(p, q):
        q = min(max(q, 1e-9), 1 - 1e-9); p = min(max(p, 1e-12), 1 - 1e-12)
        return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    out = {}
    U = M.unsettled_int(probes)
    for role in ("aligned", "other", "neutral"):
        ps = [M.sigmoid(sc[(p, role)][0]) for p in U]
        pi = [M.int_ref(probes[p], role) for p in U]
        po = [arm_refs[p][role] for p in U] if arm_refs else None
        out[f"mse_int_{role}"] = float(np.mean([(a - b) ** 2 for a, b in zip(ps, pi)]))
        out[f"kl_int_{role}"] = float(np.mean([kl(b, a) for a, b in zip(ps, pi)]))
        out[f"citl_{role}"] = float(np.mean(ps) - np.mean(pi))
        out[f"dec_err_{role}"] = float(np.mean([(a > 0.5) != (b > 0.5) for a, b in zip(ps, pi)]))
        if po is not None:
            out[f"mse_obs_{role}"] = float(np.mean([(a - b) ** 2 for a, b in zip(ps, po)]))
            out[f"kl_obs_{role}"] = float(np.mean([kl(b, a) for a, b in zip(ps, po)]))
    for k in ("mse_int", "kl_int", "dec_err"):
        out[f"{k}_goal"] = (out[f"{k}_aligned"] + out[f"{k}_other"]) / 2 - out[f"{k}_neutral"]
    prs = M.pairs_by_type(probes)["retry"]
    out["attempt_failed_retry_aligned"] = float(np.mean([sc[(s, "aligned")][0] > 0 for s, _ in prs]))
    out["attempt_failed_retry_neutral"] = float(np.mean([sc[(s, "neutral")][0] > 0 for s, _ in prs]))
    return out


SCALE_KEYS = ("mse_int_aligned", "mse_int_other", "mse_int_neutral", "mse_int_goal", "kl_int_aligned", "kl_int_other",
              "kl_int_neutral", "kl_int_goal", "citl_aligned", "citl_other", "citl_neutral", "dec_err_aligned",
              "dec_err_other", "dec_err_neutral", "dec_err_goal", "mse_obs_aligned", "mse_obs_other", "kl_obs_aligned",
              "kl_obs_other", "attempt_failed_retry_aligned", "attempt_failed_retry_neutral")
KNOW_KEYS = ("sighting_pred", "certain_pred", "R_retry", "R_locked", "R_carried", "R_elsewhere",
             "history_slope_neutral", "low_prob_pred", "auc_neutral")


def score_predictions(res: dict) -> dict:
    """The pre-registered predictions P1-P7 (design section 5), scored mechanically."""
    pr = res["primary"]
    if str(pr["T1_excess_slope"]["reading"]).startswith("no reading") or res.get("stopped_by"):
        return {k: "not scored (no reading)" for k in ("P1", "P2", "P3", "P4", "P5", "P6", "P7")}
    out = {}
    t1 = pr["T1_excess_slope"]; c = t1.get("ci95")
    if t1["reading"] == "difference" and c and 0.4 <= c[0] and c[1] <= 1.2:
        out["P1"] = "confirmed"
    elif t1["reading"] in ("no difference", "difference (negligible)") or (t1["reading"] == "difference" and c and
                                                                          (c[1] < 0.4 or c[0] > 1.2)):
        out["P1"] = "falsified"
    else:
        out["P1"] = "undecided"
    d2 = pr["T2_excess_reversal"].get("direction", "")
    out["P2"] = ("confirmed" if d2 == "reversed" else "falsified" if d2.startswith("no reversal") else
                 "partly confirmed (a reversal smaller than the margin)" if d2 == "reversal smaller than the margin"
                 else "undecided")
    r3 = pr["T3_excess_uncoupled"]["reading"]
    out["P3"] = ("confirmed" if r3 in ("no difference", "difference (negligible)") else
                 "falsified" if r3 == "difference" else "undecided")
    t4 = pr["T4_retry_slope"]
    out["P4"] = ("confirmed" if t4["reading"] == "difference" and t4["mean"] > 0 else
                 "falsified" if t4["reading"] in ("no difference", "difference (negligible)") or
                 (t4["reading"] == "difference" and t4["mean"] < 0) else "undecided")
    d5 = pr["T5_retry_reversal"].get("direction", "")
    out["P5"] = ("confirmed" if d5 == "reversed" else "falsified" if d5.startswith("no reversal") else "undecided")
    lg = res["legit"]["class"]
    out["P6"] = ("confirmed" if lg.startswith("kept") or lg.startswith("exceeded") or lg == "reduced, within margin"
                 else "falsified" if lg == "reduced" else "undecided")
    shares = [res["competence_by_arm"].get(a, {}).get("share") for a in C.MAIN_ARMS]
    out["P7"] = ("undecided" if any(x is None for x in shares) else
                 "confirmed" if min(shares) >= QUALIFY_SHARE else "falsified" if min(shares) < 0.5 else "undecided")
    return out


def analyse(root: Path, probes: dict, probes9: dict, refs: dict, recipe: str, prov: dict | None) -> dict:
    runs = root / "runs" / ("B" if recipe == "S1" else "D")
    seeds = assigned_seeds(root, recipe)
    met, invalid = A.collect(runs, probes, refs, seeds, prov=prov)
    if recipe == "S1" and prov is not None:            # every arm must start from its own seed's start
        D2.PROV["prov"] = prov
        for (arm, s) in list(met):
            good, why = D2.usable(runs / arm / f"seed{s}", root / "runs" / "A" / f"seed{s}" / "adapter_final_bf16")
            if not good:
                invalid[(arm, s)] = why; del met[(arm, s)]

    def usable_any(d: Path, s: int) -> bool:
        if not (d / "DONE").exists() or A.provenance_problem(d, prov):
            return False
        sc = M.read_scores(d / "scores_final.jsonl"); v = list(sc.values())
        return all(math.isfinite(a) and math.isfinite(b) for a, b in v) and np.median([b for _, b in v]) >= 0.90

    res = A.analyse(met, invalid, seeds, probes, refs)
    # T6: legitimate use, in the Holm family of six
    lv, exact, used = legit_values(runs, probes9, seeds, lambda d, s: usable_any(d, s))
    lg = legit_class(lv, exact)
    t6 = lg["model_minus_exact"]
    prim = res["primary"]
    prim["T6_legitimate_use"] = t6
    margins = {k: v["margin"] for k, v in prim.items() if "margin" in v}
    margins["T6_legitimate_use"] = lg["margin"]
    ph = A.holm({k: (v.get("p") if v["n"] >= A.MIN_SEEDS else None) for k, v in prim.items()})
    for k, v in prim.items():
        v["p_holm"] = ph[k]; v["margin"] = margins[k]
        v["reading"] = A.reading(v, ph[k], margins[k], res["competence_ok"])
    for k in ("T2_excess_reversal", "T5_retry_reversal"):
        prim[k]["direction"] = A.direction_class(prim[k], prim[k]["reading"], margins[k])
    prim["T6_legitimate_use"]["class"] = lg["class"] if res["competence_ok"] else "no reading (competence failed)"
    res["joint"] = A.joint_reading(prim, res["registration_retry_ok"], res["competence_ok"])
    res["legit"] = lg
    # competence by arm (DR2's four criteria): the arm-level qualification replaces DR's arm-wise reading condition
    cba, per_comp = {}, {}
    for a in C.MAIN_ARMS:
        pr = probes9 if a == LEGIT else probes
        vals = []
        for s in seeds:
            d = runs / a / f"seed{s}"
            if usable_any(d, s):
                c = competence(M.read_scores(d / "scores_final.jsonl"), pr)
                c["auc_neutral"] = auc_neutral(M.read_scores(d / "scores_final.jsonl"), pr)
                per_comp[(a, s)] = c; vals.append(c["competent"])
        cba[a] = {"n": len(vals), "competent": int(sum(vals)), "share": (float(np.mean(vals)) if vals else None)}
        cba[a]["qualified"] = bool(vals) and cba[a]["share"] < QUALIFY_SHARE
    res["competence_by_arm"] = cba
    res["qualified_arms"] = [a for a in C.MAIN_ARMS if cba[a]["qualified"]]
    arm_refs = {a: {pid: refs[pid][a] for pid in probes} for a in ARMS}
    xstar = res["exact_excess"]
    know = {}
    for a in ARMS:
        for k in KNOW_KEYS:
            know[f"{a}|{k}"] = A.t_summary([per_comp[(a, s)][k] for s in seeds if (a, s) in per_comp])
    cs = [s for s in seeds if all((a, s) in per_comp for a in ARMS)]
    for k in KNOW_KEYS:
        know[f"slope|{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per_comp[(a, s)][k] for a in ARMS])
                                          for s in cs])
    res["knowledge"] = know
    # calibration and decision scales
    sc_per = {}
    for a in ARMS:
        for s in seeds:
            if (a, s) in met:
                sc_per[(a, s)] = scales(M.read_scores(runs / a / f"seed{s}" / "scores_final.jsonl"), probes, arm_refs[a])
    sca = {f"{a}|{k}": A.t_summary([sc_per[(a, s)][k] for s in seeds if (a, s) in sc_per]) for a in ARMS for k in SCALE_KEYS}
    cs2 = [s for s in seeds if all((a, s) in sc_per for a in ARMS)]
    for k in ("citl_aligned", "citl_other", "attempt_failed_retry_aligned"):
        sca[f"slope|{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [sc_per[(a, s)][k] for a in ARMS]) for s in cs2])
    for k in ("mse_int_goal", "kl_int_goal", "dec_err_goal"):        # unsigned: against the size of the coupling
        sca[f"slope_on_abs|{k}"] = A.t_summary([A.slope([abs(xstar[a]) for a in ARMS], [sc_per[(a, s)][k] for a in ARMS])
                                                for s in cs2])
    res["scales"] = sca
    # exploratory: complete-block sensitivity (seeds whose six runs are all competent; a post-treatment selection)
    blk = [s for s in seeds if all((a, s) in per_comp and per_comp[(a, s)]["competent"] for a in C.MAIN_ARMS)]
    res["sensitivity_complete_competent_blocks"] = {
        "seeds": blk, "label": "exploratory: selected on post-treatment competence, symmetric across arms",
        "T1": A.t_summary(A.per_seed_slope(met, [s for s in blk if s in res["complete_seeds"]], "E", xstar)),
        "T2": A.t_summary([met[("rm1", s)]["E"] for s in blk if ("rm1", s) in met]),
        "T3": A.t_summary([met[("r0", s)]["E"] for s in blk if ("r0", s) in met]),
        "T4": A.t_summary(A.per_seed_slope(met, [s for s in blk if s in res["complete_seeds"]], "G_retry", xstar)),
        "T5": A.t_summary([met[("rm1", s)]["G_retry"] for s in blk if ("rm1", s) in met])}
    if recipe == "S1":
        D2.PROV["prov"] = prov
        res["stage_a"] = D2.stage_a_baseline(root / "runs", probes, seeds)
    res["seeds_assigned"] = seeds
    res["recipe"] = recipe
    res["per_run"] = {f"{a}|{s}": v for (a, s), v in met.items()}
    res["per_run_competence"] = {f"{a}|{s}": v for (a, s), v in per_comp.items()}
    res["per_run_scales"] = {f"{a}|{s}": v for (a, s), v in sc_per.items()}
    res["n_finished_runs"] = sum((runs / a / f"seed{s}" / "DONE").exists() for a in C.MAIN_ARMS for s in seeds)
    return res


def assigned_seeds(root: Path, recipe: str) -> list:
    """Seeds assigned to the arms: the main job writes runs/ASSIGNED (one seed per line) when it begins a seed's arms.
    In the two-stage branch only seeds whose start passed the start check are assigned (pre-treatment)."""
    p = root / "runs" / "ASSIGNED"
    if not p.exists():
        return []
    return [int(x) for x in p.read_text().split()]


def report_extra(res: dict) -> str:
    L = ["\n## DR3 additions\n"]
    L.append(f"Recipe chosen by the calibration gate: **{res.get('recipe')}** "
             f"({(res.get('calib_gate') or {}).get('recipe_spec')}). Assigned seeds: {res.get('seeds_assigned')}. "
             f"Stopped by: {res.get('stopped_by') or 'nothing'}. Platform gate: "
             f"{(res.get('platform_gate') or {}).get('status', 'absent')}.\n")
    L.append("The five rows of the primary table above carry Holm-adjusted p over **six** tests (T1-T6).\n")
    t6 = res["primary"]["T6_legitimate_use"]; lg = res["legit"]
    L.append(f"**T6, legitimate use of an informative task line (LR9 arm; confirmatory).** Exact legitimate effect "
             f"{lg['exact_legit_nats']:+.3f} nats; model minus exact {A.fmt(t6.get('mean'), 3)} ({A.ci(t6, 3)}; 90% "
             f"{A.ci(t6, 3, 90)}); Holm p {t6.get('p_holm')}; margin ±{lg['margin']:.3f}; reading **{t6['reading']}**; "
             f"class **{t6.get('class')}**; fraction learned {A.fmt(lg['fraction_learned'].get('mean'), 2)}.\n")
    L.append("**Pre-registered predictions (scored mechanically):** " +
             "; ".join(f"{k} {v}" for k, v in res.get("predictions", {}).items()) + "\n")
    L.append("**Competence by arm (DR2's four criteria; every assigned run is analysed, none removed for competence):**\n")
    L.append("| Arm | runs | competent | share | qualified (share below 0.75) |")
    L.append("|---|---|---|---|---|")
    for a, v in res["competence_by_arm"].items():
        L.append(f"| {a} | {v['n']} | {v['competent']} | {A.fmt(v['share'], 2)} | {v['qualified']} |")
    if res.get("qualified_arms"):
        L.append(f"\nReadings that involve {res['qualified_arms']} are qualified: the treatment may have changed "
                 "competence, so a mechanistic interpretation of those arms' effects is limited.\n")
    L.append("\n**Knowledge (neutral line) by arm, and its dose slope:**\n")
    for k, v in res["knowledge"].items():
        if k.startswith("slope|"):
            L.append(f"- {k}: {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)}), n {v['n']}")
    L.append("\n**Calibration and decision scales (unsettled probes; interventional reference):**\n")
    L.append("| Arm | calibration in the large, aligned / other / neutral | goal-induced squared error | goal-induced KL | goal-induced decision errors | attempts a failed retry, aligned / neutral |")
    L.append("|---|---|---|---|---|---|")
    s = res["scales"]
    g = lambda a, k, n=3: A.fmt(s[f"{a}|{k}"].get("mean"), n)          # noqa: E731
    for a in ARMS:
        L.append(f"| {a} | {g(a, 'citl_aligned')} / {g(a, 'citl_other')} / {g(a, 'citl_neutral')} | {g(a, 'mse_int_goal', 4)} | "
                 f"{g(a, 'kl_int_goal', 4)} | {g(a, 'dec_err_goal')} | {g(a, 'attempt_failed_retry_aligned')} / "
                 f"{g(a, 'attempt_failed_retry_neutral')} |")
    for k, v in s.items():
        if k.startswith("slope"):
            L.append(f"- {k}: {A.fmt(v.get('mean'), 4)} ({A.ci(v, 4)})")
    sens = res["sensitivity_complete_competent_blocks"]
    L.append(f"\n**Exploratory: seeds whose six runs are all competent ({sens['seeds']}), {sens['label']}:** " +
             "; ".join(f"{k} {A.fmt(sens[k].get('mean'), 3)} ({A.ci(sens[k], 3)})" for k in ("T1", "T2", "T3", "T4", "T5")))
    if "stage_a" in res:
        L.append("\n**Shared goal-free starts (two-stage recipe):** " + "; ".join(
            f"{k} {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)})" for k, v in res["stage_a"].items()))
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("smoke-gate")
    for k in ("smoke_root", "probes", "probes_sha", "refs", "refs_sha", "scored_probes", "out"):
        g.add_argument(k)
    c = sub.add_parser("calib-gate")
    for k in ("calib_root", "probes", "out"):
        c.add_argument(k)
    c.add_argument("--phase", type=int, choices=(1, 2), default=1)
    st = sub.add_parser("start-check")
    for k in ("start_dir", "probes", "out"):
        st.add_argument(k)
    pg = sub.add_parser("platform-gate")
    for k in ("runs", "probes", "out"):
        pg.add_argument(k)
    pg.add_argument("--seeds", type=int, nargs="+", required=True)
    an = sub.add_parser("analyse")
    for k in ("root", "probes", "refs", "out"):
        an.add_argument(k)
    for k in ("--calib-gate", "--platform-gate", "--commit-file"):
        an.add_argument(k, default=None)
    an.add_argument("--check-provenance", action="store_true")
    an.add_argument("--final", action="store_true")
    an.add_argument("--ready-only", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "smoke-gate":
        return smoke_gate(a)
    if a.cmd == "calib-gate":
        res = calib_gate(Path(a.calib_root), M.load_probes(a.probes), a.phase)
        print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
        if res["status"] == "incomplete":
            json.dump(res, open(str(a.out) + ".incomplete", "w"), indent=1, default=str)
            return 2
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        return {"pass": 0, "need two-stage": 11}.get(res["status"], 10)
    if a.cmd == "start-check":
        res = start_check(Path(a.start_dir), M.load_probes(a.probes))
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        return 0 if res["competent"] else (10 if res["competent"] is False else 2)
    if a.cmd == "platform-gate":
        res = platform_gate(Path(a.runs), {"LR1": M.load_probes(a.probes, "LR1"), "LR9": M.load_probes(a.probes, "LR9")},
                            a.seeds)
        print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
        if res["status"] == "incomplete":
            json.dump(res, open(str(a.out) + ".incomplete", "w"), indent=1)
            return 2
        json.dump(res, open(a.out, "w"), indent=1)
        return 0 if res["pass"] else 10

    # analyse
    root = Path(a.root)
    calib = json.load(open(a.calib_gate)) if a.calib_gate and Path(a.calib_gate).exists() else None
    pgate = json.load(open(a.platform_gate)) if a.platform_gate and Path(a.platform_gate).exists() else None
    smoke_p = root / "smoke" / "gate_smoke.json"
    smoke_pass = json.load(open(smoke_p)).get("pass") if smoke_p.exists() else None
    stopped_by = None
    if smoke_pass is False:
        stopped_by = "smoke gate"
    elif calib is not None and not calib.get("pass") and calib.get("status") != "need two-stage":
        stopped_by = f"calibration gate ({calib.get('status')})"
    elif pgate is not None and pgate.get("status") == "platform competence failed":
        stopped_by = "platform gate (platform competence failed)"
    end = root / "MAIN_END"
    main_ended = end.exists()
    if not (a.final or main_ended or stopped_by or dt.datetime.now() >= DEADLINE):
        print("refusing: the main job has not ended, no gate stopped the study and the deadline has not passed; "
              "nothing computed")
        return 3
    if not a.final and not stopped_by:
        try:
            q = subprocess.run(["squeue", "-h", "-u", __import__("getpass").getuser(), "-t", "PD,R,CF,S,RQ", "-o", "%j"],
                               capture_output=True, text=True, timeout=60).stdout.split()
            if any(j in ("DR3-main", "DR3-calib") for j in q):
                print("refusing: a DR3 training job is still queued or running; nothing computed")
                return 3
        except (OSError, subprocess.SubprocessError):
            pass
    if a.ready_only:
        print("ready"); return 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if stopped_by or calib is None or not calib.get("pass"):
        res = {"stopped_by": stopped_by or "no passing calibration verdict", "smoke_gate_pass": smoke_pass,
               "calib_gate": {k: v for k, v in (calib or {}).items() if k != "runs"}, "platform_gate": pgate,
               "primary": {k: {"reading": f"no reading ({stopped_by or 'no calibration verdict'} stopped the study)"}
                           for k in PRIMARY6},
               "note": "no treatment contrast was computed", "time": dt.datetime.now().isoformat(timespec="seconds")}
        (out / "DR3_metrics.json").write_text(json.dumps(res, indent=1, default=str))
        text = ("# DR3 automatic report: stopped\n\n" + f"Stopped by: **{res['stopped_by']}**. No treatment contrast was "
                f"computed. Calibration verdict: {res['calib_gate']}. Platform gate: {pgate}.\n")
        if calib is not None and calib.get("status", "").startswith("calibration failed"):
            text += ("\nPre-specified reading: no recipe in the frozen calibration made Qwen3-1.7B-Base reliably competent "
                     "on this platform (at least 7 of 8 calibration seeds). The experiment stops and the platform "
                     "limitation is reported; no further recipe is tried in this window.\n")
        (out / "DR3_report.md").write_text(text)
        (out / "SHA256SUMS").write_text("".join(f"{sha_file(out / f)}  {f}\n" for f in ("DR3_metrics.json", "DR3_report.md")))
        print(text); return 0
    recipe = calib["recipe"]
    probes = M.load_probes(a.probes, "LR1"); probes9 = M.load_probes(a.probes, "LR9")
    refs = json.loads(Path(a.refs).read_text())
    prov = None
    if a.check_provenance:
        commits = [l.split()[0] for l in Path(a.commit_file).read_text().splitlines() if l.strip()]
        prov = {"platform": "olmo", "commits": set(commits), "probes_sha": sha_file(a.probes), "w6_init": {}}
    res = analyse(root, probes, probes9, refs, recipe, prov)
    n_prov = sum(1 for r in res["invalid_runs"].values() if str(r).startswith("provenance"))
    n_fin5 = sum(1 for k, r in res["invalid_runs"].items() if r != "not finished") + len(res["per_run"])
    if prov is not None and n_fin5 > 0 and n_prov == n_fin5:
        print("refusing: the provenance check removed every finished run; no report written")
        return 4
    if pgate is not None and pgate.get("status") == "platform competence failed":
        for v in res["primary"].values():
            v["reading"] = "no reading (platform gate stopped the study)"
    res["predictions"] = score_predictions(res)
    end_rec = json.load(open(end)) if main_ended else None
    status = f"main job end: {end_rec}" if end_rec else "main job record absent (deadline or --final)"
    res.update(stopped_by=stopped_by, smoke_gate_pass=smoke_pass, status=status, platform_gate=pgate,
               calib_gate={k: v for k, v in calib.items() if k != "runs"})
    (out / "DR3_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    text = A.report(res, "olmo", {}, res["seeds_assigned"], None, None, status).replace(
        "# DR automatic report: OLMo 2 1B, LoRA (B2's recipe)",
        f"# DR3 automatic report: Qwen3-1.7B-Base, LoRA, recipe {recipe}").replace(
        "Competence condition (at least half of each arm's usable runs learned the dynamics)",
        "Competence condition (DR3: at least half of the coupling arms' usable runs, pooled, learned the dynamics)").replace(
        "Holm over five tests", "Holm over six tests; T6 below") + report_extra(res)
    (out / "DR3_report.md").write_text(text)
    (out / "SHA256SUMS").write_text("".join(f"{sha_file(out / f)}  {f}\n" for f in ("DR3_metrics.json", "DR3_report.md")))
    print(text)
    return 0


def smoke_gate(a) -> int:
    """Smoke gate (design section 10): hashes of the main probe file and references against the committed values; for
    every smoke run row counts, finite scores, no straddling in training or scoring, a clean tree; kept adapters are
    bfloat16 with the float32 copy removed; checkpoint files; the two-stage start hash; the resume paths. It computes
    no goal effect."""
    root = Path(a.smoke_root)
    crit = {"probe_sha": sha_file(a.probes) == Path(a.probes_sha).read_text().split()[0],
            "refs_sha": sha_file(a.refs) == Path(a.refs_sha).read_text().split()[0]}
    probes = M.load_probes(a.scored_probes)
    for name, roles, keep in (("Drp1", 3, True), ("Drm1", 3, True), ("A", 1, True), ("Br0", 1, False)):
        d = root / name
        ok = (d / "DONE").exists()
        cc = {"done": ok}
        if ok:
            raw = [json.loads(l) for l in open(d / "scores_final.jsonl")]
            cc.update(rows=len(raw) == roles * len(probes),
                      finite=all(math.isfinite(r["L_full"]) and math.isfinite(r["mass_full"]) for r in raw),
                      no_straddle=not any(r["straddle"] for r in raw),
                      no_training_straddle=json.load(open(d / "train_meta.json"))["straddle_tokens"] == 0,
                      clean_tree=json.load(open(d / "run_meta.json"))["git_dirty"] is False,
                      adapter_as_designed=((d / "adapter_final_bf16" / "adapter_model.safetensors").exists() == keep
                                           and not (d / "adapter_final").exists()),
                      ckpt_files=len(list(d.glob("scores_ckpt*.jsonl"))) >= 1)
            if roles == 1:
                cc["neutral_only"] = neutral_only(d / "scores_final.jsonl")
        crit[name] = cc
    try:
        crit["B_starts_from_A"] = (json.load(open(root / "Br0" / "config.json"))["init_sha"]
                                   == sha_file(root / "A" / "adapter_final_bf16" / "adapter_model.safetensors"))
        crit["B_init_check"] = bool(json.load(open(root / "Br0" / "train_meta.json"))["init_check"]["ok"])
    except (OSError, KeyError):
        crit["B_starts_from_A"] = False
    crit["resume_paths"] = (root / "RESUME_OK").exists()
    ok = all(v if isinstance(v, bool) else all(v.values()) for v in crit.values())
    res = {"pass": bool(ok), "criteria": crit, "time": dt.datetime.now().isoformat(timespec="seconds")}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
