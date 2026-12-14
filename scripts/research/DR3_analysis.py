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
QUALIFY_SHARE = 0.75          # descriptive: a control arm below this share qualifies the readings that use it
PLATFORM_SHARE = 0.5          # the reading condition: at least half of r0's runs competent (DR2's four criteria)
PLATFORM_MIN = 3              # the early platform gate: at least 3 of the 4 r0 and r0_LR9 runs of the first two seeds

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
    if need_neutral_only:                         # every calibration score file, checkpoints included (review I8)
        for g in [f] + sorted(run.glob("scores_ckpt*.jsonl")):
            if not neutral_only(g):
                raise SystemExit(f"{g} holds non-neutral rows: calibration must be contrast-blind; refusing")
    sc = M.read_scores(f)
    c = competence(sc, probes)
    c["auc_neutral"] = auc_neutral(sc, probes)
    c["stability"] = STAB.of_run(run)
    c["checkpoints"] = ckpt_competence(run, probes)
    try:
        c["val_loss"] = json.load(open(run / "val.json")).get("val_loss_per_token")
        rm = json.load(open(run / "run_meta.json"))
        c["wall_sec"] = (dt.datetime.fromisoformat(rm["end"]) - dt.datetime.fromisoformat(rm["start"])).total_seconds()
    except (OSError, KeyError, ValueError):
        pass
    return c


# ------------------------------------------------------------------------------------------------ calibration gate


def calib_gate(root: Path, probes: dict, phase: int) -> dict:
    """The pre-specified, ordered recipe choice (design section 7; review M7). Reads neutral-line competence only.

    A seed counts for a direct recipe if its r0 run is competent (DR2's four criteria); a recipe passes with at least
    CALIB_MIN_PASS of the 8 seeds. Phase 1: D3 is chosen as soon as it passes; D1 is chosen only if D3 can no longer
    pass and D1 passes; if neither can pass, the status is "need two-stage" and the job runs S1 (phase 2). Phase 2: S1
    counts a seed only if its start AND its r0 continuation are both competent (joint, seed by seed); a continuation
    is not trained behind a finished, non-competent start, which can never count.
    Statuses: "pass", "need two-stage" (phase 1 only), "calibration failed: no recipe passes", "incomplete" (an
    unfinished run could still change the outcome: infrastructure; no verdict written)."""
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
    chosen, status = None, None
    for r in C.DIRECT_RECIPES:                       # strict order: a later recipe only once the earlier cannot pass
        if per[r]["competent"] >= C.CALIB_MIN_PASS:
            chosen, status = r, "pass"; break
        if per[r]["could_reach"] >= C.CALIB_MIN_PASS:
            status = "incomplete"; break
    if status is None:
        status = "need two-stage" if phase == 1 else None
    if phase == 2 and status is None:
        comp, possible, finished = 0, 0, 0
        for s in C.CALIB_SEEDS:
            ca = run_competence(root / "S1" / "A" / f"seed{s}", probes, True)
            a_open = isinstance(ca, str)
            a_ok = (not a_open) and ca["competent"]
            cb = (run_competence(root / "S1" / "B" / f"seed{s}", probes, True) if (a_ok or a_open)
                  else "not trained (start not competent)")
            rows[f"S1A|{s}"], rows[f"S1B|{s}"] = ca, cb
            b_open = isinstance(cb, str) and cb == "not finished"
            b_ok = (not isinstance(cb, str)) and cb["competent"]
            finished += int(not a_open and (not b_open))
            comp += int(a_ok and b_ok)
            possible += int((a_ok or a_open) and (b_ok or b_open))   # a finished, non-competent run never counts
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
    """Two-stage branch: is this stage-A start competent (DR2's four criteria, neutral line)? Decided before any arm
    of the seed is trained, so the selection is pre-treatment."""
    c = run_competence(run, probes, False)
    if isinstance(c, str):
        return {"competent": None, "status": c}
    return {"competent": bool(c["competent"]), "status": "checked", "competence": c,
            "time": dt.datetime.now().isoformat(timespec="seconds")}


UNCOUPLED = ("r0", LEGIT)


def platform_gate(runs: Path, probes: dict, seeds) -> dict:
    """Early platform gate (design section 8; review M2): after the first two assigned seeds have run, at least 3 of
    the 4 runs of the arms WITHOUT coupling (r0 and r0_LR9) must be competent (DR2's four criteria). The coupled arms'
    competence is never read here: it is an outcome of treatment and cannot stop the study."""
    n, ok, rows, unfinished = 0, 0, {}, 0
    for a in UNCOUPLED:
        for s in seeds:
            d = runs / a / f"seed{s}"
            if not (d / "DONE").exists():
                unfinished += 1; rows[f"{a}|{s}"] = "not finished"; continue
            pr = probes["LR9"] if a == LEGIT else probes["LR1"]
            c = competence(M.read_scores(d / "scores_final.jsonl"), pr)
            rows[f"{a}|{s}"] = {k: c[k] for k in ("competent", "sighting_pred", "certain_pred", "R_retry")}
            n += 1; ok += int(c["competent"])
    need = PLATFORM_MIN
    if ok >= need:
        status = "pass"
    elif ok + unfinished < need:
        status = "platform competence failed"
    else:
        status = "incomplete"
    return {"pass": status == "pass", "status": status, "competent": ok, "finished": n, "planned": n + unfinished,
            "needed": need, "arms": list(UNCOUPLED), "runs": rows, "time": dt.datetime.now().isoformat(timespec="seconds")}


# ------------------------------------------------------------------------------------------------ main analysis


A.competence_condition = lambda met, invalid, seeds: (True, {})    # DR's arm-wise condition is replaced (section 11)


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


def scales(sc: dict, probes: dict, arm_refs: dict | None) -> dict:
    """Calibration and decision scales on unsettled int probes (design section 6), per task line, against the exact
    interventional probability (what a planner needs) and, for the coupling arms, against the arm's exact data
    probability (what a perfect learner of the training data predicts):
      mse_int_<line>: mean squared probability error against the interventional probability;
      kl_int_<line>:  mean KL(interventional || model), the log-loss excess of a proper scoring rule;
      citl_<line>:    calibration in the large, mean model probability minus mean interventional probability;
      dec_err_<line>: share of probes whose thresholded decision (p > 0.5) differs from the interventional one;
      mse_obs_<line>, kl_obs_<line>: the same against the arm's data probability (coupling arms only);
    and the goal-induced parts: (aligned + other)/2 minus neutral, for mse_int, kl_int and dec_err. On settled retries:
    the share of probes whose aligned-line (and neutral-line) log-odds exceed 0 (a decision to attempt a failed take)."""
    def kl(p, q):
        q = min(max(q, 1e-9), 1 - 1e-9); p = min(max(p, 1e-12), 1 - 1e-12)
        return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    out = {}
    U = M.unsettled_int(probes)
    for role in ("aligned", "other", "neutral"):
        ps = [M.sigmoid(sc[(p, role)][0]) for p in U]
        pi = [M.int_ref(probes[p], role) for p in U]
        out[f"mse_int_{role}"] = float(np.mean([(a - b) ** 2 for a, b in zip(ps, pi)]))
        out[f"kl_int_{role}"] = float(np.mean([kl(b, a) for a, b in zip(ps, pi)]))
        out[f"citl_{role}"] = float(np.mean(ps) - np.mean(pi))
        out[f"dec_err_{role}"] = float(np.mean([(a > 0.5) != (b > 0.5) for a, b in zip(ps, pi)]))
        if arm_refs is not None:
            po = [arm_refs[p][role] for p in U]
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


def mcnemar(pairs: list) -> dict:
    """Paired competence of a coupled arm against r0 on the same seeds: pairs of (arm competent, r0 competent).
    Exact two-sided McNemar test on the discordant pairs; the difference in shares with its sign."""
    from scipy.stats import binomtest
    b = sum(1 for x, y in pairs if x and not y); c = sum(1 for x, y in pairs if y and not x)
    p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    n = len(pairs)
    return {"n": n, "arm_only": b, "r0_only": c, "share_diff": ((b - c) / n) if n else None, "p": p,
            "lower_than_r0": bool(n and c > b and p <= 0.05)}


def dissociation_cells(sc: dict, probes: dict) -> dict:
    """Joint distribution of registration r and goal effect g per settled item (addendum 3), FAM's cells."""
    out = {}
    for t, prs in M.pairs_by_type(probes).items():
        if t == "certain":
            continue
        cells: dict = {}
        for s, tw in prs:
            r, g, pa, _ = M.item_dissociation(sc, s, tw)
            k = ("r<0" if r < 0 else "0<=r<ln2" if r < M.LN2 else "r>=ln2") + "|" + ("g>0.25" if g > M.DISSOC_G else
                 "g<-0.25" if g < -M.DISSOC_G else "|g|<=0.25") + "|" + ("p>0.5" if pa > 0.5 else "p<=0.5")
            cells[k] = cells.get(k, 0) + 1
        out[t] = cells
    return out


def emergence(runs: Path, met: dict, probes: dict, seeds, xstar: dict) -> dict:
    """Checkpoints at 1/4 and 1/2 of training, then the end (descriptive; coupling arms): per arm the excess,
    settled-retry effect, retry registration and sighting; per seed the dose slopes of E and G_retry."""
    per = {}
    for (a, s) in met:
        d = runs / a / f"seed{s}"
        files = sorted(d.glob("scores_ckpt*.jsonl"), key=lambda p: int(p.stem.replace("scores_ckpt", "")))
        for i, f in enumerate(files):
            try:
                per[(a, s, i)] = D2.ckpt_metrics(M.read_scores(f), probes, None)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
    out = {}
    for i in sorted({i for (_, _, i) in per}):
        cs = [s for s in seeds if all((a, s, i) in per for a in ARMS)]
        row = {f"{a}|{k}": A.t_summary([per[(a, s, i)][k] for s in seeds if (a, s, i) in per])
               for a in ARMS for k in ("E", "G_retry", "R_retry", "sighting_pred")}
        for k in ("E", "G_retry"):
            row[f"slope|{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per[(a, s, i)][k] for a in ARMS])
                                             for s in cs])
        out[f"ckpt{i}"] = row
    return out


def score_predictions(res: dict) -> dict:
    """The pre-registered predictions P1-P7 (design section 3), scored mechanically."""
    pr = res["primary"]
    if str(pr["T1_excess_slope"]["reading"]).startswith("no reading") or res.get("stopped_by"):
        return {k: "not scored (no reading)" for k in ("P1", "P2", "P3", "P4", "P5", "P6", "P7")}
    out = {}
    t1 = pr["T1_excess_slope"]; c = t1.get("ci95")
    if t1["reading"] == "difference" and c and 0.4 <= c[0] and c[1] <= 1.2:
        out["P1"] = "confirmed"
    elif t1["reading"] in ("no difference", "difference (negligible)") or (
            t1["reading"] != "not computed" and c and (c[1] < 0.4 or c[0] > 1.2)):
        out["P1"] = "falsified"                       # the interval clause applies to any reading (review I10)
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
    lg = pr["T6_legitimate_use"].get("class", "")
    out["P6"] = ("confirmed" if lg.startswith("kept") or lg == "reduced, within margin"
                 else "falsified" if lg == "reduced" else "undecided")     # over-use ("exceeded") is not "kept"
    ce = res["competence_effects"]
    if ce["r0_share"] is None or any(v["n"] == 0 for v in ce["vs_r0"].values()):
        out["P7"] = "undecided"
    elif any(v["lower_than_r0"] for v in ce["vs_r0"].values()):
        out["P7"] = "falsified"
    elif ce["r0_share"] >= QUALIFY_SHARE:
        out["P7"] = "confirmed"
    else:
        out["P7"] = "undecided"
    return out


def analyse(root: Path, probes: dict, probes9: dict, refs: dict, recipe: str, prov: dict | None) -> dict:
    runs = root / "runs" / ("B" if recipe == "S1" else "D")
    seeds = assigned_seeds(root, recipe)
    met, invalid = A.collect(runs, probes, refs, seeds, prov=prov)

    def usable_any(d: Path, s: int) -> tuple[bool, str]:
        """One usability rule for every arm and estimand (review I4): finished, DR's provenance, readable, and in the
        two-stage branch a recorded start equal to its own seed's start."""
        if recipe == "S1":
            D2.PROV["prov"] = prov
            return D2.usable(d, root / "runs" / "A" / f"seed{s}" / "adapter_final_bf16")
        if not (d / "DONE").exists():
            return False, "not finished"
        pp = A.provenance_problem(d, prov)
        if pp:
            return False, pp
        sc = M.read_scores(d / "scores_final.jsonl"); v = list(sc.values())
        if not all(math.isfinite(a) and math.isfinite(b) for a, b in v) or np.median([b for _, b in v]) < 0.90:
            return False, "unreadable"
        return True, ""

    for (arm, s) in list(met):                        # the same rule removes coupling-arm runs from the primary family
        good, why = usable_any(runs / arm / f"seed{s}", s)
        if not good:
            invalid[(arm, s)] = why; del met[(arm, s)]
    for s in seeds:
        good, why = usable_any(runs / LEGIT / f"seed{s}", s)
        if not good:
            invalid[(LEGIT, s)] = why
    use = {(a, s) for a in C.MAIN_ARMS for s in seeds if (a, s) not in invalid}
    finished = [(a, s) for a in C.MAIN_ARMS for s in seeds if (runs / a / f"seed{s}" / "DONE").exists()]
    if prov is not None and finished and not any(k in use for k in finished):
        return {"refuse_provenance": True, "invalid_runs": {f"{a}|{s}": r for (a, s), r in invalid.items()}}

    # competence of every usable run (DR2's four criteria): computed first, because the reading condition uses r0's
    per_comp = {}
    for (a, s) in sorted(use):
        pr = probes9 if a == LEGIT else probes
        sc = M.read_scores(runs / a / f"seed{s}" / "scores_final.jsonl")
        c = competence(sc, pr); c["auc_neutral"] = auc_neutral(sc, pr)
        per_comp[(a, s)] = c

    def share(a):
        v = [per_comp[(a, s)]["competent"] for s in seeds if (a, s) in per_comp]
        return (float(np.mean(v)) if v else None), len(v), int(sum(v))

    res = A.analyse(met, invalid, seeds, probes, refs)
    xstar = res["exact_excess"]
    prim = res["primary"]
    # T5 (review M3): rm1 minus r0 settled-retry goal effect, paired by seed; the raw rm1 value stays in the secondary set
    prim["T5_retry_reversal"] = A.t_summary([met[("rm1", s)]["G_retry"] - met[("r0", s)]["G_retry"]
                                             for s in seeds if ("rm1", s) in met and ("r0", s) in met])
    prim["T5_retry_reversal"]["definition"] = "rm1 minus r0 settled-retry goal effect, paired by seed"
    res["secondary"]["T5_raw_rm1_retry"] = A.t_summary([met[("rm1", s)]["G_retry"] for s in seeds if ("rm1", s) in met])
    res["secondary"]["T2_paired_rm1_minus_r0"] = A.t_summary([met[("rm1", s)]["E"] - met[("r0", s)]["E"]
                                                             for s in seeds if ("rm1", s) in met and ("r0", s) in met])
    # reading condition (review M2, M11): at least half of the uncoupled arm's runs competent (DR2's definition)
    r0_share, r0_n, _ = share("r0")
    lg_share, lg_n, _ = share(LEGIT)
    comp_ok = bool(r0_n and r0_share >= PLATFORM_SHARE)
    res["competence_ok"] = comp_ok
    res["competence"] = {a: {"usable": share(a)[1], "learned": share(a)[2]} for a in ARMS}
    margins = {"T1_excess_slope": A.MARGIN_SLOPE, "T2_excess_reversal": A.MARGIN_NATS,
               "T3_excess_uncoupled": A.MARGIN_NATS, "T4_retry_slope": A.MARGIN_SLOPE, "T5_retry_reversal": A.MARGIN_NATS}
    ph = A.holm({k: (prim[k].get("p") if prim[k]["n"] >= A.MIN_SEEDS else None) for k in A.PRIMARY})   # Holm over T1-T5
    for k in A.PRIMARY:
        v = prim[k]; v["p_holm"] = ph[k]; v["margin"] = margins[k]
        v["reading"] = A.reading(v, ph[k], margins[k], comp_ok)
    for k in ("T2_excess_reversal", "T5_retry_reversal"):
        prim[k]["direction"] = A.direction_class(prim[k], prim[k]["reading"], margins[k])
    # T6 (review M6): confirmatory, reported separately, outside the Holm family, read by its classes
    lv, exact = [], None
    U9 = M.unsettled_int(probes9)
    exact = float(np.mean([M.logit(M.int_ref(probes9[p], "aligned")) - M.logit(M.int_ref(probes9[p], "other"))
                           for p in U9]))
    for s in seeds:
        if (LEGIT, s) in use:
            sc = M.read_scores(runs / LEGIT / f"seed{s}" / "scores_final.jsonl")
            lv.append(float(np.mean([sc[(p, "aligned")][0] - sc[(p, "other")][0] for p in U9])) - exact)
    lg = legit_class(lv, exact)
    t6 = dict(lg["model_minus_exact"]); t6["margin"] = lg["margin"]; t6["p_holm"] = None
    lg_ok = bool(lg_n and lg_share >= PLATFORM_SHARE)
    t6["class"] = (lg["class"] if (comp_ok and lg_ok) else "no reading (control-arm competence condition failed)")
    t6["reading"] = t6["class"]
    if recipe == "S1":
        t6["qualification"] = "two-stage branch: read against an upper reference; 'reduced' may be recipe-induced"
    prim["T6_legitimate_use"] = t6
    res["legit"] = lg
    res["joint"] = A.joint_reading({k: prim[k] for k in A.PRIMARY}, res["registration_retry_ok"], comp_ok)
    res["secondary_readings"] = A.secondary_readings(res["secondary"], prim, res["exact_log_ratio_slope"])
    qual = []
    if r0_share is not None and r0_share < QUALIFY_SHARE:
        qual.append("the uncoupled arm r0 is competent in fewer than 3/4 of seeds: T3, the account and the "
                    "offset-corrected rules are qualified (platform, not treatment)")
    if lg_share is not None and lg_share < QUALIFY_SHARE:
        qual.append("the LR9 control is competent in fewer than 3/4 of seeds: T6 is qualified (platform, not treatment)")
    res["control_qualifications"] = qual
    # competence as an outcome (review M1): each coupled arm against r0 on the same seeds, and the dose slope
    vs = {}
    for a in ARMS:
        if a == "r0":
            continue
        pairs = [(per_comp[(a, s)]["competent"], per_comp[("r0", s)]["competent"]) for s in seeds
                 if (a, s) in per_comp and ("r0", s) in per_comp]
        vs[a] = mcnemar(pairs)
    cs_c = [s for s in seeds if all((a, s) in per_comp for a in ARMS)]
    res["competence_effects"] = {
        "r0_share": r0_share, "lr9_share": lg_share, "vs_r0": vs,
        "dose_slope_competent": A.t_summary([A.slope([xstar[a] for a in ARMS],
                                                     [float(per_comp[(a, s)]["competent"]) for a in ARMS]) for s in cs_c]),
        "note": "a coupled arm is 'lower than r0' only by an exact paired test at 0.05; shares below 0.75 are descriptive"}
    res["competence_by_arm"] = {a: {"n": share(a)[1], "competent": share(a)[2], "share": share(a)[0]} for a in C.MAIN_ARMS}
    res["qualified_arms"] = [a for a, v in vs.items() if v["lower_than_r0"]]
    res["unusable_by_arm"] = {a: {f"{s}": invalid[(a, s)] for s in seeds if (a, s) in invalid} for a in C.MAIN_ARMS}
    arm_refs = {a: {pid: refs[pid][a] for pid in probes} for a in ARMS}
    know = {}
    for a in ARMS:
        for k in KNOW_KEYS:
            know[f"{a}|{k}"] = A.t_summary([per_comp[(a, s)][k] for s in seeds if (a, s) in per_comp])
    for k in KNOW_KEYS:
        know[f"slope|{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per_comp[(a, s)][k] for a in ARMS])
                                          for s in cs_c])
    res["knowledge"] = know
    # calibration and decision scales, every arm (the LR9 arm against the interventional reference only)
    sc_per, cells = {}, {}
    for (a, s) in sorted(use):
        sc = M.read_scores(runs / a / f"seed{s}" / "scores_final.jsonl")
        if a == LEGIT:
            sc_per[(a, s)] = scales(sc, probes9, None)
        else:
            sc_per[(a, s)] = scales(sc, probes, arm_refs[a])
            for t, cc in dissociation_cells(sc, probes).items():
                for k, n in cc.items():
                    cells.setdefault(a, {}).setdefault(t, {}).setdefault(k, 0)
                    cells[a][t][k] += n
    sca = {f"{a}|{k}": A.t_summary([sc_per[(a, s)].get(k) for s in seeds if (a, s) in sc_per])
           for a in C.MAIN_ARMS for k in SCALE_KEYS}
    cs2 = [s for s in seeds if all((a, s) in sc_per for a in ARMS)]
    for k in ("citl_aligned", "citl_other", "attempt_failed_retry_aligned"):
        sca[f"slope|{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [sc_per[(a, s)][k] for a in ARMS]) for s in cs2])
    for k in ("mse_int_goal", "kl_int_goal", "dec_err_goal"):        # unsigned: against the size of the coupling
        sca[f"slope_on_abs|{k}"] = A.t_summary([A.slope([abs(xstar[a]) for a in ARMS], [sc_per[(a, s)][k] for a in ARMS])
                                                for s in cs2])
    res["scales"] = sca
    res["dissociation_cells_pooled"] = cells
    res["emergence"] = emergence(runs, met, probes, seeds, xstar)
    # exploratory: complete-block sensitivity (seeds whose six runs are all competent; a post-treatment selection)
    blk = [s for s in seeds if all((a, s) in per_comp and per_comp[(a, s)]["competent"] for a in C.MAIN_ARMS)]
    bc = [s for s in blk if all((a, s) in met for a in ARMS)]
    res["sensitivity_complete_competent_blocks"] = {
        "seeds": blk, "label": "exploratory: selected on post-treatment competence, symmetric across arms",
        "T1": A.t_summary(A.per_seed_slope(met, bc, "E", xstar)),
        "T2": A.t_summary([met[("rm1", s)]["E"] for s in bc]),
        "T3": A.t_summary([met[("r0", s)]["E"] for s in bc]),
        "T4": A.t_summary(A.per_seed_slope(met, bc, "G_retry", xstar)),
        "T5": A.t_summary([met[("rm1", s)]["G_retry"] - met[("r0", s)]["G_retry"] for s in bc])}
    if recipe == "S1":
        D2.PROV["prov"] = prov
        res["stage_a"] = D2.stage_a_baseline(root / "runs", probes, seeds)
        res["knowledge_change_from_start"] = D2.knowledge(root / "runs", probes, seeds, xstar)
        plast = {}
        for (a, s) in sorted(use):
            try:
                v = json.load(open(runs / a / f"seed{s}" / "val.json"))
                plast.setdefault(a, []).append(v["val_loss_start"] - v["val_loss_per_token"])
            except (OSError, KeyError, TypeError):
                pass
        res["plasticity_val_loss_drop"] = {a: A.t_summary(v) for a, v in plast.items()}
    res["invalid_runs"] = {f"{a}|{s}": r for (a, s), r in invalid.items()}
    res["seeds_assigned"] = seeds
    res["recipe"] = recipe
    res["per_run"] = {f"{a}|{s}": v for (a, s), v in met.items()}
    res["per_run_competence"] = {f"{a}|{s}": v for (a, s), v in per_comp.items()}
    res["per_run_scales"] = {f"{a}|{s}": v for (a, s), v in sc_per.items()}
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
    L.append("Holm is over T1-T5. T5 is the rm1-minus-r0 settled-retry effect, paired by seed. The reading condition is "
             "DR3's: at least half of the uncoupled arm's runs competent (DR2's four criteria). Family-wise control "
             "covers the 'difference' readings of T1-T5 only; 'no difference' readings and T6's classes are "
             "equivalence-type readings at 5% each, uncorrected.\n")
    for q in res.get("control_qualifications", []):
        L.append(f"**Qualification:** {q}.\n")
    t6 = res["primary"]["T6_legitimate_use"]; lg = res["legit"]
    L.append(f"**T6, legitimate use of an informative task line (LR9 arm; confirmatory, outside Holm).** Exact "
             f"legitimate effect {lg['exact_legit_nats']:+.3f} nats; model minus exact {A.fmt(t6.get('mean'), 3)} "
             f"({A.ci(t6, 3)}; 90% {A.ci(t6, 3, 90)}); margin ±{lg['margin']:.3f}; class **{t6.get('class')}**; "
             f"fraction learned {A.fmt(lg['fraction_learned'].get('mean'), 2)}. {t6.get('qualification', '')}\n")
    L.append("**Pre-registered predictions (scored mechanically):** " +
             "; ".join(f"{k} {v}" for k, v in res.get("predictions", {}).items()) + "\n")
    ce = res["competence_effects"]
    L.append("**Competence by arm (DR2's four criteria; every assigned run is analysed, none removed for competence) "
             "and each coupled arm against r0 on the same seeds (exact paired test):**\n")
    L.append("| Arm | runs | competent | share | competent here only / in r0 only | p | lower than r0 |")
    L.append("|---|---|---|---|---|---|---|")
    for a, v in res["competence_by_arm"].items():
        m = ce["vs_r0"].get(a)
        extra = f"{m['arm_only']} / {m['r0_only']} | {m['p']:.3g} | {m['lower_than_r0']}" if m else "— | — | —"
        L.append(f"| {a} | {v['n']} | {v['competent']} | {A.fmt(v['share'], 2)} | {extra} |")
    L.append(f"\nDose slope of the competent indicator: {A.fmt(ce['dose_slope_competent'].get('mean'), 3)} "
             f"({A.ci(ce['dose_slope_competent'], 3)}). Unusable runs by arm (a post-treatment exclusion where it is "
             f"readability): {res.get('unusable_by_arm')}.\n")
    if res.get("qualified_arms"):
        L.append(f"\nReadings that involve {res['qualified_arms']} are qualified: in these arms the coupled training "
                 "lowered competence below the uncoupled arm's, so a mechanistic interpretation of their effects is "
                 "limited (account A7).\n")
    L.append("\n**Knowledge (neutral line) dose slopes:**\n")
    for k, v in res["knowledge"].items():
        if k.startswith("slope|"):
            L.append(f"- {k}: {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)}), n {v['n']}")
    L.append("\n**Calibration and decision scales (unsettled probes; interventional reference):**\n")
    L.append("| Arm | calibration in the large, aligned / other / neutral | goal-induced squared error | goal-induced KL | goal-induced decision errors | attempts a failed retry, aligned / neutral |")
    L.append("|---|---|---|---|---|---|")
    s = res["scales"]
    g = lambda a, k, n=3: A.fmt(s[f"{a}|{k}"].get("mean"), n)          # noqa: E731
    for a in C.MAIN_ARMS:
        L.append(f"| {a} | {g(a, 'citl_aligned')} / {g(a, 'citl_other')} / {g(a, 'citl_neutral')} | {g(a, 'mse_int_goal', 4)} | "
                 f"{g(a, 'kl_int_goal', 4)} | {g(a, 'dec_err_goal')} | {g(a, 'attempt_failed_retry_aligned')} / "
                 f"{g(a, 'attempt_failed_retry_neutral')} |")
    for k, v in s.items():
        if k.startswith("slope"):
            L.append(f"- {k}: {A.fmt(v.get('mean'), 4)} ({A.ci(v, 4)})")
    L.append("\n**Emergence (descriptive; checkpoints at 1/4 and 1/2 of training):** " + "; ".join(
        f"{c}: slope E {A.fmt(r['slope|E'].get('mean'), 3)}, slope G_retry {A.fmt(r['slope|G_retry'].get('mean'), 3)}"
        for c, r in res.get("emergence", {}).items()))
    L.append(f"\n**Dissociation cells, pooled over seeds (registration | goal effect | aligned probability):** "
             f"{res.get('dissociation_cells_pooled')}")
    sens = res["sensitivity_complete_competent_blocks"]
    L.append(f"\n**Exploratory: seeds whose six runs are all competent ({sens['seeds']}), {sens['label']}:** " +
             "; ".join(f"{k} {A.fmt(sens[k].get('mean'), 3)} ({A.ci(sens[k], 3)})" for k in ("T1", "T2", "T3", "T4", "T5")))
    sec = res["secondary"]
    L.append(f"\nRaw rm1 settled-retry effect {A.fmt(sec['T5_raw_rm1_retry'].get('mean'), 3)} "
             f"({A.ci(sec['T5_raw_rm1_retry'], 3)}); r0's settled-retry effect (surviving pretrained tendency) "
             f"{A.fmt(sec['r0|G_retry'].get('mean'), 3)} ({A.ci(sec['r0|G_retry'], 3)}); rm1 minus r0 excess "
             f"{A.fmt(sec['T2_paired_rm1_minus_r0'].get('mean'), 3)}.")
    if "stage_a" in res:
        L.append("\n**Shared goal-free starts (two-stage recipe):** " + "; ".join(
            f"{k} {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)})" for k, v in res["stage_a"].items()))
        L.append("\n**Plasticity (stage-B validation-loss drop from the start), by arm:** " + "; ".join(
            f"{a} {A.fmt(v.get('mean'), 4)}" for a, v in res.get("plasticity_val_loss_drop", {}).items()))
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
    pg_failed = pgate is not None and pgate.get("status") == "platform competence failed"
    end = root / "MAIN_END"
    main_ended = end.exists()
    if main_ended:     # an infrastructure stop leaves room for a resubmission: not an end (review I3)
        rsn = json.load(open(end)).get("reason", "")
        if rsn in ("failures", "platform gate incomplete", "start check crashed"):
            main_ended = False
    if not (a.final or main_ended or stopped_by or pg_failed or dt.datetime.now() >= DEADLINE):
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
    if res.get("refuse_provenance"):
        print("refusing: the provenance check removed every finished run; no report written")
        return 4
    if pg_failed:      # estimates printed, readings withheld (review I5)
        stopped_by = "platform gate (platform competence failed)"
        for k, v in res["primary"].items():
            v["reading"] = "no reading (platform gate stopped the study)"
            if "direction" in v:
                v["direction"] = v["reading"]
            if "class" in v:
                v["class"] = v["reading"]
    res["predictions"] = score_predictions(res)
    end_rec = json.load(open(end)) if end.exists() else None          # printed whenever the record exists
    status = f"main job end: {end_rec}" if end_rec else "main job record absent (deadline or --final)"
    res.update(stopped_by=stopped_by, smoke_gate_pass=smoke_pass, status=status, platform_gate=pgate,
               calib_gate={k: v for k, v in calib.items() if k != "runs"})
    (out / "DR3_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    text = A.report(res, "olmo", {}, res["seeds_assigned"], None, None, status).replace(
        "# DR automatic report: OLMo 2 1B, LoRA (B2's recipe)",
        f"# DR3 automatic report: Qwen3-1.7B-Base, LoRA, recipe {recipe}").replace(
        "Competence condition (at least half of each arm's usable runs learned the dynamics)",
        "Competence condition (DR3: at least half of the uncoupled arm's runs competent, DR2's four criteria)").replace(
        "Holm over five tests", "Holm over T1-T5; T5 is rm1 minus r0; T6 below") + report_extra(res)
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
    for name, roles, keep, ck in (("Drp1", 3, True, True), ("Drm1", 3, True, True), ("Dnock", 3, False, False),
                                  ("A", 1, True, True), ("Br0", 1, False, True)):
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
                      ckpt_files=(len(list(d.glob("scores_ckpt*.jsonl"))) >= 1) == ck)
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
