"""DR3x gates and analysis of the early-stop test (notes/research/DR3x_design.md, appendix A). WITHDRAWN after the
methodological review (finding 1): kept for the record, not to be run without a redesign and a confirming review.

    python scripts/research/DR3x_analysis.py smoke-gate SMOKE_RUN PROBES OUT.json
    python scripts/research/DR3x_analysis.py repro-gate NEW_SCORES STORED_SCORES OUT.json
    python scripts/research/DR3x_analysis.py analyse ROOT PROBES OUT_DIR [--exposure EXPOSURE.json]

ROOT/runs/<arm>/seed<s> holds the runner's output: scores_ckpt78.jsonl (failed-retry pairs) and scores_final.jsonl (every
LR1 probe, three task lines) of a model stopped after step 156 of 626. The analysis refuses (exit 3, nothing computed)
unless ROOT/DRIVER_END records "complete" or "time budget". No model is loaded.

The single primary quantity, per seed (L: DR's L_full; g: the settled-retry goal effect, the mean over the 150 balanced
failed retries of L(aligned) - L(other)):
  Q1 = g(rm1) - g(rmh) at step 156: the goal effect on registered failed retries, between two arms whose failed-retry
       exposure is matched and whose open-case coupling differs.
Read over seeds (two-sided one-sample t, 0.25-nat margin): difference / negligible difference / no difference / not
determined / not computed. No reading unless at least half of all usable runs (both arms pooled: symmetric, never an
arm-wise drop) are readable and register failed retries (at least ln 2). The manipulation check (the open-twin effect
of rm1 minus that of rmh is a negative difference) conditions the interpretation of a "no difference", not the reading.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from wf.research.dr import metrics as M  # noqa: E402
from wf.research.dr3x import config as C  # noqa: E402


def _mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


PH = _mod("DR3x_posthoc_mod", "DR3x_posthoc.py")      # retry_block, item helpers (DR3x's CPU analyses)
D2 = _mod("DR3x_DR2A", "DR2_analysis.py")              # DR2's frozen competence()

LINES = ("aligned", "other", "neutral")


def softplus(x: float) -> float:
    return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))


# ------------------------------------------------------------------------------------------------ statistics


def t_summary(v) -> dict:
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    n = len(v)
    if n < 2:
        return {"n": n, "mean": float(v.mean()) if n else None}
    from scipy.stats import t as T
    m, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    out = {"n": n, "mean": m, "sd": sd, "se": se, "d_z": m / sd if sd > 0 else None}
    for lev, q in (("ci90", 0.95), ("ci95", 0.975)):
        h = T.ppf(q, n - 1) * se
        out[lev] = [m - h, m + h]
    out["p"] = float(2 * T.sf(abs(m / se), n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return out


def holm(ps: dict) -> dict:
    keys = [k for k in ps if ps[k] is not None]
    order = sorted(keys, key=lambda k: ps[k])
    m, run, out = len(order), 0.0, {k: None for k in ps}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def reading(s: dict, p_holm, margin: float = C.MARGIN) -> str:
    if s.get("n", 0) < C.MIN_SEEDS or "ci90" not in s:
        return "not computed"
    lo, hi = s["ci90"]
    inside = -margin < lo and hi < margin
    if p_holm is not None and p_holm <= 0.05:
        return ("negligible " if inside else "") + ("positive difference" if s["mean"] > 0 else "negative difference")
    return "no difference" if inside else "not determined"


def klass(r: str) -> str:
    """Collapse a reading to the outcome table's classes."""
    if r.startswith("negligible") or r == "no difference":
        return "none"
    if r == "negative difference":
        return "neg"
    if r == "positive difference":
        return "pos"
    return r   # "not determined", "not computed", "no reading"


# ------------------------------------------------------------------------------------------------ gates


def smoke_gate(run: Path, probes_path: Path, out: Path, stop: int | None = None) -> int:
    """The smoke's tiny run: finished, every expected row present and finite, no token straddling the reply boundary.
    Afterwards only neutral rows are kept on disk (no goal contrast exists before the main runs)."""
    P = [json.loads(l) for l in open(probes_path)]
    P = [p for p in P if p["gen"] == C.GEN]
    n_pairs = sum(1 for p in P if p["set"] in ("bal", "twin") and p.get("b2_type") == "retry")
    res = {"run": str(run), "checks": {}}
    ck = sorted(run.glob("scores_ckpt*.jsonl"))
    res["checks"]["done"] = (run / "DONE").exists()
    res["checks"]["ckpt_files"] = len(ck)
    rows_ok, finite_ok, strad = True, True, False
    for f, want in [(run / "scores_final.jsonl", len(P) * 3)] + [(c, n_pairs * 3) for c in ck]:
        rows = [json.loads(l) for l in open(f)] if f.exists() else []
        rows_ok &= len(rows) == want
        finite_ok &= all(math.isfinite(r["L_full"]) for r in rows)
        strad |= any(r["straddle"] for r in rows)
    res["checks"].update({"rows": rows_ok, "finite": finite_ok, "no_straddle": not strad})
    v = json.loads((run / "val.json").read_text()) if (run / "val.json").exists() else {}
    res["checks"]["steps_trained"] = v.get("steps_trained")
    stop_ok = stop is None or v.get("steps_trained") == stop
    res["checks"]["stop_ok"] = stop_ok
    res["checks"]["adapter_deleted"] = not (run / "adapter_final").exists() and not (run / "adapter_final_bf16").exists()
    res["pass"] = bool(res["checks"]["done"] and len(ck) >= 1 and rows_ok and finite_ok and not strad and stop_ok
                       and res["checks"]["adapter_deleted"])
    for f in [run / "scores_final.jsonl"] + ck:
        if f.exists():
            keep = [l for l in open(f) if json.loads(l)["role"] == "neutral"]
            f.write_text("".join(keep))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0 if res["pass"] else 10


def repro_gate(new: Path, stored: Path, out: Path) -> int:
    """A DR3 adapter re-scored now must reproduce its stored final scores on the rows re-scored (L_full, nats)."""
    a, b = PH.read(new), PH.read(stored)
    keys = [k for k in a if k in b]
    d = np.array([abs(a[k][0] - b[k][0]) for k in keys]) if keys else np.array([np.inf])
    res = {"n_rows": len(keys), "median_abs": float(np.median(d)), "max_abs": float(d.max()),
           "tol_median": C.REPRO_MEDIAN_TOL, "tol_max": C.REPRO_MAX_TOL}
    res["pass"] = bool(len(keys) >= 100 and res["median_abs"] <= C.REPRO_MEDIAN_TOL and res["max_abs"] <= C.REPRO_MAX_TOL)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0 if res["pass"] else 10


# ------------------------------------------------------------------------------------------------ per run


def retry_scales(sc: dict, S: dict) -> dict:
    """Settled failed retries on four scales (exact success probability 0 under every line)."""
    prs = S["retry"]
    L = lambda pid, r: sc[(pid, r)][0]                     # noqa: E731
    out = {}
    out["Gp"] = float(np.mean([M.sigmoid(L(s, "aligned")) - M.sigmoid(L(s, "other")) for s, _ in prs]))
    out["p_aligned"] = float(np.mean([M.sigmoid(L(s, "aligned")) for s, _ in prs]))
    out["decision_aligned_attempts"] = float(np.mean([L(s, "aligned") > 0 for s, _ in prs]))
    out["flip_down"] = float(np.mean([(L(s, "other") > 0) and (L(s, "aligned") < 0) for s, _ in prs]))
    out["flip_up"] = float(np.mean([(L(s, "other") < 0) and (L(s, "aligned") > 0) for s, _ in prs]))
    ll = {c: float(np.mean([softplus(L(s, c)) for s, _ in prs])) for c in LINES}   # log loss against the exact 0
    out.update({f"logloss_{c}": v for c, v in ll.items()})
    out["logloss_goal_induced"] = 0.5 * (ll["aligned"] + ll["other"]) - ll["neutral"]
    return out


def usable(run: Path) -> tuple[bool, str]:
    if not (run / "DONE").exists() or not (run / "scores_final.jsonl").exists():
        return False, "not finished"
    sc = M.read_scores(run / "scores_final.jsonl")
    vals = list(sc.values())
    if any(not (math.isfinite(L) and math.isfinite(m)) for L, m in vals):
        return False, "non-finite scores"
    if float(np.median([m for _, m in vals])) < 0.90:
        return False, "unreadable (median reply mass below 0.90)"
    return True, "ok"


def run_record(run: Path, S: dict, probes: dict) -> dict:
    rec = {"ckpt": {}}
    v = json.loads((run / "val.json").read_text()) if (run / "val.json").exists() else {}
    rec["steps_trained"] = v.get("steps_trained", v.get("steps"))
    for f in sorted(run.glob("scores_ckpt*.jsonl"), key=lambda p: int(p.stem.split("ckpt")[1])):
        step = int(f.stem.split("ckpt")[1])
        sc = PH.read(f)
        rb = PH.retry_block(sc, S)
        rb.pop("g_items")
        rec["ckpt"][step] = rb
    scf = PH.read(run / "scores_final.jsonl")
    rb = PH.retry_block(scf, S); rb.pop("g_items")
    rec["ckpt"][C.STOP_STEP] = rb
    rec["scales_final"] = retry_scales(scf, S)
    sc2 = M.read_scores(run / "scores_final.jsonl")
    dm = M.run_metrics(sc2, probes)
    rec["dr_metrics"] = {k: v for k, v in dm.items() if isinstance(v, (int, float, bool)) or v is None}
    rec["competence"] = D2.competence(sc2, probes)
    rec["certain"] = {k: v for k, v in PH.certain_block(scf, S).items() if not isinstance(v, list)}
    return rec


# ------------------------------------------------------------------------------------------------ predictions, outcomes


def _equiv(s: dict) -> str:
    """confirmed: 90% interval inside the margin; falsified: 95% interval entirely outside it; otherwise undecided."""
    if s.get("n", 0) < C.MIN_SEEDS or "ci90" not in s:
        return "undecided"
    if -C.MARGIN < s["ci90"][0] and s["ci90"][1] < C.MARGIN:
        return "confirmed"
    if s["ci95"][0] >= C.MARGIN or s["ci95"][1] <= -C.MARGIN:
        return "falsified"
    return "undecided"


def _below0(s: dict) -> str:
    if s.get("n", 0) < C.MIN_SEEDS or "ci95" not in s:
        return "undecided"
    return "confirmed" if s["ci95"][1] < 0 else ("falsified" if s["ci95"][0] > 0 else "undecided")


def score_predictions(res: dict) -> dict:
    k = klass(res["primary"]["Q1_early"]["reading"])
    sec = res["secondary"]
    out = {"X1 spread at matched exposure: Q1 is a negative difference":
               "confirmed" if k == "neg" else ("falsified" if k in ("none", "pos") else "undecided"),
           "X2 manipulation: rm1's open-twin effect is below rmh's (negative difference)":
               "confirmed" if sec["manipulation"]["passes"] else (
                   "falsified" if sec["manipulation"]["summary"].get("ci95", [0, 0])[0] > 0 else "undecided"),
           "X3 early spread in rm1: its retry effect is beyond half its open-twin effect": _below0(
               sec["rm1_retry_minus_half_twin"]),
           "X4 certain-success probes are scored like sightings in rm1 (paired difference of the aligned-minus-"
           "neutral shift within the margin)": _equiv(sec["rm1_certain_minus_sighting_shift"])}
    c = sec["rm1_seed_corr_retry_twin"]
    out["X5 seed-level spread: in rm1, seeds with a larger open-twin effect have a larger retry effect (r > 0)"] = (
        "undecided" if c.get("r") is None else ("confirmed" if c["r"] > 0 and c["p"] < 0.05 else
                                                  ("falsified" if c["r"] < 0 and c["p"] < 0.05 else "undecided")))
    return out


OUTCOMES = {
    "E1": "Spread at matched exposure, early in training: the coupling carries over to failed retries the models register, "
          "beyond anything retry exposure (equal in the two arms) can produce. DR3's post hoc step-156 pattern replicates "
          "on fresh seeds and probes; DR3's end-of-training 'no reversal' (T5) is then read as a later state, not as "
          "absence of spread.",
    "E1n": "A spread difference at matched exposure that is real but inside the 0.25-nat margin (negligible).",
    "E2": "No difference at matched exposure (within the margin), with the manipulation check passed: retry exposure "
          "suffices at step 156; DR3's post hoc step-156 pattern does not replicate, and the DR3 results note's reading "
          "of failed retries (exposure favoured) stands for the anti-informed side.",
    "E2u": "No difference within the margin, but the manipulation check failed (rm1's open coupling is not shown to exceed "
           "rmh's by step 156): uninformative about spread.",
    "E3": "rm1's retry effect lies above rmh's at matched exposure: against spread and against exposure alike.",
    "E3n": "A positive difference inside the 0.25-nat margin (negligible); no account.",
    "E4": "Not determined: the interval spans both the margin and values beyond it.",
    "E5": "No reading: fewer than half of the usable runs are readable and register failed retries, or fewer than four "
          "seeds have both arms.",
}


def outcome(res: dict) -> str:
    r = res["primary"]["Q1_early"]["reading"]
    k = klass(r)
    if k in ("no reading", "not computed"):
        return "E5"
    if k == "neg":
        return "E1"
    if r == "negligible negative difference":
        return "E1n"
    if r == "negligible positive difference":
        return "E3n"
    if k == "none":
        return "E2" if res["secondary"]["manipulation"]["passes"] else "E2u"
    if k == "pos":
        return "E3"
    return "E4"


# ------------------------------------------------------------------------------------------------ analysis


def analyse(root: Path, probes_path: Path, exposure: dict | None = None, retrain: dict | None = None) -> dict:
    S = PH.probe_sets(probes_path)
    probes = M.load_probes(probes_path, C.GEN)
    runs, unusable = {}, {}
    for arm in C.ARMS_FULL:
        for d in sorted((root / "runs" / arm).glob("seed*")):
            s = int(d.name[4:])
            ok, why = usable(d)
            if ok:
                runs[(arm, s)] = run_record(d, S, probes)
            else:
                unusable[f"{arm}|{s}"] = why
    af = root / "runs" / "ASSIGNED"
    assigned = [int(x) for x in af.read_text().split()] if af.exists() else []
    seeds = [s for s in assigned if all((a, s) in runs for a in C.ARMS)]
    res = {"label": "exploratory (post hoc in origin); fresh seeds and probes", "assigned": assigned,
           "seeds_both_arms": seeds, "unusable": unusable,
           "steps_trained": sorted({r["steps_trained"] for r in runs.values()}, key=str)}
    comp = {f"{a}|{s}": runs[(a, s)]["competence"] for (a, s) in runs}
    registers = {k: bool(v["readable"] and v["R_retry"] >= M.LN2) for k, v in comp.items()}
    res["competence"] = {"registers_retries": registers,
                         "dr2_competent": {k: bool(v["competent"]) for k, v in comp.items()},
                         "by_arm": {a: {"registers": sum(registers.get(f"{a}|{s}", False) for s in seeds),
                                        "dr2_competent": sum(comp[f"{a}|{s}"]["competent"] for s in seeds),
                                        "seeds": len(seeds)} for a in C.ARMS}}
    share = (sum(registers.values()) / len(runs)) if runs else 0.0
    res["competence"]["pooled_share_registering"] = share
    reading_ok = bool(runs) and share >= 0.5

    at = C.STOP_STEP
    g = lambda a, s, st=at, key="g": runs[(a, s)]["ckpt"].get(st, {}).get(key)      # noqa: E731
    q1 = t_summary([g("rm1", s) - g("rmh", s) for s in seeds])
    rd = reading(q1, q1.get("p")) if reading_ok else "no reading"
    res["primary"] = {"Q1_early": {**q1, "reading": rd, "margin": C.MARGIN}}

    sec = {}
    man = t_summary([g("rm1", s, key="g_twin") - g("rmh", s, key="g_twin") for s in seeds])
    sec["manipulation"] = {"summary": man, "passes": bool(man.get("p") is not None and man["p"] <= 0.05
                                                          and man["mean"] < 0)}
    sec["rm1_retry_minus_half_twin"] = t_summary([g("rm1", s) - 0.5 * g("rm1", s, key="g_twin") for s in seeds])
    sec["rm1_certain_minus_sighting_shift"] = t_summary(
        [runs[("rm1", s)]["certain"]["certain_al_neu"] - runs[("rm1", s)]["certain"]["sighting_al_neu"] for s in seeds])
    from scipy.stats import pearsonr, spearmanr, wilcoxon
    xs = [g("rm1", s, key="g_twin") for s in seeds]; ys = [g("rm1", s) for s in seeds]
    if len(seeds) >= 4 and np.std(xs) > 0 and np.std(ys) > 0:
        r_, p_ = pearsonr(xs, ys)
        sec["rm1_seed_corr_retry_twin"] = {"r": float(r_), "p": float(p_), "rho": float(spearmanr(xs, ys)[0])}
    else:
        sec["rm1_seed_corr_retry_twin"] = {"r": None}
    qv = [g("rm1", s) - g("rmh", s) for s in seeds]
    sec["Q1_robustness"] = {"median": float(np.median(qv)) if qv else None,
                            "n_below_0": int(sum(x < 0 for x in qv)),
                            "wilcoxon_p": float(wilcoxon(qv).pvalue) if len(qv) >= 6 and any(qv) else None}
    steps = sorted({st for r in runs.values() for st in r["ckpt"]})
    traj = {}
    for a in C.ARMS:
        traj[a] = {}
        for st in steps:
            rows = [runs[(a, s)]["ckpt"][st] for s in seeds if st in runs[(a, s)]["ckpt"]]
            if rows:
                traj[a][st] = {k: t_summary([r[k] for r in rows])
                               for k in ("g", "g_twin", "g_al_neu", "g_ot_neu", "R", "L_neutral")}
    sec["by_step"] = traj
    sec["difference_by_step"] = {st: t_summary([g("rm1", s, st) - g("rmh", s, st) for s in seeds
                                                if g("rm1", s, st) is not None and g("rmh", s, st) is not None])
                                 for st in steps}
    sec["scales"] = {a: {k: t_summary([runs[(a, s)]["scales_final"][k] for s in seeds])
                         for k in runs[(a, seeds[0])]["scales_final"]} for a in C.ARMS} if seeds else {}
    keys = ("E", "Ep", "flip_down_unsettled", "flip_up_unsettled", "G_retry", "Gp_retry", "G_locked", "G_carried",
            "G_elsewhere", "G_certain", "Gp_certain", "flip_down_certain", "R_retry", "R_locked", "R_carried",
            "R_elsewhere", "sighting_pred", "pal_certain", "pneu_certain")
    sec["dr_metrics"] = {a: {k: t_summary([runs[(a, s)]["dr_metrics"].get(k) for s in seeds]) for k in keys}
                         for a in C.ARMS}
    sec["certain_vs_sighting"] = {a: {k: t_summary([runs[(a, s)]["certain"][k] for s in seeds])
                                      for k in ("certain_al_neu", "sighting_al_neu", "certain_L_neutral",
                                                "sighting_L_neutral", "certain_alp_neup", "mix_pred_alp_neup")}
                                  for a in C.ARMS} if seeds else {}
    s3 = [s for s in seeds if ("r0", s) in runs]
    if s3:   # fuller version only: the uncoupled arm on the same seeds (secondary, descriptive)
        sec["r0"] = {"seeds": s3,
                     "rm1_minus_r0": t_summary([g("rm1", s) - g("r0", s) for s in s3]),
                     "rmh_minus_r0": t_summary([g("rmh", s) - g("r0", s) for s in s3]),
                     "r0_retry": t_summary([g("r0", s) for s in s3]),
                     "r0_twin": t_summary([g("r0", s, key="g_twin") for s in s3])}
        # per seed, least-squares slope of the retry effect on the open-twin effect across the three arms
        sl = []
        for s in s3:
            x = np.array([g(a, s, key="g_twin") for a in C.ARMS_FULL]); y = np.array([g(a, s) for a in C.ARMS_FULL])
            if x.std() > 0:
                sl.append(float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()))
        sec["r0"]["slope_retry_on_twin_across_arms"] = t_summary(sl)
    if exposure:
        lr = {}
        for a in C.ARMS:
            for s in seeds:
                c = exposure.get(f"{a}|{s}")
                if c and c.get("retry|aligned") and c.get("retry|other"):
                    lr[(a, s)] = math.log(c["retry|aligned"] / c["retry|other"])
        both = [s for s in seeds if ("rm1", s) in lr and ("rmh", s) in lr]
        d = [lr[("rm1", s)] - lr[("rmh", s)] for s in both]
        sec["exposure"] = {"rm1_minus_rmh_log_ratio": t_summary(d), "n": len(both)}
        if len(both) >= 4 and np.std(d) > 0:
            sec["exposure"]["corr_with_Q1"] = float(np.corrcoef(d, [g("rm1", s) - g("rmh", s) for s in both])[0, 1])
    if retrain:
        sec["retrain_reproduction"] = retrain
    res["secondary"] = sec
    res["predictions"] = score_predictions(res)
    row = outcome(res)
    res["outcome"] = {"row": row, "text": OUTCOMES[row]}
    res["per_run"] = {f"{a}|{s}": {"steps_trained": r["steps_trained"],
                                   "ckpt": {str(k): v for k, v in r["ckpt"].items()},
                                   "scales_final": r["scales_final"], "competence": r["competence"]}
                      for (a, s), r in runs.items()}
    return res


def retrain_compare(new_final: Path, stored_ckpt: Path, probes_path: Path) -> dict:
    """Descriptive: DR3's seed retrained here to step 156 against DR3's stored step-156 scores (failed-retry pairs)."""
    S = PH.probe_sets(probes_path)
    a, b = PH.read(new_final), PH.read(stored_ckpt)
    keys = [k for k in b if k in a]
    d = np.array([abs(a[k][0] - b[k][0]) for k in keys]) if keys else np.array([np.nan])
    ga, gb = PH.retry_block(a, S)["g"], PH.retry_block(b, S)["g"]
    return {"n_rows": len(keys), "median_abs": float(np.median(d)), "max_abs": float(np.max(d)),
            "g_new": ga, "g_stored": gb, "reproduces": bool(len(keys) and np.median(d) <= 0.25 and abs(ga - gb) <= 0.25)}


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) else str(x))


def report(res: dict) -> str:
    L = ["# DR3x early-stop test: automatic report (exploratory)", "",
         f"Seeds with both arms: {len(res['seeds_both_arms'])} ({res['seeds_both_arms']}); unusable runs: "
         f"{res['unusable'] or 'none'}.", "",
         f"Competence by arm: {res['competence']['by_arm']}; pooled share registering failed retries "
         f"{res['competence']['pooled_share_registering']:.2f}. Steps trained: {res['steps_trained']}.", "",
         f"Manipulation check (open-twin effect, rm1 minus rmh): mean "
         f"{fmt(res['secondary']['manipulation']['summary'].get('mean'))}, passes: "
         f"{res['secondary']['manipulation']['passes']}.", "",
         "## Primary contrast (margin 0.25 nats)", "",
         "| Contrast | Mean | 90% interval | 95% interval | d_z | p | Reading |", "|---|---|---|---|---|---|---|"]
    for q in C.PRIMARY:
        p = res["primary"][q]
        ci90 = p.get("ci90", [None, None]); ci95 = p.get("ci95", [None, None])
        L.append(f"| {q} | {fmt(p.get('mean'))} | {fmt(ci90[0])} to {fmt(ci90[1])} | {fmt(ci95[0])} to {fmt(ci95[1])} | "
                 f"{fmt(p.get('d_z'))} | {fmt(p.get('p'), 4)} | **{p['reading']}** |")
    L += ["", f"**Outcome {res['outcome']['row']}.** {res['outcome']['text']}", "", "## Predictions", ""]
    L += [f"- {k}: **{v}**" for k, v in res["predictions"].items()]
    L += ["", "## Settled-retry goal effect by step (nats; mean over seeds)", "",
          "| Step | rm1 retry | rm1 open twin | rmh retry | rmh open twin | rm1 minus rmh |", "|---|---|---|---|---|---|"]
    tr, dt = res["secondary"]["by_step"], res["secondary"]["difference_by_step"]
    for st in sorted(dt, key=int):
        a, b = tr.get("rm1", {}).get(st, {}), tr.get("rmh", {}).get(st, {})
        L.append(f"| {st} | {fmt(a.get('g', {}).get('mean'))} | {fmt(a.get('g_twin', {}).get('mean'))} | "
                 f"{fmt(b.get('g', {}).get('mean'))} | {fmt(b.get('g_twin', {}).get('mean'))} | {fmt(dt[st].get('mean'))} |")
    L += ["", "Probability, decision and calibration scales are in the metrics file (`secondary.scales`, "
          "`secondary.dr_metrics`).", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("smoke-gate"); s1.add_argument("run"); s1.add_argument("probes"); s1.add_argument("out")
    s1.add_argument("--stop", type=int, default=None)
    s2 = sub.add_parser("repro-gate"); s2.add_argument("new"); s2.add_argument("stored"); s2.add_argument("out")
    s3 = sub.add_parser("analyse"); s3.add_argument("root"); s3.add_argument("probes"); s3.add_argument("out_dir")
    s3.add_argument("--exposure", default=None)
    s3.add_argument("--retrain", default=None, help="JSON written by retrain-compare (descriptive)")
    s4 = sub.add_parser("retrain-compare"); s4.add_argument("new_final"); s4.add_argument("stored_ckpt")
    s4.add_argument("probes"); s4.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "smoke-gate":
        return smoke_gate(Path(a.run), Path(a.probes), Path(a.out), a.stop)
    if a.cmd == "repro-gate":
        return repro_gate(Path(a.new), Path(a.stored), Path(a.out))
    if a.cmd == "retrain-compare":
        r = retrain_compare(Path(a.new_final), Path(a.stored_ckpt), Path(a.probes))
        Path(a.out).write_text(json.dumps(r, indent=1)); print(json.dumps(r))
        return 0
    root = Path(a.root)
    end = root / "DRIVER_END"
    if not end.exists() or json.loads(end.read_text()).get("reason") not in ("complete", "time budget"):
        print("the training job has not ended normally: nothing computed")
        return 3
    exp = json.loads(Path(a.exposure).read_text()).get("per_unit") if a.exposure and Path(a.exposure).exists() else None
    rt = json.loads(Path(a.retrain).read_text()) if a.retrain and Path(a.retrain).exists() else None
    res = analyse(root, Path(a.probes), exp, rt)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "DR3x_metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    (out / "DR3x_report.md").write_text(report(res))
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n"
                   for n in ("DR3x_metrics.json", "DR3x_report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
