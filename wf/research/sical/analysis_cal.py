"""SIcal analysis: the reliability verdict for the candidate recipe and the exploratory diagnosis (SIcal design,
sections 5 to 7). Pure numpy/scipy; tested on CPU with planted runs (tests/research/test_sical.py).

Reads only what a run persists: competence.json (SI2's competence numbers) and scores_neU.jsonl (log-odds under the
neutral line of the uninformative template). It refuses any score row under another line. Unit of replication: one
training seed. Paired contrasts pair recipes at the same seed (same episodes, or for RT a superset of them, and the
same LoRA initialisation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.sical import competence_cal as CC
from wf.research.sical import probes_cal as PC
from wf.research.sical import recipes as RC

MARGIN = 0.02                 # every candidate seed at or above 0.90 + MARGIN, on F1 and on F2
PRED_CONF = 0.90              # one-sided prediction bound for a new seed's 1 - AUC (log scale), F1
MUE = 0.02                    # smallest change in AUC treated as useful in the exploratory readings
FLOOR = 1e-4                  # 1 - AUC is floored here before taking logs
# the twelve natural-arm AUCs already published (SI2_results.md, SI2c_results.md), on SI2's probe file; used only for
# the linkage check E6, never in the verdict
HISTORICAL = (0.947, 0.898, 0.913, 0.943, 0.848, 0.958, 0.954, 0.889, 0.916, 0.942, 0.896, 0.938)


# ------------------------------------------------------------------------------------------------ loading


def load_rows(path: Path) -> dict:
    """file -> probe_id -> log-odds under ne_U. Any other line is refused."""
    out = {}
    for x in open(path):
        r = json.loads(x)
        if r["line"] != CC.AUC_LINE:
            raise ValueError(f"score row under line {r['line']} in {path}: SIcal persists only {CC.AUC_LINE}")
        out.setdefault(r["file"], {})[r["probe_id"]] = r["L_first"]
    return out


def run_record(d: Path, probes: dict, recipe: str, seed: int, smoke: bool = False) -> dict:
    """Checks and numbers for one run folder. 'usable' is False for a run that is missing, unfinished, inconsistent or
    failed its equivalence check; such a run is listed, never imputed. Competence failures are NOT unusability."""
    j = lambda f: json.load(open(d / f)) if (d / f).exists() else None
    rec = {"recipe": recipe, "seed": seed, "dir": str(d), "problems": []}
    if not (d / "DONE").exists():
        rec["problems"].append("not finished")
        rec["usable"] = False
        return rec
    cfg, comp, tm = j("config.json") or {}, j("competence.json") or {}, j("train_meta.json") or {}
    if cfg.get("recipe") != recipe or cfg.get("seed") != seed or bool(cfg.get("smoke")) != smoke:
        rec["problems"].append("config does not match the folder")
    if tm.get("heldout_steps_in_training") != 0 or (tm.get("leak_check") or {}).get("heldout_settled") != 0:
        rec["problems"].append("held-out settlement in training text")
    try:
        rows = load_rows(d / "scores_neU.jsonl")
    except Exception as e:  # noqa: BLE001
        rec["problems"].append(f"score rows: {e}")
        rows = {}
    per = {}
    for f in PC.FILES:
        recs = probes[f] if not smoke else PC.subset(probes[f], RC.SMOKE["per_stratum"])
        Lu = rows.get(f, {})
        if set(Lu) != {r["probe_id"] for r in recs} or any(v is None for v in Lu.values()):
            rec["problems"].append(f"{f}: score rows incomplete")
            continue
        c = comp.get(f, {})
        a = CC.auc_file(recs, Lu)
        if not np.isclose(a, c.get("auc", np.nan), atol=1e-9):
            rec["problems"].append(f"{f}: AUC from rows differs from competence.json")
        per[f] = {"auc": a, "components": CC.components(recs, Lu), "median_mass": c.get("median_mass")}
    f1 = comp.get("F1", {})
    eq = f1.get("equivalence") or {}
    if not eq.get("pass"):
        rec["problems"].append("equivalence with SI2's scorer failed or missing")
    if "F1" in per:
        per["F1"].update(kl_ratio=f1.get("kl_ratio"), competent=f1.get("competent"))
    rec.update(files=per, equivalence=eq, val=j("val.json"), usable=not rec["problems"])
    if rec["usable"]:
        F1 = per["F1"]
        rec["si2_competent"] = bool(F1["competent"] and F1["kl_ratio"] <= CC.KL_SHARE and F1["auc"] >= CC.THRESHOLD)
        rec["mass_ok"] = bool(F1["median_mass"] is not None and F1["median_mass"] >= 0.90)
    return rec


def load(root: Path, probes: dict) -> dict:
    """(recipe, seed) -> run record, for every planned run (RC.SEEDS)."""
    return {(r, s): run_record(Path(root) / r / f"seed{s}", probes, r, s) for r in RC.RECIPES for s in RC.SEEDS[r]}


def load_probes(pdir: Path) -> dict:
    return {f: PC.load(Path(pdir) / f"comp_{f}.jsonl") for f in PC.FILES}


# ------------------------------------------------------------------------------------------------ statistics


def auc_of(rec: dict, f: str = "F1") -> float:
    return rec["files"][f]["auc"]


def lz(a) -> np.ndarray:
    return np.log(np.maximum(1.0 - np.asarray(a, float), FLOOR))


def pred_bound(aucs) -> dict:
    """One-sided PRED_CONF prediction bound for a new seed's 1 - AUC, from log(1 - AUC) ~ normal over seeds."""
    z = lz(aucs)
    n = z.size
    if n < 2:
        return {"n": int(n), "upper_1_minus_auc": float("nan"), "lower_auc": float("nan")}
    up = z.mean() + stats.t.ppf(PRED_CONF, n - 1) * z.std(ddof=1) * np.sqrt(1 + 1 / n)
    return {"n": int(n), "upper_1_minus_auc": float(np.exp(up)), "lower_auc": float(1 - np.exp(up))}


def ci(d, level: float = 0.90) -> dict:
    d = np.asarray(d, float)
    n = d.size
    if n < 2:
        return {"n": int(n), "mean": float(d.mean()) if n else float("nan"), "ci90": [float("nan")] * 2,
                "sd": float("nan")}
    se = d.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return {"n": int(n), "mean": float(d.mean()), "sd": float(d.std(ddof=1)),
            "ci90": [float(d.mean() - q * se), float(d.mean() + q * se)]}


def change_reading(c: dict, mue: float = MUE) -> str:
    if c["n"] < 2 or not np.isfinite(c["ci90"]).all():
        return "not determined (fewer than two pairs)"
    lo, hi = c["ci90"]
    if lo > 0:
        return "raises the AUC" + ("" if c["mean"] >= mue else " (mean below the useful size 0.02)")
    if hi < 0:
        return "lowers the AUC" + ("" if c["mean"] <= -mue else " (mean below the useful size 0.02)")
    if -mue < lo and hi < mue:
        return "no change of useful size (interval within 0.02)"
    return "not determined"


# ------------------------------------------------------------------------------------------------ the verdict


def criteria(f1, f2) -> tuple:
    """(margin met, prediction bound met, bound): every AUC at least 0.90 + MARGIN on F1 and on F2; the PRED_CONF
    prediction bound for a new seed's AUC on F1 at least 0.90."""
    pb = pred_bound(f1)
    margin_ok = bool(len(f1)) and bool(len(f2)) and min(f1) >= CC.THRESHOLD + MARGIN and min(f2) >= CC.THRESHOLD + MARGIN
    bound_ok = bool(np.isfinite(pb["lower_auc"]) and pb["lower_auc"] >= CC.THRESHOLD)
    return bool(margin_ok), bound_ok, pb


def verdict(runs: dict) -> dict:
    """The pre-specified primary: is the candidate recipe reliably competent on fresh seeds? First match wins:
      1 any usable candidate seed fails SI2's competence rule on F1 (KL ratio at most 0.5 and AUC at least 0.90) or
        has median readout mass below 0.90                     -> not reliable
      2 fewer than all six candidate runs usable               -> not determined
      3 every seed at least 0.92 on F1 and on F2, and the 90% prediction bound for a new seed's AUC on F1 at least
        0.90                                                   -> reliable
      4 otherwise                                              -> competent on every seed, not reliable at the margin
    """
    cand = [runs[(RC.CANDIDATE, s)] for s in RC.SEEDS[RC.CANDIDATE]]
    use = [r for r in cand if r["usable"]]
    fails = [r["seed"] for r in use if not (r["si2_competent"] and r["mass_ok"])]
    f1 = [auc_of(r, "F1") for r in use]
    f2 = [auc_of(r, "F2") for r in use]
    margin_ok, bound_ok, pb = criteria(f1, f2)
    n_all = len(RC.SEEDS[RC.CANDIDATE])
    if fails:
        r = (f"not reliable: {len(fails)} of {len(use)} usable fresh seeds fail SI2's competence rule "
             f"(seeds {', '.join(map(str, fails))})")
        key = "not_reliable"
    elif len(use) < n_all:
        r = f"not determined: only {len(use)} of the {n_all} candidate runs are usable"
        key = "not_determined"
    elif margin_ok and bound_ok:
        r = (f"reliable: all {n_all} fresh seeds competent by SI2's rule, every AUC at least 0.92 on both fresh files, "
             f"and the 90% prediction bound for a new seed's AUC is {pb['lower_auc']:.3f} (at least 0.90)")
        key = "reliable"
    else:
        why = []
        if not margin_ok:
            why.append(f"lowest AUC {min(f1):.3f} on F1 and {min(f2):.3f} on F2 (margin needs 0.92 on both)")
        if not bound_ok:
            why.append(f"prediction bound {pb['lower_auc']:.3f} (needs 0.90)")
        r = "competent on every fresh seed, but not reliable at the stated margin: " + "; ".join(why)
        key = "competent_not_reliable"
    return {"key": key, "reading": r, "recipe": RC.CANDIDATE, "seeds_usable": [x["seed"] for x in use],
            "seeds_not_usable": {x["seed"]: x["problems"] for x in cand if not x["usable"]}, "failing_seeds": fails,
            "auc_F1": f1, "auc_F2": f2, "prediction_bound": pb, "margin_ok": margin_ok, "bound_ok": bound_ok}


# ------------------------------------------------------------------------------------------------ exploratory


def _usable(runs, recipe):
    return {s: runs[(recipe, s)] for s in RC.SEEDS[recipe] if runs[(recipe, s)]["usable"]}


def summary(runs: dict) -> dict:
    out = {}
    for rp in RC.RECIPES:
        u = _usable(runs, rp)
        row = {"seeds": sorted(u), "n_planned": len(RC.SEEDS[rp])}
        for f in PC.FILES:
            a = [auc_of(r, f) for r in u.values()]
            row[f"auc_{f}"] = {"values": a, **ci(a), "min": float(min(a)) if a else float("nan"),
                               "n_at_or_above_090": int(sum(x >= CC.THRESHOLD for x in a))}
        row["kl_ratio_F1"] = [r["files"]["F1"]["kl_ratio"] for r in u.values()]
        row["competent_F1"] = int(sum(r["si2_competent"] for r in u.values()))
        row["gap_F1"] = ci([r["files"]["F1"]["components"]["gap_ulow_minus_failures"] for r in u.values()])
        row["failure_logodds_F1"] = ci([r["files"]["F1"]["components"]["mean_logodds_failures"] for r in u.values()])
        row["ulow_logodds_F1"] = ci([r["files"]["F1"]["components"]["mean_logodds"]["u_low"] for r in u.values()])
        sh = lambda key, k: ci([r["files"]["F1"]["components"][key][k] / max(r["files"]["F1"]["components"]["deficit"],
                                                                             1e-12) for r in u.values()])
        row["deficit_share_by_unsettled_F1"] = {s: sh("deficit_by_unsettled", s) for s in PC.POS}
        row["deficit_share_by_failure_F1"] = {t: sh("deficit_by_failure", t) for t in PC.NEG}
        row["val_loss"] = [((r.get("val") or {}).get("val_loss_per_token")) for r in u.values()]
        out[rp] = row
    return out


def paired(runs: dict, a: str, b: str) -> dict:
    ua, ub = _usable(runs, a), _usable(runs, b)
    seeds = sorted(set(ua) & set(ub))
    g = lambda f: ci([f(ua[s]) - f(ub[s]) for s in seeds])
    auc = g(lambda r: auc_of(r, "F1"))
    return {"seeds": seeds, "auc_F1": auc, "reading": change_reading(auc),
            "auc_F2": g(lambda r: auc_of(r, "F2")), "auc_S": g(lambda r: auc_of(r, "S")),
            "log_1_minus_auc_F1": g(lambda r: float(lz(auc_of(r, "F1")))),
            "gap_F1": g(lambda r: r["files"]["F1"]["components"]["gap_ulow_minus_failures"]),
            "failure_logodds_F1": g(lambda r: r["files"]["F1"]["components"]["mean_logodds_failures"])}


def hanley_mcneil_se(a: float, n_pos: int, n_neg: int) -> float:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)))


def files_component(runs: dict) -> dict:
    """Probe-file variation against seed variation. Per run, F2 - F1 and S - F1. The SD of a single file's AUC around
    the run's mean over files is estimated as SD(F2 - F1) / sqrt(2); the between-seed SD is the pooled within-recipe
    SD of F1 AUCs."""
    use = [r for r in runs.values() if r["usable"]]
    d21 = [auc_of(r, "F2") - auc_of(r, "F1") for r in use]
    dS1 = [auc_of(r, "S") - auc_of(r, "F1") for r in use]
    ss, df = 0.0, 0
    for rp in RC.RECIPES:
        a = [auc_of(r, "F1") for r in _usable(runs, rp).values()]
        if len(a) >= 2:
            ss += float(np.var(a, ddof=1)) * (len(a) - 1)
            df += len(a) - 1
    seed_sd = float(np.sqrt(ss / df)) if df else float("nan")
    file_sd = float(np.std(d21, ddof=1) / np.sqrt(2)) if len(d21) >= 2 else float("nan")
    ratio = file_sd / seed_sd if seed_sd and np.isfinite(seed_sd) and seed_sd > 0 else float("nan")
    if not np.isfinite(ratio):
        reading = "not determined"
    elif ratio < 0.5:
        reading = "probe-file variation is small next to seed variation (ratio below 0.5)"
    else:
        reading = "probe-file variation is comparable to seed variation (ratio at least 0.5)"
    a_mean = float(np.mean([auc_of(r, "F1") for r in use])) if use else float("nan")
    return {"F2_minus_F1": ci(d21), "S_minus_F1": ci(dS1), "file_sd": file_sd, "seed_sd_pooled": seed_sd,
            "ratio": ratio, "reading": reading,
            "hanley_mcneil_se_at_mean_auc": hanley_mcneil_se(a_mean, 1200, 600) if use else float("nan")}


def linkage(runs: dict) -> dict:
    """R0's AUC on SI2's own file (S) against the twelve published values (Welch interval)."""
    a = [auc_of(r, "S") for r in _usable(runs, "R0").values()]
    h = np.array(HISTORICAL)
    if len(a) < 2:
        return {"n": len(a), "reading": "not determined (fewer than two R0 runs)"}
    a = np.array(a)
    va, vh = a.var(ddof=1) / a.size, h.var(ddof=1) / h.size
    se = np.sqrt(va + vh)
    dfw = (va + vh) ** 2 / (va ** 2 / (a.size - 1) + vh ** 2 / (h.size - 1))
    q = stats.t.ppf(0.95, dfw)
    d = float(a.mean() - h.mean())
    lo, hi = d - q * se, d + q * se
    return {"n": int(a.size), "r0_mean": float(a.mean()), "historical_mean": float(h.mean()), "difference": d,
            "ci90": [float(lo), float(hi)],
            "reading": "consistent with the published values" if lo <= 0 <= hi else "differs from the published values"}


def correlations(runs: dict) -> dict:
    use = [r for r in runs.values() if r["usable"]]
    if len(use) < 3:
        return {"n": len(use)}
    a = np.array([auc_of(r, "F1") for r in use])
    g = np.array([r["files"]["F1"]["components"]["gap_ulow_minus_failures"] for r in use])
    fl = np.array([r["files"]["F1"]["components"]["mean_logodds_failures"] for r in use])
    out = {"n": len(use), "auc_vs_gap": float(np.corrcoef(a, g)[0, 1]),
           "auc_vs_failure_logodds": float(np.corrcoef(a, fl)[0, 1])}
    # the same seed under different recipes: does a seed that is low under one recipe stay low?
    for x, y in (("R0", "RT"), ("R0", "RL")):
        ux, uy = _usable(runs, x), _usable(runs, y)
        s = sorted(set(ux) & set(uy))
        if len(s) >= 3:
            out[f"within_seed_{x}_{y}"] = float(np.corrcoef([auc_of(ux[k], "F1") for k in s],
                                                            [auc_of(uy[k], "F1") for k in s])[0, 1])
    return out


def shortfall_readings(summ: dict) -> dict:
    out = {}
    for rp, row in summ.items():
        u = row["deficit_share_by_unsettled_F1"]["u_low"]["mean"]
        rt = row["deficit_share_by_failure_F1"]["retry"]["mean"]
        if not np.isfinite(u):
            out[rp] = "not determined"
            continue
        parts = ["the shortfall comes mainly from the lowest unsettled stratum (u_low)" if u >= 0.5 else
                 "the shortfall is not concentrated in the lowest unsettled stratum"]
        parts.append("and mainly from retry failures" if rt >= 0.5 else "and not mainly from retry failures")
        out[rp] = ", ".join(parts)
    return out


def analyse(root: Path, pdir: Path) -> dict:
    probes = load_probes(pdir)
    runs = load(root, probes)
    summ = summary(runs)
    return {"verdict": verdict(runs), "summary": summ,
            "length_RT_minus_R0": paired(runs, "RT", "R0"), "lr_RL_minus_R0": paired(runs, "RL", "R0"),
            "files": files_component(runs), "linkage": linkage(runs), "correlations": correlations(runs),
            "shortfall": shortfall_readings(summ),
            "runs": {f"{r}/seed{s}": {k: v for k, v in x.items() if k != "files"} | {
                "auc": {f: x["files"][f]["auc"] for f in x.get("files", {})},
                "kl_ratio_F1": (x.get("files", {}).get("F1") or {}).get("kl_ratio")} for (r, s), x in runs.items()}}
