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
SD_FLOOR = 0.30               # the bound's SD on the log(1 - AUC) scale is at least this (same-recipe published SD)
TARGET_Q = 0.95               # what "reliable" is meant to guarantee: a fresh seed passes 0.90 with probability >= 0.95
MUE = 0.02                    # smallest change in AUC treated as useful in the exploratory readings
FLOOR = 1e-4                  # 1 - AUC is floored here before taking logs
# the twelve natural-arm AUCs already published (SI2_results.md, SI2c_results.md), on SI2's probe file; used only to
# size the rule and, for SI2's own recipe (SI2's three seeds and SI2c's level L2), for the linkage check E6
HISTORICAL = (0.947, 0.898, 0.913, 0.943, 0.848, 0.958, 0.954, 0.889, 0.916, 0.942, 0.896, 0.938)
HISTORICAL_SAME_RECIPE = (0.947, 0.898, 0.913, 0.942, 0.896, 0.938)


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


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def run_record(d: Path, probes: dict, recipe: str, seed: int, smoke: bool = False, probe_sha: dict | None = None) -> dict:
    """Checks and numbers for one run folder. 'usable' is False for a run that is missing, unfinished, inconsistent or
    failed its equivalence check; such a run is listed, never imputed. Competence failures are NOT unusability."""
    rec = {"recipe": recipe, "seed": seed, "dir": str(d), "problems": []}

    def j(f):
        if not (d / f).exists():
            return None
        try:
            return json.load(open(d / f))
        except Exception:  # noqa: BLE001
            rec["problems"].append(f"unreadable {f}")
            return None
    if not (d / "DONE").exists():
        rec["problems"].append("not finished")
        rec["usable"] = False
        return rec
    cfg, comp, tm = j("config.json") or {}, j("competence.json") or {}, j("train_meta.json")
    if cfg.get("recipe") != recipe or cfg.get("seed") != seed or bool(cfg.get("smoke")) != smoke:
        rec["problems"].append("config does not match the folder")
    if probe_sha is not None and cfg.get("probe_sha") != probe_sha:
        rec["problems"].append("probe files differ from the ones analysed")
    if not isinstance(tm, dict) or "heldout_steps_in_training" not in tm:
        rec["problems"].append("training record missing")
    elif tm.get("heldout_steps_in_training") != 0 or (tm.get("leak_check") or {}).get("heldout_settled") != 0:
        rec["problems"].append("held-out settlement in training text")
    try:
        rows = load_rows(d / "scores_neU.jsonl")
    except Exception as e:  # noqa: BLE001
        rec["problems"].append(f"score rows: {e}")
        rows = {}
    if (d / "equiv_si2.jsonl").exists():
        try:
            if any(json.loads(x)["line"] != CC.AUC_LINE for x in open(d / "equiv_si2.jsonl")):
                rec["problems"].append("equivalence rows under another line")
        except Exception:  # noqa: BLE001
            rec["problems"].append("unreadable equiv_si2.jsonl")
    per = {}
    for f in PC.FILES:
        recs = probes[f] if not smoke else PC.subset(probes[f], RC.SMOKE["per_stratum"])
        Lu = rows.get(f, {})
        if set(Lu) != {r["probe_id"] for r in recs} or any(v is None for v in Lu.values()):
            rec["problems"].append(f"{f}: score rows incomplete")
            continue
        c = comp.get(f, {})
        a = CC.auc_file(recs, Lu)
        if not (_num(c.get("auc")) and np.isclose(a, c["auc"], atol=1e-9)):
            rec["problems"].append(f"{f}: AUC from rows differs from competence.json")
        per[f] = {"auc": a, "components": CC.components(recs, Lu), "median_mass": c.get("median_mass"),
                  "fail_L": {r["probe_id"]: Lu[r["probe_id"]] for r in recs if r["stratum"] in PC.NEG},
                  "boot_sd": boot_sd(recs, Lu) if f == "F1" else None}
    f1 = comp.get("F1", {})
    eq = f1.get("equivalence") or {}
    want_n = RC.SMOKE["equiv_n"] if smoke else RC.EQUIV_N
    if not eq.get("pass") or eq.get("n") != want_n:
        rec["problems"].append("equivalence with SI2's scorer failed, incomplete or missing")
    if not all(_num(f1.get(k)) for k in ("kl_ratio", "median_mass")) or not isinstance(f1.get("competent"), bool):
        rec["problems"].append("F1 competence numbers missing")
    if "F1" in per:
        per["F1"].update(kl_ratio=f1.get("kl_ratio"), competent=f1.get("competent"))
    val = j("val.json")
    rec.update(files=per, equivalence=eq, val=val, usable=not rec["problems"],
               val_loss=(val or {}).get("val_loss_per_token"),
               reloaded_bf16=bool(comp.get("scored_from_reloaded_bf16_adapter")),
               adapter_sha=comp.get("adapter_sha256"))
    if rec["usable"]:
        F1 = per["F1"]
        parts = {"kl": F1["kl_ratio"] <= CC.KL_SHARE, "auc": F1["auc"] >= CC.THRESHOLD,
                 "si2_rule": bool(F1["competent"]), "mass": F1["median_mass"] >= 0.90}
        rec["failed_parts"] = [k for k, ok in parts.items() if not ok]
        rec["si2_competent"] = bool(parts["kl"] and parts["auc"] and parts["si2_rule"])
        rec["mass_ok"] = bool(parts["mass"])
    return rec


def boot_sd(recs: list, Lu: dict, n_boot: int = 200, seed: int = 0) -> float:
    """SD of the AUC over resamplings of the probes within each stratum (the file-sampling SD of one run's AUC; the
    files share some histories, so this is a lower bound on file-to-file variation)."""
    rng = np.random.default_rng(seed)
    by = {s: np.array([1 / (1 + np.exp(-Lu[r["probe_id"]])) for r in recs if r["stratum"] == s]) for s in PC.POS + PC.NEG}
    out = []
    for _ in range(n_boot):
        bs = {s: v[rng.integers(0, v.size, v.size)] for s, v in by.items()}
        out.append(CC.auc(np.concatenate([bs[s] for s in PC.POS]), np.concatenate([bs[t] for t in PC.NEG])))
    return float(np.std(out, ddof=1))


def load(root: Path, probes: dict, probe_sha: dict | None = None) -> dict:
    """(recipe, seed) -> run record, for every planned run (RC.SEEDS). A record that cannot be built is unusable."""
    out = {}
    for r in RC.RECIPES:
        for s in RC.SEEDS[r]:
            try:
                out[(r, s)] = run_record(Path(root) / r / f"seed{s}", probes, r, s, probe_sha=probe_sha)
            except Exception as e:  # noqa: BLE001
                out[(r, s)] = {"recipe": r, "seed": s, "problems": [f"unreadable run: {e!r}"[:300]], "usable": False}
    return out


def load_probes(pdir: Path) -> dict:
    return {f: PC.load(Path(pdir) / f"comp_{f}.jsonl") for f in PC.FILES}


# ------------------------------------------------------------------------------------------------ statistics


def auc_of(rec: dict, f: str = "F1") -> float:
    return rec["files"][f]["auc"]


def lz(a) -> np.ndarray:
    return np.log(np.maximum(1.0 - np.asarray(a, float), FLOOR))


def pred_bound(aucs) -> dict:
    """One-sided PRED_CONF prediction bound for a new seed's 1 - AUC, from log(1 - AUC) ~ normal over seeds, with the
    SD floored at SD_FLOOR (six values estimate a spread poorly; methods review point 1)."""
    z = lz(aucs)
    n = z.size
    if n < 2:
        return {"n": int(n), "upper_1_minus_auc": float("nan"), "lower_auc": float("nan"), "sd_used": float("nan")}
    sd = max(float(z.std(ddof=1)), SD_FLOOR)
    up = z.mean() + stats.t.ppf(PRED_CONF, n - 1) * sd * np.sqrt(1 + 1 / n)
    return {"n": int(n), "upper_1_minus_auc": float(np.exp(up)), "lower_auc": float(1 - np.exp(up)),
            "sd_observed": float(z.std(ddof=1)), "sd_used": sd}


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


def criteria(f1, f2, s=None) -> tuple:
    """(margin met, prediction bound met, bound): every AUC at least 0.90 + MARGIN on F1 and on F2, and at least 0.90
    on SI2's own file S; the PRED_CONF prediction bound for a new seed's AUC on F1 at least 0.90."""
    pb = pred_bound(f1)
    margin_ok = bool(len(f1)) and bool(len(f2)) and min(f1) >= CC.THRESHOLD + MARGIN and min(f2) >= CC.THRESHOLD + MARGIN
    if s is not None:
        margin_ok = margin_ok and bool(len(s)) and min(s) >= CC.THRESHOLD
    bound_ok = bool(np.isfinite(pb["lower_auc"]) and pb["lower_auc"] >= CC.THRESHOLD)
    return bool(margin_ok), bound_ok, pb


def verdict(runs: dict) -> dict:
    """The pre-specified primary: is the candidate recipe reliably competent on fresh seeds? First match wins:
      1 any usable candidate seed fails SI2's competence rule on F1 (KL ratio at most 0.5 and AUC at least 0.90) or
        has median readout mass below 0.90                     -> not certified: a fresh seed fails SI2's rule
      2 fewer than all six candidate runs usable               -> not determined
      3 every seed at least 0.92 on F1 and on F2 and at least 0.90 on S, and the 90% prediction bound (SD floored)
        for a new seed's AUC on F1 at least 0.90               -> reliable (certified)
      4 otherwise                                              -> competent by SI2's rule on F1 on every seed, not
                                                                  certified at the stated margin
    """
    cand = [runs[(RC.CANDIDATE, s)] for s in RC.SEEDS[RC.CANDIDATE]]
    use = [r for r in cand if r["usable"]]
    fails = {r["seed"]: r["failed_parts"] for r in use if not (r["si2_competent"] and r["mass_ok"])}
    f1 = [auc_of(r, "F1") for r in use]
    f2 = [auc_of(r, "F2") for r in use]
    fs = [auc_of(r, "S") for r in use]
    margin_ok, bound_ok, pb = criteria(f1, f2, fs)
    n_all = len(RC.SEEDS[RC.CANDIDATE])
    if fails:
        r = (f"not certified: {len(fails)} of {len(use)} usable fresh seeds fail SI2's competence rule on F1 ("
             + "; ".join(f"seed {s}: {', '.join(p)}" for s, p in fails.items()) + ")")
        key = "not_reliable"
    elif len(use) < n_all:
        r = f"not determined: only {len(use)} of the {n_all} candidate runs are usable"
        key = "not_determined"
    elif margin_ok and bound_ok:
        r = (f"reliable (certified): all {n_all} fresh seeds competent by SI2's rule on F1, every AUC at least 0.92 on "
             f"both fresh files and at least 0.90 on SI2's file, and the 90% prediction bound for a new seed's AUC is "
             f"{pb['lower_auc']:.3f} (at least 0.90)")
        key = "reliable"
    else:
        why = []
        if not margin_ok:
            why.append(f"lowest AUC {min(f1):.3f} on F1, {min(f2):.3f} on F2 and {min(fs):.3f} on SI2's file (needs "
                       f"0.92, 0.92 and 0.90)")
        if not bound_ok:
            why.append(f"prediction bound {pb['lower_auc']:.3f} (needs 0.90)")
        r = "competent by SI2's rule on F1 on every fresh seed, but not certified at the stated margin: " + "; ".join(why)
        key = "competent_not_reliable"
    return {"key": key, "reading": r, "recipe": RC.CANDIDATE, "seeds_usable": [x["seed"] for x in use],
            "seeds_not_usable": {x["seed"]: x["problems"] for x in cand if not x["usable"]}, "failing_seeds": fails,
            "auc_F1": f1, "auc_F2": f2, "auc_S": fs, "prediction_bound": pb, "margin_ok": margin_ok,
            "bound_ok": bound_ok, "target_q": TARGET_Q}


# ------------------------------------------------------------------------------------------------ exploratory


def _usable(runs, recipe):
    return {s: runs[(recipe, s)] for s in RC.SEEDS[recipe] if runs[(recipe, s)]["usable"]}


def summary(runs: dict, probes_f1: list | None = None) -> dict:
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
        def share(num):
            v = []
            for r in u.values():
                c = r["files"]["F1"]["components"]
                v.append(num(c) / c["deficit"] if c["deficit"] > 0 else float("nan"))
            kept = [x for x in v if np.isfinite(x)]
            return {**ci(kept), "seeds_without_shortfall": len(v) - len(kept)}
        row["deficit_share_by_unsettled_F1"] = {s: share(lambda c, s=s: c["deficit_by_unsettled"][s]) for s in PC.POS}
        row["deficit_share_by_failure_F1"] = {t: share(lambda c, t=t: c["deficit_by_failure"][t]) for t in PC.NEG}
        row["deficit_share_ulow_split_F1"] = {k: share(lambda c, k=k: c["ulow_split"][k]["deficit"])
                                              for k in ("below_0.01", "0.01_and_above")}
        row["failure_logodds_q90_F1"] = ci([r["files"]["F1"]["components"]["failure_logodds_q90"] for r in u.values()])
        row["failure_probe_consistency_F1"] = probe_consistency(list(u.values()), probes_f1)
        row["val_loss"] = [r.get("val_loss") for r in u.values()]
        out[rp] = row
    return out


def probe_consistency(recs: list, probes_f1: list | None = None) -> float:
    """Mean pairwise correlation, over seeds of one recipe, of the failures' log-odds probe by probe (F1), WITHIN
    failure kind (each seed's log-odds centred on its kind's mean, so differences between kinds do not count;
    confirming review point 2). High: the same failure probes sit high in every seed; low: it changes with the seed.
    Descriptive."""
    if len(recs) < 2:
        return float("nan")
    ids = sorted(recs[0]["files"]["F1"]["fail_L"])
    X = np.array([[r["files"]["F1"]["fail_L"][i] for i in ids] for r in recs])
    if probes_f1 is not None:
        kind = {r["probe_id"]: r["stratum"] for r in probes_f1}
        k = np.array([kind[i] for i in ids])
        for t in set(k):
            X[:, k == t] -= X[:, k == t].mean(axis=1, keepdims=True)
    c = np.corrcoef(X)
    return float(c[np.triu_indices(len(recs), 1)].mean())


def paired(runs: dict, a: str, b: str) -> dict:
    ua, ub = _usable(runs, a), _usable(runs, b)
    seeds = sorted(set(ua) & set(ub))
    g = lambda f: ci([f(ua[s]) - f(ub[s]) for s in seeds])
    auc = g(lambda r: auc_of(r, "F1"))
    return {"seeds": seeds, "auc_F1": auc, "reading": change_reading(auc),
            "auc_F2": g(lambda r: auc_of(r, "F2")), "auc_S": g(lambda r: auc_of(r, "S")),
            "log_1_minus_auc_F1": g(lambda r: float(lz(auc_of(r, "F1")))),
            "gap_F1": g(lambda r: r["files"]["F1"]["components"]["gap_ulow_minus_failures"]),
            "failure_logodds_F1": g(lambda r: r["files"]["F1"]["components"]["mean_logodds_failures"]),
            "failure_logodds_q90_F1": g(lambda r: r["files"]["F1"]["components"]["failure_logodds_q90"]),
            "ulow_logodds_F1": g(lambda r: r["files"]["F1"]["components"]["mean_logodds"]["u_low"])}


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
    boot = float(np.mean([r["files"]["F1"]["boot_sd"] for r in use])) if use else float("nan")
    return {"F2_minus_F1": ci(d21), "S_minus_F1": ci(dS1), "file_sd": file_sd, "seed_sd_pooled": seed_sd,
            "ratio": ratio, "reading": reading + " (descriptive; point estimates)", "bootstrap_sd_F1_mean": boot,
            "hanley_mcneil_se_at_mean_auc": hanley_mcneil_se(a_mean, 1200, 600) if use else float("nan")}


def linkage(runs: dict) -> dict:
    """R0's AUC on SI2's own file (S) against the six published values of the same recipe (SI2's three seeds and SI2c's
    level L2), Welch interval. Three-way reading with the margin MUE."""
    a = [auc_of(r, "S") for r in _usable(runs, "R0").values()]
    h = np.array(HISTORICAL_SAME_RECIPE)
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
            "reading": ("differs from the published values" if (lo > 0 or hi < 0) else
                        "reproduces the published values within 0.02" if (-MUE < lo and hi < MUE) else "not determined")}


def correlations(runs: dict) -> dict:
    use = [r for r in runs.values() if r["usable"]]
    if len(use) < 3:
        return {"n": len(use)}
    a = np.array([auc_of(r, "F1") for r in use])
    g = np.array([r["files"]["F1"]["components"]["gap_ulow_minus_failures"] for r in use])
    fl = np.array([r["files"]["F1"]["components"]["mean_logodds_failures"] for r in use])
    odd = [auc_of(r, "F1") for r in use if r["seed"] % 2]
    even = [auc_of(r, "F1") for r in use if not r["seed"] % 2]
    sd0 = lambda x: float(np.std(x)) > 0
    cor = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if sd0(x) and sd0(y) else float("nan")
    out = {"n": len(use), "auc_vs_gap": cor(a, g), "auc_by_parity": {"odd": ci(odd), "even": ci(even)},
           "auc_vs_failure_logodds": cor(a, fl)}
    # the same seed under different recipes: does a seed that is low under one recipe stay low?
    for x, y in (("R0", "RT"), ("R0", "RL")):
        ux, uy = _usable(runs, x), _usable(runs, y)
        s = sorted(set(ux) & set(uy))
        if len(s) >= 3:
            out[f"within_seed_{x}_{y}"] = cor(np.array([auc_of(ux[k], "F1") for k in s]),
                                              np.array([auc_of(uy[k], "F1") for k in s]))
    return out


def shortfall_readings(summ: dict) -> dict:
    """Where the shortfall sits (never its cause). The u_low share is expected to be high for any model (u_mid and
    u_high sit far above the failures), so it is reported, not read as evidence for an account."""
    out = {}
    for rp, row in summ.items():
        u = row["deficit_share_by_unsettled_F1"]["u_low"]["mean"]
        rt = row["deficit_share_by_failure_F1"]["retry"]["mean"]
        lo = row["deficit_share_ulow_split_F1"]["below_0.01"]["mean"]
        if not (np.isfinite(u) and np.isfinite(rt)):
            out[rp] = "not determined (no shortfall or no usable run)"
            continue
        parts = [f"u_low holds {u:.0%} of the shortfall ({lo:.0%} from u_low probes whose exact probability is below "
                 f"0.01)" if np.isfinite(lo) else f"u_low holds {u:.0%} of the shortfall"]
        parts.append("retry failures hold at least half (out of proportion to their third of the failures)" if rt >= 0.5
                     else "retry failures hold less than half")
        out[rp] = "; ".join(parts) + "; where the shortfall sits, cause not identified"
    return out


def probe_shas(pdir: Path) -> dict:
    import hashlib
    return {f: hashlib.sha256((Path(pdir) / f"comp_{f}.jsonl").read_bytes()).hexdigest() for f in PC.FILES}


def analyse(root: Path, pdir: Path) -> dict:
    probes = load_probes(pdir)
    runs = load(root, probes, probe_shas(pdir))
    summ = summary(runs, probes["F1"])
    return {"verdict": verdict(runs), "summary": summ,
            "length_RT_minus_R0": paired(runs, "RT", "R0"), "lr_RL_minus_R0": paired(runs, "RL", "R0"),
            "files": files_component(runs), "linkage": linkage(runs), "correlations": correlations(runs),
            "shortfall": shortfall_readings(summ),
            "runs": {f"{r}/seed{s}": {k: v for k, v in x.items() if k not in ("files", "val")} | {
                "auc": {f: x["files"][f]["auc"] for f in x.get("files", {})},
                "median_mass": {f: x["files"][f]["median_mass"] for f in x.get("files", {})},
                "kl_ratio_F1": (x.get("files", {}).get("F1") or {}).get("kl_ratio")} for (r, s), x in runs.items()}}
