"""Analysis of PB-E3A, the matched-exploration test of the source-posterior account (notes/research/PB_E3A_design.md,
sections 4 to 7). CPU, under a minute.

    python scripts/research/pb_e3a_analysis.py --e3a E3A_ROOT --tld TLD_ROOT/runs/OLMo-2-0425-1B \
        --b2 B2_ROOT/runs/OLMo-2-0425-1B --probes B2_ROOT/probes/probes.jsonl \
        --b2-analysis B2_CODE/scripts/research/B2_analysis.py --expect-commit <freeze tag's commit> --outdir OUT [--final]

Run on the laptop on the copied-off data (CPU, under a minute; no cluster job, design section 9).

E3A_ROOT holds runs/OLMo-2-0425-1B/<gen>/<arm>/seed<k>/ and anchor/OLMo-2-0425-1B/LR1/M10/seed3/. The analysis refuses
to compute anything unless all 72 main runs carry DONE, or --final is given (the decision that no more training follows;
with fewer than 72 runs it also needs a line naming --final in notes/research/PB_E3A_deviations.md). It refuses as well
if B2_analysis.py or TLD's theory_lowdose_analysis.py is not the frozen file (SHA-256), if any finished run of this study
was not produced under the expected PB-E3A commit and B2's commit 611b4ea with clean trees (provenance files), or if a
comparator (TLD M10, B2 S and P, 12 seeds per world) is missing or not from B2's commit. It appends a record to
E3A_ROOT/ANALYSED.

Per run, the excess E is TLD's (B's): the mean over the uncertain `int` probes of the run's world of the model's log-odds
under the task line naming the queried object minus under the line naming the other one, minus the exact interventional
difference (TLD's functions unsettled and run_excess, imported; a stratum is a subset of those probes). Per seed and
world, R = (E_M10m - E_S5) / (E_P5 - E_S5), with this study's own pure arms of that seed and world. Per seed, the mean of
the two worlds; then the mean over seeds with TLD's 95% t interval (t_ci, imported).

Competence is B2's rule (B2_analysis.competence_metrics and competence, imported from B2's frozen checkout): an
unreadable run is removed; every run is marked as having learned the dynamics or not; if fewer than half of the valid
runs of any of the three arms learned the dynamics, no test carries a reading (estimates are still printed). A run whose
share of random steps in its training data is not 0.50 +- 0.01 is not the arm defined and is removed (data check).

Predictions are read from the pushed PB-E3.0 record (notes/research/PB_E3_analysis/predictions.json, SHA-256 checked);
nothing is recomputed. The on-policy readings (design section 5, E1 and E2) read their exact values from the pushed
PB-E3-OP0 files (notes/research/PB_E3_analysis/OP0/predictions_op0.json and tld_onpolicy_observed.json, branch
research/PB-E3 at d13198d, SHA-256 checked); nothing is recomputed there either.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pb_e3a_arms as EA  # noqa: E402
import theory_lowdose_analysis as TLA  # noqa: E402  (TLD, unchanged; SHA-256 checked in analyse)
from theory_lowdose_analysis import relative, run_excess, t_ci, unsettled  # noqa: E402,F401  (TLD, unchanged)

BASE = "OLMo-2-0425-1B"
PROBES_SHA = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
PREDICTIONS_SHA = "a3d92a87279a4cbc15319f86c593fbcce09b1bc75a9e06e50e3d2dedc665e8c8"
PREDICTIONS_DEFAULT = HERE.parents[1] / "notes/research/PB_E3_analysis/predictions.json"
DEVIATIONS_DEFAULT = HERE.parents[1] / "notes/research/PB_E3A_deviations.md"
B2_ANALYSIS_SHA = "32bb4d4c2de270d4af61261f06e9050d72e923bb57e4c20a329dd0b1a9ad2bbc"   # B2_analysis.py at B2's tag
TLD_ANALYSIS_SHA = "6b96b469350612446e2dff3023a19e5f8219e69644f68409a7c3b30960737ae8"  # theory_lowdose_analysis.py, TLD's tag
B2_COMMIT = "611b4ea2e5dfce76b54e882acbf3ebae71ca899a"                                 # research-B2-design-frozen-2026-12-11
N_PER_ARM = 24                # main runs per arm (12 seeds x 2 worlds)
ANCHOR_TOL = {"val_loss": 1e-3, "excess_nats": 0.02}   # reported only if the anchor did not run on an H100 (deviation)
MIN_SEEDS = 8                 # seeds with all three arms valid in both worlds; fewer: "not computed"
EXPLORE_TOL = 0.01            # training data: share of random steps must be 0.50 within this
DENOM_MIN = 1e-9              # TLD's guard on the denominator
STRATA = ("overall", "len1to5", "len0", "len1", "len2", "len3", "len4", "len5")
# On-policy readings (design section 5, E1 and E2), from the pushed PB-E3-OP0 files (research/PB-E3, d13198d)
OP0_PRED_SHA = "5da09b76e98bc2625897fa0e2063f609372f02652ed42122e6c33e0e1ca55ada"     # OP0/predictions_op0.json
OP0_TLDOBS_SHA = "c0a6927bb41adca61ce3537ad9b32723a13f07bdcd18c66eb90d380bf7f3fa93"   # OP0/tld_onpolicy_observed.json
OP0_PRED_DEFAULT = HERE.parents[1] / "notes/research/PB_E3_analysis/OP0/predictions_op0.json"
OP0_TLDOBS_DEFAULT = HERE.parents[1] / "notes/research/PB_E3_analysis/OP0/tld_onpolicy_observed.json"
ONPOL = {"onpol_P": "B2_onpol_P", "onpol_S": "B2_onpol_S", "onpol_PR": "B2_onpol_PR"}   # probe-file set -> OP0 name
E2_SETS = ("onpol_P", "onpol_S", "onpol_PR", "B2_mix")
E2_MARGIN = 0.25              # nats; the project's equivalence margin
E2_ALPHA = 0.05               # Holm over the four E2 sets, a family separate from the primary's


# ------------------------------------------------------------------------------------------------ inputs

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_b2_analysis(path: Path):
    """B2's frozen analysis module (competence rule); refused unless it is the file at B2's tag."""
    if sha256(path) != B2_ANALYSIS_SHA:
        raise SystemExit(f"{path}: SHA-256 is not B2_analysis.py at B2's tag ({B2_ANALYSIS_SHA[:8]}...)")
    spec = importlib.util.spec_from_file_location("B2_analysis_frozen", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def predictions(path: Path) -> dict:
    """The pushed record's exact values (PB_E3_prediction_record.md section 2); not recomputed."""
    if sha256(path) != PREDICTIONS_SHA:
        raise SystemExit(f"{path}: SHA-256 is not the pushed record's ({PREDICTIONS_SHA[:8]}...)")
    d = json.load(open(path))
    m, t = d["R_pooled"]["a_matched_ep10_e0.5"], d["R_pooled"]["TLD_ep10"]
    return {"H_SP": {"overall": m["overall"], "len1to5": m["len1to5"]},
            "H_scaled": {"overall": t["overall"], "len1to5": t["len1to5"]},
            "H_linear": {"overall": EA.ETA, "len1to5": EA.ETA},
            "diff_TLD_minus_E3A": {"H_SP": t["overall"] - m["overall"], "H_scaled": 0.0, "H_linear": 0.0,
                                   "H_SP_len1to5": t["len1to5"] - m["len1to5"]},
            "per_world_H_SP": {g: d["worlds"][g]["R"]["a_matched_ep10_e0.5"] for g in EA.GENS},
            "per_world_TLD": {g: d["worlds"][g]["R"]["TLD_ep10"] for g in EA.GENS},
            "by_length_H_SP": {k: m[k] for k in m if k.startswith("len") and k != "len1to5"}}


def load_probes(path: Path) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["probe_id"]] = r
    return out


def strata_ids(probes_path: Path, probes: dict, gen: str) -> tuple[dict, dict]:
    """TLD's interventional differences for the world's uncertain int probes (TLD's `unsettled`, imported), and the
    probe ids of each stratum (by history length)."""
    d_int = unsettled(probes_path, gen)
    hl = {pid: probes[pid]["hist_len"] for pid in d_int}
    st = {"overall": set(d_int), "len1to5": {p for p, h in hl.items() if 1 <= h <= 5}}
    for k in range(6):
        st[f"len{k}"] = {p for p, h in hl.items() if h == k}
    return d_int, st


def op0_predictions(pred_path: Path, obs_path: Path) -> dict:
    """Exact on-policy values from the pushed PB-E3-OP0 files (record section 4 block); SHA-256 checked, not
    recomputed. E2 values are excesses over the matched same-information learner S5 (exactly 0 up to rounding)."""
    if sha256(pred_path) != OP0_PRED_SHA:
        raise SystemExit(f"{pred_path}: SHA-256 is not the pushed OP0 predictions file ({OP0_PRED_SHA[:8]}...)")
    if sha256(obs_path) != OP0_TLDOBS_SHA:
        raise SystemExit(f"{obs_path}: SHA-256 is not the pushed OP0 TLD-observed file ({OP0_TLDOBS_SHA[:8]}...)")
    d, o = json.load(open(pred_path)), json.load(open(obs_path))
    names = dict(ONPOL, B2_mix="B2_mix")
    e2 = {}
    for k in E2_SETS:
        me = d["sets"][names[k]]["mean_excess_nats"]
        e2[k] = {src: {g: {st: me[g][src][st] - me[g]["S5"][st] for st in ("overall", "len1to5")} for g in EA.GENS}
                 for src in ("ep10m", "step10m")}
    sp = d["sets"]["B2_onpol_P"]
    den = sp["denominator_nats"]
    e1 = {"H_SP": sp["R_pooled"]["ep10m"]["overall"],
          "H_SP_per_world": {g: sp["R"][g]["ep10m"]["overall"] for g in EA.GENS},
          "H_scaled_exact": sp["R_pooled"]["ep10"]["overall"],
          "H_scaled_empirical_TLD_observed": o["sets"]["B2_onpol_P"]["overall"]["observed_R"]["mean"],
          "H_linear": EA.ETA,
          "D_H_SP": sp["E3A"]["overall"]["H-SP_D"], "D_rivals": 0.0,
          "exact_denominator_nats": {g: {"matched": den[g]["matched"]["overall"], "TLD": den[g]["TLD"]["overall"]}
                                     for g in EA.GENS}}
    return {"alpha_B2mix": d["alpha_B2mix"], "E1_onpol_P": e1, "E2": e2,
            "sha256": {"predictions_op0.json": OP0_PRED_SHA, "tld_onpolicy_observed.json": OP0_TLDOBS_SHA}}


def onpol_sets(probes: dict, gen: str, alpha: dict) -> dict:
    """B2's stored on-policy sets of one world, uncertain probes only: probe id -> (interventional difference, weight,
    history length). The difference is TLD's (TLD's logit of the stored interventional probabilities, as `unsettled`
    computes it for the int set). B2-mix is onpol_P and onpol_S with weights alpha/200 and (1 - alpha)/200 (OP0
    record section 1)."""
    out = {}
    for k in ONPOL:
        out[k] = {pid: (TLA.logit(p["cues"]["aligned"]["ref"]["int"]) - TLA.logit(p["cues"]["other"]["ref"]["int"]),
                        1.0, p["hist_len"])
                  for pid, p in probes.items() if p["gen"] == gen and p["set"] == k and not p["determined"]}
    out["B2_mix"] = {**{pid: (v[0], alpha[gen] / 200.0, v[2]) for pid, v in out["onpol_P"].items()},
                     **{pid: (v[0], (1 - alpha[gen]) / 200.0, v[2]) for pid, v in out["onpol_S"].items()}}
    return out


def onpol_excess(rows: list, onw: dict) -> dict:
    """Weighted mean excess per on-policy set and stratum (overall, len1to5); None where no probe was scored."""
    L = {}
    for r in rows:
        if r.get("tag_mode", "none") == "none":
            L[(r["probe_id"], r["role"])] = float(r["L_full"])
    out = {}
    for k, ids in onw.items():
        out[k] = {}
        for st in ("overall", "len1to5"):
            num = den = 0.0
            for pid, (dint, w, hl) in ids.items():
                if st == "len1to5" and not 1 <= hl <= 5:
                    continue
                if (pid, "aligned") in L and (pid, "other") in L:
                    num += w * (L[(pid, "aligned")] - L[(pid, "other")] - dint)
                    den += w
            out[k][st] = num / den if den > 0 else None
    return out


def read_scores(path: Path) -> list:
    rows = []
    if path.exists():
        for line in open(path):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def excess_by_stratum(rows: list, d_int: dict, st: dict) -> dict:
    """TLD's run_excess for every stratum at once (rows read once; same filter, same mean)."""
    L = {}
    for r in rows:
        if r.get("tag_mode", "none") == "none" and r["probe_id"] in d_int:
            L[(r["probe_id"], r["role"])] = float(r["L_full"])
    out = {}
    for name, ids in st.items():
        ex = [L[(p, "aligned")] - L[(p, "other")] - d_int[p] for p in ids if (p, "aligned") in L and (p, "other") in L]
        out[name] = float(np.mean(ex)) if ex else None
    return out


# ------------------------------------------------------------------------------------------------ runs

def _json(p: Path):
    try:
        return json.load(open(p)) if p.exists() else None
    except (OSError, ValueError):
        return None


def provenance_problems(d: Path, gen: str, arm: str, seed: int, expect_commit: str | None) -> list:
    """Reasons why a finished run is not one of this study's (expect_commit given) or not a B2-code comparator
    (expect_commit None). Empty list: provenance is as required."""
    bad = []
    cfg, rm, tm = _json(d / "config.json"), _json(d / "run_meta.json"), _json(d / "train_meta.json")
    if cfg is None or rm is None or tm is None:
        return [f"{d}: config.json, run_meta.json or train_meta.json missing or unreadable"]
    if expect_commit is not None:
        pv = _json(d / "e3a_provenance.json")
        if pv is None:
            bad.append(f"{d}: e3a_provenance.json missing")
        else:
            if pv.get("pb_e3a_commit") != expect_commit:
                bad.append(f"{d}: PB-E3A commit {pv.get('pb_e3a_commit')} is not the freeze tag's {expect_commit}")
            if pv.get("pb_e3a_dirty") is not False:
                bad.append(f"{d}: PB-E3A checkout was not clean (pb_e3a_dirty={pv.get('pb_e3a_dirty')})")
    if cfg.get("git_commit") != B2_COMMIT:
        bad.append(f"{d}: config git_commit {cfg.get('git_commit')} is not B2's {B2_COMMIT[:7]}")
    if rm.get("git_commit") != B2_COMMIT:
        bad.append(f"{d}: run_meta git_commit {rm.get('git_commit')} is not B2's {B2_COMMIT[:7]}")
    if rm.get("git_dirty") is not False:
        bad.append(f"{d}: B2 checkout was not clean (git_dirty={rm.get('git_dirty')})")
    if (cfg.get("arm"), cfg.get("gen"), cfg.get("seed")) != (arm, gen, seed):
        bad.append(f"{d}: config arm/gen/seed {(cfg.get('arm'), cfg.get('gen'), cfg.get('seed'))} != folder's "
                   f"{(arm, gen, seed)}")
    if cfg.get("probes_sha") != PROBES_SHA or (rm.get("inputs") or {}).get("probes") != PROBES_SHA:
        bad.append(f"{d}: probe hash is not B2's frozen probe file")
    if (rm.get("inputs") or {}).get("data_sha") != tm.get("data_sha"):
        bad.append(f"{d}: run_meta data_sha differs from train_meta data_sha")
    return bad


def run_record(d: Path, probes: dict, d_int: dict, st: dict, B2A, main_arm: bool, onw: dict | None = None) -> dict:
    done = (d / "DONE").exists()
    rows = read_scores(d / "scores_final.jsonl") if done else []
    m = B2A.competence_metrics(rows, probes) if rows else None
    comp = B2A.competence(m, done)
    rec = {"done": done, "competence": comp, "competence_metrics": m}
    tm = d / "train_meta.json"
    if tm.exists():
        t = json.load(open(tm))
        rec["informed_share"] = t.get("informed_share")
        rec["data_sha"] = t.get("data_sha")
    if (d / "val.json").exists():
        rec["val_loss"] = json.load(open(d / "val.json")).get("val_loss_per_token")
    rec["gpu"] = (_json(d / "run_meta.json") or {}).get("gpu")
    valid = comp["valid"]
    if main_arm and valid:
        sh = rec.get("informed_share")
        if sh is None or abs((1 - sh) - EA.MATCHED_EPS) > EXPLORE_TOL:
            valid = False
            comp["reasons"] = comp["reasons"] + [f"share of random steps {None if sh is None else 1 - sh} "
                                                 f"not {EA.MATCHED_EPS} +- {EXPLORE_TOL}"]
    rec["valid"] = valid
    rec["competent"] = bool(valid and comp["competent"])
    # comparator runs of TLD and B2 are read as TLD read them (no validity filter); main runs only when valid
    rec["E"] = excess_by_stratum(rows, d_int, st) if rows and (valid or not main_arm) else None
    rec["E_on"] = onpol_excess(rows, onw) if onw is not None and rec["E"] is not None else None
    return rec


def collect(root: Path, arms, seeds, probes, worlds, B2A, main_arm: bool, onpol: dict | None = None) -> dict:
    out = {}
    for g in EA.GENS:
        d_int, st = worlds[g]
        for a in arms:
            for s in seeds:
                d = root / g / a / f"seed{s}"
                if d.exists() or main_arm:
                    out[(g, a, s)] = run_record(d, probes, d_int, st, B2A, main_arm,
                                                onpol[g] if onpol is not None else None)
    return out


# ------------------------------------------------------------------------------------------------ readings

def reading3(ci: dict, sp: float, scaled: float, linear: float, precision: bool = True) -> str:
    """TLD's form with three predictions: supported if the interval contains that value and excludes the others, and
    (precision condition, design section 5) its half-width is below half the distance from that value to the nearest
    rival; a contained value that fails the precision condition reads "not determined (imprecise ...)". precision=False
    gives the plain containment rule (used only by the power simulation)."""
    pred = {"source posterior (H-SP)": sp, "H-scaled": scaled, "H-linear": linear}
    inside = {k: ci["lo"] <= v <= ci["hi"] for k, v in pred.items()}
    n_in = sum(inside.values())
    if n_in == 0:
        lo_all, hi_all = min(pred.values()), max(pred.values())
        where = ("below all three" if ci["hi"] < lo_all else "above all three" if ci["lo"] > hi_all
                 else "between the predictions")
        return f"neither prediction ({where})"
    if n_in == 1:
        name = next(k for k, v in inside.items() if v)
        gap = min(abs(pred[name] - v) for k, v in pred.items() if k != name) / 2
        hw = (ci["hi"] - ci["lo"]) / 2
        if precision and not hw < gap:
            return f"not determined (imprecise: contains only {name}, half-width {hw:.3f} not below {gap:.3f})"
        return f"{name} supported"
    return "not determined (contains " + " and ".join(k for k, v in inside.items() if v) + ")"


def reading_diff(ci: dict, sp: float, precision: bool = True) -> str:
    """Seed-paired difference TLD M10 minus E3A M10m, read only for H-SP (predicts sp) against H-scaled (predicts 0).
    It is not a test of H-linear: given TLD's observed R (0.442), H-linear implies about 0.34 (design section 5).
    Precision condition (as for the primary): either determinate reading also needs the interval's half-width below
    half the gap between the two predictions (|sp| / 2, about 0.082); otherwise "not determined (imprecise ...)", which
    cannot upgrade an H-SP support. precision=False gives the plain containment rule (power simulation only)."""
    in_sp, in_0 = ci["lo"] <= sp <= ci["hi"], ci["lo"] <= 0.0 <= ci["hi"]
    hw, gap = (ci["hi"] - ci["lo"]) / 2, abs(sp) / 2
    if (in_sp != in_0) and precision and not hw < gap:
        which = "the source posterior's value" if in_sp else "0 (H-scaled)"
        return f"not determined (imprecise: contains only {which}, half-width {hw:.3f} not below {gap:.3f})"
    if in_sp and not in_0:
        return "difference as the source posterior predicts"
    if in_0 and not in_sp:
        return "no difference (as H-scaled predicts)"
    if not in_sp and not in_0:
        return "neither prediction"
    return "not determined"


SP_SUPPORTED = "source posterior (H-SP) supported"


def combined_claim(primary: str, diff: str) -> str:
    """The study's claim (design section 5, "Claim"): the primary alone decides which account is supported; the paired
    difference can only add, to an H-SP support, that the value moved with the pair of players. When it disagrees with
    the primary, the claim stays the primary's, is never upgraded, and the disagreement is stated."""
    if primary == SP_SUPPORTED:
        if diff == "difference as the source posterior predicts":
            return "H-SP supported: the value matches and moved with the pair of players (paired difference agrees)"
        if diff.startswith("no difference"):
            return ("H-SP supported (the value matches); DISAGREEMENT: the paired difference reads no difference, "
                    "so the move with the pair is not established")
        return f"H-SP supported (the value matches); the paired difference does not establish the move ({diff})"
    if primary == "H-scaled supported":
        if diff == "difference as the source posterior predicts":
            return "H-scaled supported; DISAGREEMENT: the paired difference reads as the source posterior predicts"
        return "H-scaled supported"
    if primary == "H-linear supported":
        return "H-linear supported (the paired difference is not a test of H-linear and is not read for it)"
    return f"no account supported: {primary} (the paired difference cannot create support)"


def per_seed_R(runs: dict, seeds, stratum: str, arms=("S5", "P5", "M10m"), require_competent=False) -> dict:
    """seed -> {world: R}; a seed enters only with all three arms valid (and competent, if required) in both worlds."""
    s_arm, p_arm, m_arm = arms
    out = {}
    for s in seeds:
        rw = {}
        for g in EA.GENS:
            rs = [runs.get((g, a, s)) for a in arms]
            if any(r is None or not r["valid"] for r in rs):
                break
            if require_competent and not all(r["competent"] for r in rs):
                break
            e_s, e_p, e_m = (r["E"][stratum] for r in rs)
            if None in (e_s, e_p, e_m) or abs(e_p - e_s) < DENOM_MIN:
                break
            rw[g] = relative(e_m, e_s, e_p)
        else:
            out[s] = rw
    return out


def tld_per_seed_R(tld: dict, b2: dict, seeds, stratum: str) -> dict:
    """TLD's own R of its M10 arm (against B2's S and P of the same seed and world), as TLD computed it."""
    out = {}
    for s in seeds:
        rw = {}
        for g in EA.GENS:
            rm, rs, rp = tld.get((g, "M10", s)), b2.get((g, "S", s)), b2.get((g, "P", s))
            if any(r is None or r["E"] is None for r in (rm, rs, rp)):
                break
            e_m, e_s, e_p = rm["E"][stratum], rs["E"][stratum], rp["E"][stratum]
            if None in (e_m, e_s, e_p) or abs(e_p - e_s) < DENOM_MIN:
                break
            rw[g] = relative(e_m, e_s, e_p)
        else:
            out[s] = rw
    return out


def ci_or_none(v: list):
    return t_ci(v) if len(v) >= 3 else None


def ratio_of_means(runs, seeds, g, stratum) -> float | None:
    vals = [[runs[(g, a, s)]["E"][stratum] for a in ("S5", "P5", "M10m")] for s in seeds]
    if not vals:
        return None
    e_s, e_p, e_m = (float(np.mean([v[i] for v in vals])) for i in range(3))
    return relative(e_m, e_s, e_p)


def _t_p(m: float, se: float, df: int) -> tuple:
    """Two-sided p of mean 0, and the equivalence p within +-E2_MARGIN (twice the larger one-sided p of the two
    one-sided tests, so p_eq < 0.05 exactly when the 95% t interval lies inside the margin)."""
    from scipy import stats
    if se == 0:
        p_diff = 0.0 if m != 0 else 1.0
        p_eq = 0.0 if abs(m) < E2_MARGIN else 1.0
        return p_diff, p_eq
    p_diff = float(2 * stats.t.sf(abs(m) / se, df))
    p_lo = float(stats.t.sf((m + E2_MARGIN) / se, df))      # H0: mean <= -margin
    p_hi = float(stats.t.cdf((m - E2_MARGIN) / se, df))     # H0: mean >= +margin
    return p_diff, min(1.0, 2 * max(p_lo, p_hi))


E2_SP = "consistent with the source posterior"
E2_STEP = "consistent with the step-local account"


def reading_e2(ci_ep: dict, ci_step: dict) -> str:
    """E2 rule for one set (design section 5), on the 95% intervals of observed minus exact episode value and observed
    minus exact step value (nats). Meeting both the source-posterior and the step-local rule reads not determined."""
    inside = lambda c: -E2_MARGIN <= c["lo"] and c["hi"] <= E2_MARGIN   # noqa: E731
    excl = lambda c: c["lo"] > 0 or c["hi"] < 0                         # noqa: E731
    sp, st = inside(ci_ep) and excl(ci_step), inside(ci_step) and excl(ci_ep)
    if sp and st:
        return "not determined (meets both rules)"
    if sp:
        return E2_SP
    if st:
        return E2_STEP
    if excl(ci_ep) and excl(ci_step):
        return "neither"
    return "not determined"


def holm(p: dict, alpha: float = E2_ALPHA) -> dict:
    """Holm step-down: key -> passes."""
    order = sorted(p, key=lambda k: p[k])
    out, go = {k: False for k in p}, True
    for i, k in enumerate(order):
        go = go and p[k] <= alpha / (len(p) - i)
        out[k] = go
    return out


def e2_block(runs: dict, op: dict, read_ok: bool, gate_status: str) -> dict:
    """E2 (pre-specified secondary, its own Holm family): on each set, observed M10m minus S5 excess (nats, seed mean
    of the two worlds) against the exact matched episode-mixture value (source posterior) and the exact matched
    step-mixture value (rival). Lengths 1 to 5 are descriptive."""
    from scipy import stats
    res, pvals = {}, {}
    for k in E2_SETS:
        ex = op["E2"][k]
        r = {}
        for st in ("overall", "len1to5"):
            num = {}
            for s in EA.SEEDS:
                rw = {}
                for g in EA.GENS:
                    rs, rm = runs.get((g, "S5", s)), runs.get((g, "M10m", s))
                    if any(x is None or not x["valid"] or x.get("E_on") is None for x in (rs, rm)):
                        break
                    es, em = rs["E_on"][k][st], rm["E_on"][k][st]
                    if None in (es, em):
                        break
                    rw[g] = em - es
                else:
                    num[s] = rw
            seeds = sorted(num)
            pooled = lambda f: [float(np.mean([f(s, g) for g in EA.GENS])) for s in seeds]  # noqa: E731
            exact = {src: float(np.mean([ex[src][g][st] for g in EA.GENS])) for src in ("ep10m", "step10m")}
            obs = pooled(lambda s, g: num[s][g])
            d_ep = pooled(lambda s, g: num[s][g] - ex["ep10m"][g][st])
            d_st = pooled(lambda s, g: num[s][g] - ex["step10m"][g][st])
            r[st] = {"n_seeds": len(seeds), "seeds": seeds, "observed_nats": ci_or_none(obs),
                     "observed_nats_per_world": {g: ci_or_none([num[s][g] for s in seeds]) for g in EA.GENS},
                     "exact_episode_nats": exact["ep10m"], "exact_step_nats": exact["step10m"],
                     "exact_per_world": {src: {g: ex[src][g][st] for g in EA.GENS} for src in ("ep10m", "step10m")},
                     "observed_minus_episode": ci_or_none(d_ep), "observed_minus_step": ci_or_none(d_st)}
        o = r["overall"]
        if o["n_seeds"] < MIN_SEEDS:
            o["reading_unadjusted"] = f"not computed (fewer than {MIN_SEEDS} seeds with S5 and M10m in both worlds)"
            pvals[k] = 1.0
        else:
            n = o["n_seeds"]
            pe, ps = {}, {}
            for nm, c, out_ in (("episode", o["observed_minus_episode"], pe), ("step", o["observed_minus_step"], ps)):
                se = (c["hi"] - c["mean"]) / float(stats.t.ppf(0.975, n - 1))
                out_["diff"], out_["equiv"] = _t_p(c["mean"], se, n - 1)
            o["p"] = {"episode": pe, "step": ps}
            rd = reading_e2(o["observed_minus_episode"], o["observed_minus_step"])
            o["reading_unadjusted"] = rd
            # intersection-union: the reading's p is the larger of the two component p's it needs
            pvals[k] = (max(pe["equiv"], ps["diff"]) if rd == E2_SP else max(ps["equiv"], pe["diff"]) if rd == E2_STEP
                        else max(pe["diff"], ps["diff"]) if rd == "neither" else 1.0)
        o["p_reading"] = pvals[k]
        res[k] = r
    passes = holm(pvals)
    for k in E2_SETS:
        o = res[k]["overall"]
        o["holm_passes"] = passes[k]
        rd = o["reading_unadjusted"]
        if rd.startswith("not computed"):
            o["reading"] = rd
        elif not read_ok:
            o["reading"] = f"no reading ({gate_status})"
        elif rd.startswith("not determined") or passes[k]:
            o["reading"] = rd
        else:
            o["reading"] = f"not determined (does not survive Holm over the four sets; unadjusted: {rd})"
    return {"role": "pre-specified secondary (own Holm family of four sets; not part of the primary family)",
            "margin_nats": E2_MARGIN, "sets": res}


def e1_block(runs: dict, tld: dict, b2: dict, op: dict) -> dict:
    """E1: R of M10m on onpol_P, all lengths, against this study's S5 and P5; and the seed-paired D from TLD's M10 R on
    the same set. Reported with its predictions; NO support reading (H-SP 0.555 and TLD's empirical 0.595 are 0.04
    apart). Computed only where the exact denominators are positive and every world's observed seed-mean denominator
    (P5 minus S5) is positive with a 95% interval excluding 0."""
    e1 = op["E1_onpol_P"]
    res = {"set": "onpol_P", "stratum": "overall", "predictions": e1,
           "reading": "none: no support reading is attached (H-SP 0.555 and the empirical H-scaled 0.595 are 0.04 apart)"}
    if not all(v["matched"] > 0 and v["TLD"] > 0 for v in e1["exact_denominator_nats"].values()):
        res["status"] = "not computed (exact denominator)"
        return res
    on = lambda r, a: r["E_on"]["onpol_P"]["overall"] if r and r.get("E_on") else None  # noqa: E731
    per, den = {}, {g: [] for g in EA.GENS}
    for s in EA.SEEDS:
        rw, dw = {}, {}
        for g in EA.GENS:
            rs = [runs.get((g, a, s)) for a in ("S5", "P5", "M10m")]
            if any(r is None or not r["valid"] for r in rs):
                break
            e_s, e_p, e_m = (on(r, None) for r in rs)
            if None in (e_s, e_p, e_m) or abs(e_p - e_s) < DENOM_MIN:
                break
            rw[g], dw[g] = relative(e_m, e_s, e_p), e_p - e_s
        else:
            per[s] = rw
            for g in EA.GENS:
                den[g].append(dw[g])
    res["observed_denominator_nats"] = {g: ci_or_none(den[g]) for g in EA.GENS}
    if len(per) < MIN_SEEDS:
        res["status"] = f"not computed (fewer than {MIN_SEEDS} seeds)"
        return res
    if not all(c is not None and c["lo"] > 0 for c in res["observed_denominator_nats"].values()):
        res["status"] = "not computed (denominator)"
        return res
    res["status"] = "computed"
    seeds = sorted(per)
    res["R"] = ci_or_none([float(np.mean([per[s][g] for g in EA.GENS])) for s in seeds])
    res["R_per_world"] = {g: ci_or_none([per[s][g] for s in seeds]) for g in EA.GENS}
    tl = {}
    for s in seeds:
        rw = {}
        for g in EA.GENS:
            em, es, ep = on(tld.get((g, "M10", s)), 0), on(b2.get((g, "S", s)), 0), on(b2.get((g, "P", s)), 0)
            if None in (em, es, ep) or abs(ep - es) < DENOM_MIN:
                break
            rw[g] = relative(em, es, ep)
        else:
            tl[s] = rw
    common = sorted(tl)
    res["D_seeds"] = common
    res["TLD_R"] = ci_or_none([float(np.mean([tl[s][g] for g in EA.GENS])) for s in common])
    res["D"] = ci_or_none([float(np.mean([tl[s][g] for g in EA.GENS]) - np.mean([per[s][g] for g in EA.GENS]))
                           for s in common])
    return res


def gate(runs: dict) -> dict:
    """B2's screening-gate form (B2_analysis.gate): an arm fails if fewer than half of its valid runs learned the
    dynamics. Uses no excess and no contrast."""
    counts = {a: {"valid": sum(r["valid"] for k, r in runs.items() if k[1] == a),
                  "competent": sum(r["competent"] for k, r in runs.items() if k[1] == a),
                  "runs": sum(1 for k in runs if k[1] == a)} for a in EA.MAIN_ARMS}
    bad = [a for a, c in counts.items() if c["valid"] and c["competent"] < 0.5 * c["valid"]]
    short = [a for a, c in counts.items() if c["valid"] < 0.5 * N_PER_ARM]
    res = {"runs_per_arm": counts,
           "invalid_runs": {"|".join(map(str, k)): r["competence"]["reasons"] for k, r in runs.items() if not r["valid"]},
           "not_competent_runs": ["|".join(map(str, k)) for k, r in runs.items() if r["valid"] and not r["competent"]]}
    res["status"] = "competence failed" if bad else "incomplete" if short else "pass"
    if bad:
        res["arms_failing_competence"] = bad
    if short:
        res["arms_with_fewer_than_half_valid"] = short
    return res


# ------------------------------------------------------------------------------------------------ main

def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _tracked_tree_clean() -> bool:
    """True if the checkout holding this analysis has no change to a tracked file (N1)."""
    try:
        return subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True, check=True).stdout.strip() == ""
    except Exception:  # noqa: BLE001
        return False


def check_own_code(expect: str) -> dict:
    """The analysis's rules live in this file: refuse unless its checkout is at --expect-commit with a clean tracked
    tree, so the rules applied are the frozen ones (N1)."""
    head, clean = _git_head(), _tracked_tree_clean()
    if head != expect:
        raise SystemExit(f"analysis code is at commit {head}, not --expect-commit {expect}: refusing to analyse")
    if not clean:
        raise SystemExit("analysis checkout has changes to tracked files: refusing to analyse")
    return {"analysis_code_commit": head, "analysis_tree_clean": clean}


def check_comparators(tld_root: Path, b2_root: Path) -> None:
    """All 72 comparator runs must exist with DONE and come from B2's commit with a clean tree (m4, M4)."""
    bad = []
    for root, arms in ((tld_root, ("M10",)), (b2_root, ("S", "P"))):
        for g in EA.GENS:
            for a in arms:
                found = [s for s in EA.SEEDS if (root / g / a / f"seed{s}" / "DONE").exists()]
                if len(found) < len(EA.SEEDS):
                    bad.append(f"{root}/{g}/{a}: {len(found)} of {len(EA.SEEDS)} seeds with DONE")
                for s in found:
                    bad += provenance_problems(root / g / a / f"seed{s}", g, a, s, None)
    if bad:
        raise SystemExit("comparator runs (TLD M10, B2 S and P) incomplete or not from B2's code: refusing to "
                         "analyse\n  " + "\n  ".join(bad[:20]))


def check_study_provenance(runs_dir: Path, anchor_dir: Path, expect: str) -> dict:
    """Every finished run of this study (72 main runs and the anchor) must carry the freeze tag's PB-E3A commit, B2's
    commit, clean trees and its own arm, world and seed; a started run folder must not carry another PB-E3A commit.
    Otherwise the analysis refuses to run (M4)."""
    bad, commits, b2c = [], set(), set()
    folders = [(runs_dir / g / ar / f"seed{s}", g, ar, s) for s, g, ar in EA.run_list()] + [(anchor_dir, "LR1", "M10", 3)]
    for d, g, ar, s in folders:
        pv = _json(d / "e3a_provenance.json")
        if pv is not None:
            commits.add(pv.get("pb_e3a_commit"))
        cf = _json(d / "config.json")
        if cf is not None:
            b2c.add(cf.get("git_commit"))
        if (d / "DONE").exists():
            bad += provenance_problems(d, g, ar, s, expect)
        elif pv is not None and pv.get("pb_e3a_commit") != expect:
            bad.append(f"{d}: unfinished run folder started under PB-E3A commit {pv.get('pb_e3a_commit')}")
    if bad:
        raise SystemExit("run provenance is not the frozen study's: refusing to analyse\n  " + "\n  ".join(bad[:20]))
    return {"expected_pb_e3a_commit": expect, "pb_e3a_commits_found": sorted(map(str, commits)),
            "b2_commits_found": sorted(map(str, b2c)), "b2_commit_required": B2_COMMIT}


def anchor_block(an: Path, ref: Path, worlds: dict) -> dict | str:
    """Reproduction anchor (design section 7): TLD's M10, seed 3, LR1, retrained through this launcher on an H100.
    Reported, not a gate; a failed reproduction is flagged in the results."""
    if not (an / "DONE").exists():
        return {"status": "not run", "flag": "ANCHOR NOT RUN (flagged; reported, not a gate)"}
    d_int, st = worlds["LR1"]
    ex_a = excess_by_stratum(read_scores(an / "scores_final.jsonl"), d_int, st)
    ex_r = excess_by_stratum(read_scores(ref / "scores_final.jsonl"), d_int, st) if (ref / "DONE").exists() else {}
    tm_a, tm_r = _json(an / "train_meta.json") or {}, _json(ref / "train_meta.json") or {}
    va, vr = (_json(an / "val.json") or {}).get("val_loss_per_token"), (_json(ref / "val.json") or {}).get(
        "val_loss_per_token")
    cfg_a, cfg_r = _json(an / "config.json"), _json(ref / "config.json")
    sa, sr = an / "scores_final.jsonl", ref / "scores_final.jsonl"
    gpu = (_json(an / "run_meta.json") or {}).get("gpu")
    res = {"reference_found": (ref / "DONE").exists(),
           "data_sha_equal": tm_a.get("data_sha") is not None and tm_a.get("data_sha") == tm_r.get("data_sha"),
           "config_equal": cfg_a is not None and cfg_a == cfg_r,
           "scores_final_byte_identical": sa.exists() and sr.exists() and sha256(sa) == sha256(sr),
           "val_loss_here": va, "val_loss_TLD": vr,
           "val_loss_abs_diff": abs(va - vr) if None not in (va, vr) else None,
           "excess_here": {k: ex_a.get(k) for k in ("overall", "len1to5")},
           "excess_TLD": {k: ex_r.get(k) for k in ("overall", "len1to5")},
           "gpu_here": gpu, "gpu_TLD": (_json(ref / "run_meta.json") or {}).get("gpu")}
    e_a, e_r = res["excess_here"]["overall"], res["excess_TLD"]["overall"]
    res["excess_abs_diff"] = abs(e_a - e_r) if None not in (e_a, e_r) else None
    on_h100 = bool(gpu) and "H100" in gpu
    if on_h100:
        ok = res["data_sha_equal"] and res["config_equal"] and res["scores_final_byte_identical"]
        res["status"] = "reproduced (byte-identical on an H100)" if ok else "not reproduced on an H100"
    else:
        ok = (res["data_sha_equal"] and res["config_equal"] and res["val_loss_abs_diff"] is not None
              and res["val_loss_abs_diff"] < ANCHOR_TOL["val_loss"] and res["excess_abs_diff"] is not None
              and res["excess_abs_diff"] < ANCHOR_TOL["excess_nats"])
        res["status"] = (f"deviation: not on an H100 ({gpu}); "
                         + ("within tolerance" if ok else "outside tolerance") + f" {ANCHOR_TOL}")
        ok = False
    res["flag"] = None if ok else "ANCHOR NOT REPRODUCED (flagged; reported, not a gate)"
    return res


FINAL_LINE = re.compile(r"--final:\s+\d{4}-\d{2}-\d{2}")   # the deviation line for --final, at the start of a line (N3)


def analyse(a) -> dict:
    e3a_root, tld_root, b2_root = Path(a.e3a), Path(a.tld), Path(a.b2)
    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit or ""):
        raise SystemExit("--expect-commit must be the full 40-character commit of the freeze tag")
    own = check_own_code(a.expect_commit)
    if sha256(Path(a.probes)) != PROBES_SHA:
        raise SystemExit("probe file is not B2's frozen one")
    if sha256(Path(TLA.__file__)) != TLD_ANALYSIS_SHA:
        raise SystemExit(f"{TLA.__file__}: SHA-256 is not theory_lowdose_analysis.py at TLD's tag")
    pred = predictions(Path(a.predictions))
    op = op0_predictions(Path(a.op0_predictions), Path(a.op0_tld_observed))
    B2A = load_b2_analysis(Path(a.b2_analysis))
    runs_dir = e3a_root / "runs" / BASE
    anchor_dir = e3a_root / "anchor" / BASE / "LR1" / "M10" / "seed3"
    n_done = sum((runs_dir / g / ar / f"seed{s}" / "DONE").exists() for s, g, ar in EA.run_list())
    if n_done < len(EA.run_list()) and not a.final:
        raise SystemExit(f"{n_done} of {len(EA.run_list())} main runs finished: refusing to compute anything "
                         "(more training may follow; give --final once it will not)")
    if n_done < len(EA.run_list()):
        dev = Path(a.deviations)
        if not (dev.exists() and any(FINAL_LINE.match(line) for line in open(dev))):
            raise SystemExit(f"--final with {n_done} of 72 runs needs a line beginning '--final: <YYYY-MM-DD>' in {dev} first")
    prov = check_study_provenance(runs_dir, anchor_dir, a.expect_commit)
    check_comparators(tld_root, b2_root)
    probes = load_probes(Path(a.probes))
    worlds = {g: strata_ids(Path(a.probes), probes, g) for g in EA.GENS}
    onpol = {g: onpol_sets(probes, g, op["alpha_B2mix"]) for g in EA.GENS}
    runs = collect(runs_dir, EA.MAIN_ARMS, EA.SEEDS, probes, worlds, B2A, main_arm=True, onpol=onpol)
    out: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "final_flag": bool(a.final),
                 "main_runs_done": n_done, "predictions": pred, "predictions_op0": op, "probes_sha": PROBES_SHA,
                 "code_sha256": {"B2_analysis.py": B2_ANALYSIS_SHA, "theory_lowdose_analysis.py": TLD_ANALYSIS_SHA},
                 **own, "provenance": prov}
    g8 = gate(runs)              # uses no excess or contrast; its result is fixed before any reading is formed
    out["competence_gate"] = g8
    read_ok = g8["status"] == "pass"
    out["n_by_length"] = {g: {k: len(v) for k, v in worlds[g][1].items()} for g in EA.GENS}
    out["informed_share"] = {"|".join(map(str, k)): r.get("informed_share") for k, r in runs.items()}
    out["gpu"] = {"|".join(map(str, k)): r.get("gpu") for k, r in runs.items()}
    counts: dict = {}
    for v in out["gpu"].values():
        name = (v or "unknown").split(",")[0].strip()
        counts[name] = counts.get(name, 0) + 1
    out["gpu_counts"] = counts

    def pooled(per_seed: dict) -> list:
        return [float(np.mean([v[g] for g in EA.GENS])) for v in per_seed.values()]

    tests = {}
    for tid, stratum, role in (("primary", "overall", "primary"), ("secondary_len1to5", "len1to5", "secondary")):
        ps = per_seed_R(runs, EA.SEEDS, stratum)
        v = pooled(ps)
        res = {"stratum": stratum, "role": role, "seeds": sorted(ps), "n_seeds": len(ps),
               "predicted": {k: pred[k][stratum] for k in ("H_SP", "H_scaled", "H_linear")},
               "per_seed": {str(s): ps[s] for s in sorted(ps)}, "R": ci_or_none(v)}
        if len(v) < MIN_SEEDS:
            res["reading"] = f"not computed (fewer than {MIN_SEEDS} seeds with all three arms in both worlds)"
        elif not read_ok:
            res["reading"] = f"no reading ({g8['status']})"
        else:
            res["reading"] = reading3(res["R"], *(pred[k][stratum] for k in ("H_SP", "H_scaled", "H_linear")))
        res["per_world"] = {g: ci_or_none([ps[s][g] for s in ps]) for g in EA.GENS}
        res["per_world_predicted_H_SP"] = {g: pred["per_world_H_SP"][g][stratum] for g in EA.GENS}
        res["per_world_ratio_of_means"] = {g: ratio_of_means(runs, sorted(ps), g, stratum) for g in EA.GENS}
        # B2's competence sensitivity: seeds whose six runs all learned the dynamics. Descriptive (sensitivity), not a
        # test; when the gate does not pass, numbers only and no reading label (M3).
        pc = per_seed_R(runs, EA.SEEDS, stratum, require_competent=True)
        vc = pooled(pc)
        if not read_ok:
            lab = None
        elif len(vc) >= MIN_SEEDS:
            lab = reading3(t_ci(vc), *(pred[k][stratum] for k in ("H_SP", "H_scaled", "H_linear")))
        else:
            lab = "not computed"
        res["competent_seeds"] = {"role": "descriptive (sensitivity), not a test", "n_seeds": len(pc),
                                  "R": ci_or_none(vc), "reading_if_applied": lab}
        tests[tid] = res

    # secondary: seed-paired difference from TLD's own M10 arm (TLD's R against B2's S and P); read only for H-SP
    # against H-scaled (it is not a test of H-linear, design section 5)
    tld = collect(tld_root, ("M10",), EA.SEEDS, probes, worlds, B2A, main_arm=False, onpol=onpol)
    b2 = collect(b2_root, ("S", "P"), EA.SEEDS, probes, worlds, B2A, main_arm=False, onpol=onpol)
    for tid, stratum in (("secondary_diff_TLD", "overall"), ("descriptive_diff_TLD_len1to5", "len1to5")):
        e3 = per_seed_R(runs, EA.SEEDS, stratum)
        tl = tld_per_seed_R(tld, b2, EA.SEEDS, stratum)
        common = sorted(set(e3) & set(tl))
        dv = [float(np.mean([tl[s][g] for g in EA.GENS]) - np.mean([e3[s][g] for g in EA.GENS])) for s in common]
        sp = pred["diff_TLD_minus_E3A"]["H_SP" if stratum == "overall" else "H_SP_len1to5"]
        res = {"stratum": stratum, "seeds": common, "n_seeds": len(common), "predicted_H_SP": sp,
               "predicted_H_scaled": 0.0, "H_linear": "not a test (implies about TLD's R minus 0.10)",
               "per_seed": dict(zip(map(str, common), dv)), "D": ci_or_none(dv),
               "TLD_R": ci_or_none([float(np.mean(list(tl[s].values()))) for s in common])}
        if tid.startswith("secondary"):
            if len(dv) < MIN_SEEDS:
                res["reading"] = f"not computed (fewer than {MIN_SEEDS} paired seeds)"
            elif not read_ok:
                res["reading"] = f"no reading ({g8['status']})"
            else:
                res["reading"] = reading_diff(res["D"], sp)
            res["precision_half_gap"] = abs(sp) / 2
        tests[tid] = res
    out["tests"] = tests
    # on-policy readings (design section 5): E1 reported with predictions and no support reading; E2 a pre-specified
    # secondary with its own Holm family. Neither enters the claim.
    out["onpolicy_E1"] = e1_block(runs, tld, b2, op)
    out["onpolicy_E2"] = e2_block(runs, op, read_ok, g8["status"])
    out["claim"] = combined_claim(tests["primary"]["reading"], tests["secondary_diff_TLD"]["reading"])
    out["primary_vs_secondary1"] = ("agree" if tests["primary"]["reading"] == tests["secondary_len1to5"]["reading"]
                                    else "differ: the primary carries the reading (design section 5)")

    # descriptive: by history length, length 5 in nats, mean excess per arm, signs
    ps_len = {k: per_seed_R(runs, EA.SEEDS, k) for k in ("len0", "len1", "len2", "len3", "len4")}
    out["by_length_R"] = {k: {"R": ci_or_none(pooled(v)), "exact_H_SP": pred["by_length_H_SP"][k]}
                          for k, v in ps_len.items()}
    out["mean_excess_nats"] = {}
    for g in EA.GENS:
        for ar in EA.MAIN_ARMS:
            vals = [runs[(g, ar, s)]["E"] for s in EA.SEEDS if runs[(g, ar, s)]["valid"]]
            out["mean_excess_nats"][f"{g}|{ar}"] = {k: (float(np.mean([v[k] for v in vals])) if vals else None)
                                                    for k in ("overall", "len1to5", "len5")}
    prim = tests["primary"]["per_seed"]
    out["signs"] = {"R_positive": sum(v > 0 for w in prim.values() for v in w.values()),
                    "R_above_share": sum(v > EA.ETA for w in prim.values() for v in w.values()),
                    "R_below_TLD_exact": sum(v < pred["H_scaled"]["overall"] for w in prim.values() for v in w.values()),
                    "n": sum(len(w) for w in prim.values())}
    out["val_loss"] = {"|".join(map(str, k)): r.get("val_loss") for k, r in runs.items()}
    out["anchor"] = anchor_block(anchor_dir, tld_root / "LR1" / "M10" / "seed3", worlds)
    return out


def report(out: dict) -> str:
    def f(x, nd=3):
        return "n/a" if x is None else f"{x:.{nd}f}"

    def ci(c):
        return "n/a" if not c else f"{c['mean']:.3f} ({c['lo']:.3f} to {c['hi']:.3f}), {c['n']} seeds"
    t = out["tests"]
    an = out["anchor"]
    L = ["# PB-E3A analysis output (generated by scripts/research/pb_e3a_analysis.py)", "",
         f"Generated {out['time']}; main runs finished: {out['main_runs_done']} of 72; --final: {out['final_flag']}.", "",
         f"**Claim (design section 5): {out['claim']}.**", "",
         f"Competence gate (B2's rule): **{out['competence_gate']['status']}**; runs per arm: "
         f"{json.dumps(out['competence_gate']['runs_per_arm'])}.", "",
         f"Provenance: PB-E3A commits {out['provenance']['pb_e3a_commits_found']}, B2 commits "
         f"{out['provenance']['b2_commits_found']}; runs by GPU type: {json.dumps(out['gpu_counts'])}.", ""]
    if isinstance(an, dict) and an.get("flag"):
        L += [f"**{an['flag']}**: {an.get('status')}.", ""]
    L += ["| Test | Relative excess, mean (95% interval), seeds | H-SP | H-scaled | H-linear | Reading |",
          "|---|---|---|---|---|---|"]
    for tid in ("primary", "secondary_len1to5"):
        r = t[tid]
        p = r["predicted"]
        L.append(f"| {tid} ({r['stratum']}) | {ci(r['R'])} | {f(p['H_SP'])} | {f(p['H_scaled'])} | {f(p['H_linear'])} "
                 f"| {r['reading']} |")
    r = t["secondary_diff_TLD"]
    cs = t["primary"]["competent_seeds"]
    L += ["", f"Primary and secondary 1: {out['primary_vs_secondary1']}.", "",
          "| Seed-paired difference, TLD M10 minus this study's mixture | mean (95% interval), seeds | H-SP | H-scaled "
          "| Reading |", "|---|---|---|---|---|",
          f"| overall | {ci(r['D'])} | {f(r['predicted_H_SP'])} | 0 | {r['reading']} |",
          f"| lengths 1 to 5 (descriptive) | {ci(t['descriptive_diff_TLD_len1to5']['D'])} | "
          f"{f(t['descriptive_diff_TLD_len1to5']['predicted_H_SP'])} | 0 | none |", "",
          "The paired difference is not a test of H-linear (given TLD's observed R it implies about 0.34).", "",
          "Competent-seed sensitivity (descriptive (sensitivity), not a test): primary " + ci(cs["R"])
          + ("" if cs["reading_if_applied"] is None else ", reading if applied: " + cs["reading_if_applied"]) + ".", "",
          "By world (descriptive): " + "; ".join(
              f"{g}: {ci(t['primary']['per_world'][g])}, exact {f(t['primary']['per_world_predicted_H_SP'][g])}, "
              f"ratio of means {f(t['primary']['per_world_ratio_of_means'][g])}" for g in EA.GENS) + ".", "",
          "By history length (descriptive): " + "; ".join(
              f"{k}: {ci(v['R'])}, exact {f(v['exact_H_SP'])}" for k, v in out["by_length_R"].items()) + ".", "",
          f"Signs: {json.dumps(out['signs'])}.", ""]
    e1 = out["onpolicy_E1"]
    p1 = e1["predictions"]
    L += ["## On-policy readings (B2's stored on-policy probes; they do not enter the claim)", "",
          f"E1, R on onpol_P, all lengths ({e1['status']}): {ci(e1.get('R'))}; predictions: source posterior "
          f"{f(p1['H_SP'])}, H-scaled {f(p1['H_scaled_exact'])} exact or {f(p1['H_scaled_empirical_TLD_observed'])} "
          f"with TLD's measured value, H-linear {f(p1['H_linear'])}. Seed-paired D: {ci(e1.get('D'))}; source "
          f"posterior {f(p1['D_H_SP'])}, rivals 0. Reading: {e1['reading']}.", "",
          "E2, pre-specified secondary (nats; Holm over the four sets, separate from the primary family):", "",
          "| Set | M10m minus S5, observed | exact episode (source posterior) | exact step | observed minus episode "
          "| observed minus step | Holm | Reading |", "|---|---|---|---|---|---|---|---|"]
    for k, r in out["onpolicy_E2"]["sets"].items():
        o = r["overall"]
        L.append(f"| {k} | {ci(o['observed_nats'])} | {f(o['exact_episode_nats'])} | {f(o['exact_step_nats'])} | "
                 f"{ci(o['observed_minus_episode'])} | {ci(o['observed_minus_step'])} | "
                 f"{'passes' if o['holm_passes'] else 'does not pass'} | {o['reading']} |")
    L += ["", "Lengths 1 to 5 (descriptive): " + "; ".join(
        f"{k}: {ci(r['len1to5']['observed_nats'])}, exact episode {f(r['len1to5']['exact_episode_nats'])}, step "
        f"{f(r['len1to5']['exact_step_nats'])}" for k, r in out["onpolicy_E2"]["sets"].items()) + ".", "",
          f"Anchor: {json.dumps(an)}.", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3a", required=True, help="study root holding runs/ and anchor/")
    ap.add_argument("--tld", required=True, help="TLD's runs/OLMo-2-0425-1B (read only)")
    ap.add_argument("--b2", required=True, help="B2's runs/OLMo-2-0425-1B (read only)")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--b2-analysis", required=True, help="B2_analysis.py of B2's frozen checkout (SHA-256 checked)")
    ap.add_argument("--expect-commit", required=True, help="full commit of the PB-E3A freeze tag")
    ap.add_argument("--predictions", default=str(PREDICTIONS_DEFAULT))
    ap.add_argument("--deviations", default=str(DEVIATIONS_DEFAULT))
    ap.add_argument("--op0-predictions", default=str(OP0_PRED_DEFAULT), help="OP0/predictions_op0.json (SHA-256 checked)")
    ap.add_argument("--op0-tld-observed", default=str(OP0_TLDOBS_DEFAULT),
                    help="OP0/tld_onpolicy_observed.json (SHA-256 checked)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--final", action="store_true", help="no more training will follow: analyse what exists")
    a = ap.parse_args(argv)
    out = analyse(a)
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    (od / "report.md").write_text(report(out))
    (od / "SHA256SUMS").write_text("".join(f"{sha256(od / n)}  {n}\n" for n in ("metrics.json", "report.md")))
    with open(Path(a.e3a) / "ANALYSED", "a") as fh:       # no training job starts once this exists (sbatch, m9)
        fh.write(json.dumps({"time": out["time"], "final_flag": out["final_flag"],
                             "analysis_code_commit": out["analysis_code_commit"],
                             "analysis_tree_clean": out["analysis_tree_clean"],
                             "expected_pb_e3a_commit": a.expect_commit}) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps({"claim": o["claim"], **{k: v.get("reading") for k, v in o["tests"].items()},
                      "E2": {k: v["overall"]["reading"] for k, v in o["onpolicy_E2"]["sets"].items()}}, indent=1))
