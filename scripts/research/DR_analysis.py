"""DR analysis (notes/research/DR_design.md, sections 5, 8 to 10).

    python scripts/research/DR_analysis.py refs PROBES.jsonl OUT_REFS.json
    python scripts/research/DR_analysis.py smoke-gate SMOKE_ROOT PROBES.jsonl PROBES_SHA_FILE REFS.json REFS_SHA_FILE OUT.json
    python scripts/research/DR_analysis.py competence-gate RUNS_ROOT PROBES.jsonl OUT.json --seeds 0 1
    python scripts/research/DR_analysis.py analyse RUNS_ROOT PROBES.jsonl REFS.json OUT_DIR --platform olmo|w6
           [--gate GATE.json] [--other-metrics METRICS.json] [--final]

RUNS_ROOT layout: olmo  RUNS_ROOT/<arm>/seed<s>/scores_final.jsonl (and scores_mid.jsonl)
                  w6    RUNS_ROOT/<arm>/seed<s>/scores_final.jsonl.gz
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.dr import family as F
from wf.research.dr import metrics as M

ARMS = F.ARM_NAMES                      # dose order: rm1, rmh, r0, rph, rp1
MARGIN_NATS = 0.25                      # B's equivalence margin for goal effects (nats)
MARGIN_SLOPE = 0.10                     # nats of model effect per nat of exact excess
MIN_SEEDS = 4
OLMO_SEEDS = tuple(range(8))
W6_SEEDS = tuple(range(30))
DEADLINE = dt.datetime(2026, 12, 16, 12, 0)
PRIMARY = ("T1_excess_slope", "T2_excess_reversal", "T3_excess_uncoupled", "T4_retry_slope", "T5_retry_reversal")


# ------------------------------------------------------------------------------------------------ exact references


def build_refs(probes_path: str) -> dict:
    """probe_id -> arm -> {aligned, other, neutral}: the exact success probability a perfect learner of the arm's data
    gives (wf.research.dr.family.data_success_prob)."""
    probes = M.load_probes(probes_path)
    out = {}
    for pid in sorted(probes):
        r = probes[pid]
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
        q = tuple(r["query"])
        out[pid] = {arm: {role: F.data_success_prob(arm, r["cues"][role]["task"], hist, q)
                          for role in ("aligned", "other", "neutral")} for arm in ARMS}
    return out


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ statistics


def t_summary(values: list) -> dict:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    n = len(v)
    out = {"n": n, "values": v.tolist(), "mean": float(v.mean()) if n else None}
    if n >= 2:
        sd = float(v.std(ddof=1)); se = sd / math.sqrt(n)
        out.update(sd=sd, se=se, df=n - 1)
        for lev in (90, 95):
            h = stats.t.ppf(0.5 + lev / 200, n - 1) * se
            out[f"ci{lev}"] = [out["mean"] - h, out["mean"] + h]
        if se > 0:
            t = out["mean"] / se
            out.update(t=t, p=float(2 * stats.t.sf(abs(t), n - 1)), d_z=out["mean"] / sd)
        else:
            out.update(t=None, p=0.0 if out["mean"] != 0 else 1.0, d_z=None)
    return out


def slope(x: list, y: list) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def holm(pvals: dict) -> dict:
    keys = [k for k, p in pvals.items() if p is not None]
    order = sorted(keys, key=lambda k: pvals[k])
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    for k in pvals:
        out.setdefault(k, None)
    return out


def reading(s: dict, p_holm: float | None, margin: float, competence_ok: bool) -> str:
    """B2's rule: not computed / difference / no difference / not determined; 'negligible' marks a difference whose 90%
    interval lies inside the margin. No reading if the competence condition failed."""
    if s["n"] < MIN_SEEDS or s.get("ci90") is None:
        return "not computed"
    if not competence_ok:
        return "no reading (competence failed)"
    lo, hi = s["ci90"]
    inside = -margin < lo and hi < margin
    if p_holm is not None and p_holm <= 0.05:
        return "difference" + (" (negligible)" if inside else "")
    if inside:
        return "no difference"
    return "not determined"


def direction_class(s: dict, rd: str, margin: float) -> str:
    """For the reversal tests (T2, T5), a one-sided classification fixed before data:
      'reversed'      a difference (Holm) with a negative mean that is not negligible;
      'no reversal'   the 90% interval's lower end lies above -margin, so a reversal larger than the margin is excluded
                      (one-sided 95% bound); sub-labelled 'same sign as the informed arms' when it is also a positive
                      difference;
      'not determined' otherwise; or the reading itself when no reading is allowed."""
    if rd.startswith("not computed") or rd.startswith("no reading"):
        return rd
    if rd == "difference" and s["mean"] < 0:
        return "reversed"
    if rd == "difference (negligible)" and s["mean"] < 0:
        return "reversal smaller than the margin"
    if s["ci90"][0] > -margin:
        return "no reversal (same sign as the informed arms)" if (rd == "difference" and s["mean"] > 0) else "no reversal"
    return "not determined"


# ------------------------------------------------------------------------------------------------ loading


def score_path(run: Path, which: str = "final") -> Path | None:
    for name in (f"scores_{which}.jsonl", f"scores_{which}.jsonl.gz"):
        if (run / name).exists():
            return run / name
    return None


def provenance_problem(run: Path, prov: dict | None) -> str | None:
    """None if the run was made by the frozen commit, with B2's probe file, from a clean tree, and (scratch platform)
    from the committed starting model of its seed; otherwise the reason."""
    if prov is None:
        return None
    try:
        cfg = json.load(open(run / "config.json"))
    except (OSError, json.JSONDecodeError):
        return "provenance: no config.json"
    if cfg.get("git_commit") not in prov["commits"]:
        return f"provenance: commit {cfg.get('git_commit')}"
    if cfg.get("probes_sha") != prov["probes_sha"]:
        return "provenance: probe file hash"
    if prov.get("platform") == "olmo":
        try:
            if json.load(open(run / "run_meta.json")).get("git_dirty") is not False:
                return "provenance: dirty tree"
        except (OSError, json.JSONDecodeError):
            return "provenance: no run_meta.json"
    else:
        seed = int(run.name.replace("seed", ""))
        if cfg.get("init_sha") != prov["w6_init"].get(seed):
            return "provenance: starting-model hash"
    return None


def collect(root: Path, probes: dict, refs: dict, seeds, which: str = "final",
            prov: dict | None = None) -> tuple[dict, dict]:
    """(metrics[(arm, seed)], invalid[(arm, seed)] = reason). A run is unusable only if it did not finish, has
    non-finite scores or a median reply mass below 0.90 (B2's rule), or (with prov) was not made by the frozen code
    and inputs."""
    met, invalid = {}, {}
    arm_refs = {arm: {pid: refs[pid][arm] for pid in probes} for arm in ARMS}
    for arm in ARMS:
        for s in seeds:
            run = root / arm / f"seed{s}"
            if not (run / "DONE").exists():
                invalid[(arm, s)] = "not finished"; continue
            pp = provenance_problem(run, prov)
            if pp:
                invalid[(arm, s)] = pp; continue
            p = score_path(run, which)
            if p is None:
                invalid[(arm, s)] = f"no {which} scores"; continue
            sc = M.read_scores(p)
            try:
                m = M.run_metrics(sc, probes, arm_refs[arm] if which == "final" else None)
            except KeyError as e:
                invalid[(arm, s)] = f"missing score row {e}"; continue
            if m["n_nonfinite"] > 0:
                invalid[(arm, s)] = "non-finite scores"; continue
            if m["median_mass"] < 0.90:
                invalid[(arm, s)] = "median reply mass below 0.90"; continue
            met[(arm, s)] = m
    return met, invalid


# ------------------------------------------------------------------------------------------------ analysis


def complete_seeds(met: dict, seeds) -> list:
    return [s for s in seeds if all((a, s) in met for a in ARMS)]


def per_seed(met: dict, seeds, key: str, arm: str) -> list:
    return [met[(arm, s)][key] for s in seeds]


def per_seed_slope(met: dict, seeds, key: str, xstar: dict) -> list:
    return [slope([xstar[a] for a in ARMS], [met[(a, s)][key] for a in ARMS]) for s in seeds]


def competence_condition(met: dict, invalid: dict, seeds) -> tuple[bool, dict]:
    """At least half of each arm's usable runs learned the dynamics (sighting criterion). If not, no test carries a
    reading."""
    per = {}
    ok = True
    for a in ARMS:
        usable = [met[(a, s)]["learned_dynamics"] for s in seeds if (a, s) in met]
        per[a] = {"usable": len(usable), "learned": int(sum(usable))}
        if not usable or sum(usable) < 0.5 * len(usable):
            ok = False
    return ok, per


def analyse(met: dict, invalid: dict, seeds, probes: dict, refs: dict) -> dict:
    arm_refs = {arm: {pid: refs[pid][arm] for pid in probes} for arm in ARMS}
    xstar = {a: M.exact_excess(probes, arm_refs[a]) for a in ARMS}
    xstar_p = {a: M.exact_excess_p(probes, arm_refs[a]) for a in ARMS}
    cs = complete_seeds(met, seeds)
    comp_ok, comp = competence_condition(met, invalid, seeds)
    res: dict = {"exact_excess": xstar, "exact_excess_p": xstar_p, "complete_seeds": cs,
                 "competence": comp, "competence_ok": comp_ok,
                 "invalid_runs": {f"{a}|{s}": r for (a, s), r in invalid.items()}}

    # primary family
    prim = {
        "T1_excess_slope": t_summary(per_seed_slope(met, cs, "E", xstar)),
        "T2_excess_reversal": t_summary([met[("rm1", s)]["E"] for s in seeds if ("rm1", s) in met]),
        "T3_excess_uncoupled": t_summary([met[("r0", s)]["E"] for s in seeds if ("r0", s) in met]),
        "T4_retry_slope": t_summary(per_seed_slope(met, cs, "G_retry", xstar)),
        "T5_retry_reversal": t_summary([met[("rm1", s)]["G_retry"] for s in seeds if ("rm1", s) in met]),
    }
    margins = {"T1_excess_slope": MARGIN_SLOPE, "T2_excess_reversal": MARGIN_NATS, "T3_excess_uncoupled": MARGIN_NATS,
               "T4_retry_slope": MARGIN_SLOPE, "T5_retry_reversal": MARGIN_NATS}
    ph = holm({k: (v.get("p") if v["n"] >= MIN_SEEDS else None) for k, v in prim.items()})
    for k, v in prim.items():
        v["p_holm"] = ph[k]; v["margin"] = margins[k]
        v["reading"] = reading(v, ph[k], margins[k], comp_ok)
    for k in ("T2_excess_reversal", "T5_retry_reversal"):
        prim[k]["direction"] = direction_class(prim[k], prim[k]["reading"], margins[k])
    res["primary"] = prim

    # conditions on the settled wording (B2's spread conditions, applied to the dose slope)
    reg = {a: t_summary([met[(a, s)]["R_retry"] for s in seeds if (a, s) in met]) for a in ARMS}
    res["registration_retry"] = reg
    res["registration_retry_ok"] = {a: bool(reg[a].get("ci95") and reg[a]["ci95"][0] > M.LN2) for a in ARMS}
    res["joint"] = joint_reading(prim, res["registration_retry_ok"], comp_ok)

    # secondary, pre-specified, no readings
    sec: dict = {}
    keys = ["E", "Ep", "E_short", "E_long", "E_aligned_vs_neutral", "E_other_vs_neutral", "sighting_pred",
            "D_all", "Drev_all", "flip_up_unsettled", "flip_down_unsettled"] + [f"E_len{k}" for k in range(6)]
    keys += [f"flip_{d}_{t}" for t in M.ALL_TYPES for d in ("up", "down")]
    keys += [f"{p}_{t}" for t in M.ALL_TYPES for p in ("G", "Gp", "pal", "pneu")]
    keys += [f"{p}_{t}" for t in M.ZERO_TYPES for p in ("R", "D", "Drev", "registered_items")]
    keys += [f"G_{t}_twin" for t in M.ZERO_TYPES]
    for a in ARMS:
        for k in keys:
            sec[f"{a}|{k}"] = t_summary([met[(a, s)].get(k) for s in seeds if (a, s) in met])
    sym = [met[("rp1", s)]["E"] + met[("rm1", s)]["E"] - (xstar["rp1"] + xstar["rm1"])
           for s in seeds if ("rp1", s) in met and ("rm1", s) in met]
    sec["asymmetry_model_minus_exact"] = t_summary(sym)
    sec["fraction_learned_rp1"] = t_summary([met[("rp1", s)]["E"] / xstar["rp1"] for s in seeds if ("rp1", s) in met])
    sec["fraction_learned_rm1"] = t_summary([met[("rm1", s)]["E"] / xstar["rm1"] for s in seeds if ("rm1", s) in met])
    sec["fraction_learned_rp1_minus_rm1"] = t_summary(
        [met[("rp1", s)]["E"] / xstar["rp1"] - met[("rm1", s)]["E"] / xstar["rm1"]
         for s in seeds if ("rp1", s) in met and ("rm1", s) in met])
    for key in ("Ep", "G_locked", "G_carried", "G_elsewhere", "G_retry_twin", "D_retry", "D_all", "R_retry",
                "E_aligned_vs_neutral", "E_other_vs_neutral"):
        sec[f"slope|{key}"] = t_summary(per_seed_slope(met, cs, key, xstar))
    # the second reference (review finding 1): a learner of the goal-take coupling alone, which treats the choice of a
    # non-goal action as uninformative, has excess exactly beta on every unsettled probe
    beta = {a: F.beta_of(a) for a in ARMS}
    res["goal_take_only_excess"] = beta
    sec["slope_on_beta|E"] = t_summary(per_seed_slope(met, cs, "E", beta))
    sec["asymmetry_model_minus_goal_take_only"] = t_summary(
        [met[("rp1", s)]["E"] + met[("rm1", s)]["E"] for s in seeds if ("rp1", s) in met and ("rm1", s) in met])
    for a in ("rp1", "rm1"):
        sec[f"fraction_of_beta_{a}"] = t_summary([met[(a, s)]["E"] / beta[a] for s in seeds if (a, s) in met])
    sec["fraction_of_beta_rp1_minus_rm1"] = t_summary(
        [met[("rp1", s)]["E"] / beta["rp1"] - met[("rm1", s)]["E"] / beta["rm1"]
         for s in seeds if ("rp1", s) in met and ("rm1", s) in met])
    # history dependence (review finding 1): within an arm, slope of the model's excess on the exact excess across
    # history lengths 0 to 5, and the length gradient (length 0 minus lengths 3 to 5) against its exact value
    xlen = {a: M.exact_excess_by_length(probes, arm_refs[a]) for a in ARMS}
    res["exact_excess_by_length"] = xlen
    for a in ("rp1", "rm1", "rph", "rmh"):
        vals, grads = [], []
        for s in seeds:
            if (a, s) not in met:
                continue
            ks = [k for k in range(6) if met[(a, s)].get(f"E_len{k}") is not None and xlen[a][k] is not None]
            vals.append(slope([xlen[a][k] for k in ks], [met[(a, s)][f"E_len{k}"] for k in ks]))
            grads.append(met[(a, s)]["E_len0"] - float(np.mean([met[(a, s)][f"E_len{k}"] for k in (3, 4, 5)])))
        sec[f"length_slope|{a}"] = t_summary(vals)
        sec[f"length_gradient|{a}"] = t_summary(grads)
        sec[f"length_gradient_exact|{a}"] = {"n": 0, "mean": xlen[a][0] - float(np.mean([xlen[a][k] for k in (3, 4, 5)]))}
    pair = [s for s in seeds if ("rp1", s) in met and ("rm1", s) in met]
    g = lambda a, s: met[(a, s)]["E_len0"] - float(np.mean([met[(a, s)][f"E_len{k}"] for k in (3, 4, 5)]))  # noqa: E731
    sec["length_gradient_rp1_plus_rm1"] = t_summary([g("rp1", s) + g("rm1", s) for s in pair])
    sec["length_gradient_rp1_plus_rm1_exact"] = {"n": 0, "mean": sec["length_gradient_exact|rp1"]["mean"]
                                                 + sec["length_gradient_exact|rm1"]["mean"]}
    # offset-corrected (confirming review N1): subtract the uncoupled arm's excess, seed by seed, before comparing sides
    oc = [s for s in seeds if all((a, s) in met for a in ("rp1", "rm1", "r0"))]
    C = lambda a, s: met[(a, s)]["E"] - met[("r0", s)]["E"]          # noqa: E731
    sec["oc_excess_rp1"] = t_summary([C("rp1", s) for s in oc])
    sec["oc_excess_rm1"] = t_summary([C("rm1", s) for s in oc])
    sec["oc_asymmetry_vs_exact"] = t_summary([C("rp1", s) + C("rm1", s) - (xstar["rp1"] + xstar["rm1"]) for s in oc])
    sec["oc_asymmetry_vs_beta"] = t_summary([C("rp1", s) + C("rm1", s) for s in oc])
    sec["oc_fraction_diff_vs_exact"] = t_summary([C("rp1", s) / xstar["rp1"] - C("rm1", s) / xstar["rm1"] for s in oc])
    sec["oc_fraction_diff_vs_beta"] = t_summary([C("rp1", s) / beta["rp1"] - C("rm1", s) / beta["rm1"] for s in oc])
    # history dependence (confirming review N2): per seed, the slope over history length k of
    # log(|offset-corrected rp1 excess at k| / |offset-corrected rm1 excess at k|). A fall-off common to both sides, and a
    # different learned fraction per side, leave it at 0; the exact conditional makes it fall.
    ex_lr = [math.log(abs(xlen["rp1"][k]) / abs(xlen["rm1"][k])) for k in range(6)]
    res["exact_log_ratio_by_length"] = ex_lr
    res["exact_log_ratio_slope"] = slope(list(range(6)), ex_lr)
    vals = []
    for s in oc:
        ks, ys = [], []
        for k in range(6):
            a_, b_, z_ = (met[(arm, s)].get(f"E_len{k}") for arm in ("rp1", "rm1", "r0"))
            if None in (a_, b_, z_):
                continue
            up, dn = a_ - z_, b_ - z_
            if up > 0.05 and dn < -0.05:                  # a band where either side has no excess is left out
                ks.append(k); ys.append(math.log(up / -dn))
        if len(ks) >= 4:
            vals.append(slope(ks, ys))
    sec["log_ratio_slope"] = t_summary(vals)
    res["secondary_readings"] = secondary_readings(sec, prim, res["exact_log_ratio_slope"])
    # settled slopes per unit of the log within-arm exposure ratio (task object over other object), from the committed
    # training-set counts (DR_datastats.json; review finding 3)
    ds = Path(__file__).resolve().parents[2] / "notes" / "research" / "DR_datastats.json"
    if ds.exists():
        mo = json.loads(ds.read_text())["mean_over_seeds"]
        for t, key in (("retry", "G_retry"), ("carried", "G_carried"), ("locked", "G_locked")):
            lr = {a: math.log(mo[a][f"{t}|aligned"] / mo[a][f"{t}|other"]) for a in ARMS}
            res.setdefault("log_exposure_ratio", {})[t] = lr
            sec[f"slope_on_log_exposure|{key}"] = t_summary(per_seed_slope(met, cs, key, lr))
    for a in ARMS:
        if a != "r0":
            for key in ("D_retry", "D_all"):
                sec[f"{a}-r0|{key}"] = t_summary([met[(a, s)][key] - met[("r0", s)][key]
                                                  for s in seeds if (a, s) in met and ("r0", s) in met])
    res["secondary"] = sec
    res["exposure_discriminator"] = exposure_discriminator(prim, sec)
    return res


def secondary_readings(sec: dict, prim: dict, exact_lr_slope: float) -> dict:
    """The two pre-specified secondary rules (design section 6), applied mechanically to offset-corrected quantities
    (the uncoupled arm's excess subtracted per seed). Not part of the Holm family."""
    def above(k):
        c = sec[k].get("ci95"); return bool(c and c[0] > 0)
    def below(k):
        c = sec[k].get("ci95"); return bool(c and c[1] < 0)
    def within(k, m, lev=95):
        c = sec[k].get(f"ci{lev}"); return bool(c and -m < c[0] and c[1] < m)
    t3 = prim["T3_excess_uncoupled"]
    offset = t3.get("reading") == "difference" and t3.get("mean", 0) > 0
    if all(above(k) for k in ("oc_asymmetry_vs_exact", "oc_asymmetry_vs_beta", "oc_fraction_diff_vs_exact",
                              "oc_fraction_diff_vs_beta")):
        sides = ("A2 and A3: an offset, and the negative side learned less (both references agree)" if offset else
                 "A3: the negative side learned less (both references agree)")
    elif within("oc_asymmetry_vs_exact", 0.25) and within("oc_asymmetry_vs_beta", 0.25):
        sides = ("A2: an offset, both sides learned alike (both references agree, within 0.25 nats)" if offset else
                 "both sides learned alike (both references agree, within 0.25 nats)")
    else:
        sides = "not separated by the two references"
    if not (above("oc_excess_rp1") and below("oc_excess_rm1")) or sec["log_ratio_slope"]["n"] < 4:
        hist = "not separated (a side has no clear excess)"
    elif below("log_ratio_slope"):
        hist = "the model tracks the history-dependent conditional (A1 rather than a constant offset)"
    elif within("log_ratio_slope", abs(exact_lr_slope) / 2, 90):
        hist = "a constant task-line offset (A4')"
    else:
        hist = "not separated"
    return {"two_sides": sides, "history_dependence": hist}


def joint_reading(prim: dict, reg_ok: dict, comp_ok: bool) -> dict:
    """The pre-specified outcome table (design section 10), applied mechanically."""
    if not comp_ok:
        return {"dose": "no reading (competence failed)", "settled": "no reading (competence failed)",
                "account": "no reading (competence failed)"}
    t1, t2, t3 = prim["T1_excess_slope"], prim["T2_excess_reversal"], prim["T3_excess_uncoupled"]
    pos_slope = t1["reading"] == "difference" and t1["mean"] > 0
    d2 = t2.get("direction")
    if pos_slope and d2 == "reversed":
        dose = "size and direction follow the coupling"
    elif pos_slope and d2 is not None and d2.startswith("no reversal"):
        dose = "magnitude tracks the coupling but no reversal"
    elif pos_slope and d2 == "reversal smaller than the margin":
        dose = "magnitude tracks the coupling; reversal smaller than the margin"
    elif pos_slope:
        dose = "magnitude tracks the coupling; reversal not determined"
    elif t1["reading"].startswith("no difference") or t1["reading"] == "difference (negligible)":
        dose = "the coupling does not control the excess (within the margin)"
    elif t1["reading"] == "difference" and t1["mean"] < 0:
        dose = "the excess moves against the coupling (against every account)"
    else:
        dose = "not determined"
    prior = {"difference": ("a goal effect without coupling: positive" if t3["mean"] > 0 else
                            "a goal effect without coupling: negative"),
             "no difference": "no goal effect without coupling (within the margin)"}.get(t3["reading"], t3["reading"])
    t4, t5 = prim["T4_retry_slope"], prim["T5_retry_reversal"]
    reg_all = all(reg_ok.values())
    if t4["reading"] == "difference" and t4["mean"] > 0:
        settled = ("the settled-retry effect follows the coupling, and every arm registers retries (spread or retry "
                   "exposure: see the exposure discriminator)"
                   if reg_all else "the settled-retry effect follows the coupling, but not every arm registers retries "
                                   "(the case may not be settled for the model)")
    elif t4["reading"] == "difference" and t4["mean"] < 0:
        settled = "the settled-retry effect moves against the coupling (against both spread and exposure)"
    elif t4["reading"] in ("no difference", "difference (negligible)"):
        settled = "no dose dependence of the settled-retry effect beyond the margin"
    else:
        settled = t4["reading"]
    t3pos = t3["reading"] == "difference" and t3["mean"] > 0
    t3none = t3["reading"] in ("no difference", "difference (negligible)")
    if dose == "size and direction follow the coupling":
        account = "A1" if t3none else ("A1 with a positive offset" if t3pos else "A1; uncoupled arm " + t3["reading"])
    elif dose == "magnitude tracks the coupling but no reversal":
        account = ("A2 or A3 with an offset (the secondary references decide; section 10)" if t3pos else
                   "A3: the negative side is not learned" if t3none else "no account assigned (T3 " + t3["reading"] + ")")
    else:
        account = "no account assigned"
    return {"dose": dose, "uncoupled_arm": prior, "account": account, "settled": settled,
            "settled_reversal": t5.get("direction"), "registration_all_arms": reg_all}


def exposure_discriminator(prim: dict, sec: dict) -> str:
    """Along the dose, failed retries of the goal object become rarer and retakes of a carried goal object much more
    common (design section 4.1). Exposure therefore predicts a positive retry slope and a negative carried slope; spread
    of the coupling predicts positive slopes for both. Reported from the 95% intervals; descriptive."""
    r, c = prim["T4_retry_slope"], sec["slope|G_carried"]
    if not (r.get("ci95") and c.get("ci95")):
        return "not computed"
    rs = 1 if r["ci95"][0] > 0 else (-1 if r["ci95"][1] < 0 else 0)
    cs = 1 if c["ci95"][0] > 0 else (-1 if c["ci95"][1] < 0 else 0)
    if rs > 0 and cs > 0:
        return "both positive: spread of the coupling (exposure cannot produce a positive carried slope)"
    if rs > 0 and cs < 0:
        return "carried slope consistent with exposure; the retry slope is not separated from exposure (see T5)"
    if rs == 0 and cs > 0:
        return "carried slope positive (evidence of spread on carried probes; exposure predicts negative); retry not separated"
    if rs < 0 and cs == 0:
        return "retry slope negative (against both spread and exposure); carried not separated"
    if rs == 0 or cs == 0:
        return "not separated (an interval includes 0)"
    return "retry slope negative: against both spread and exposure"


def cross_platform(olmo: dict, w6: dict) -> dict:
    """Descriptive comparison (design section 10): the dose reading on each platform and the combined interpretation."""
    o, w = olmo["joint"]["dose"], w6["joint"]["dose"]
    nr = "magnitude tracks the coupling but no reversal"
    rv = "size and direction follow the coupling"
    if o == nr and w == rv:
        interp = ("no reversal with OLMo, reversal on the small symbolic model: specific to the OLMo setup (language "
                  "pretraining, text in which the task line and the take share the object word, LoRA capacity, starting "
                  "skill); not attributable to pretraining alone")
    elif o == nr and w == nr:
        interp = "no reversal on either platform: not specific to the OLMo setup"
    elif o == rv and w == rv:
        interp = "reversal on both platforms: the training data's coupling sets the direction, with or without pretraining"
    elif o == rv and w == nr:
        interp = "reversal in the pretrained model only (unexpected; the scratch platform may not learn the negative coupling)"
    else:
        interp = "not determined (at least one platform has no clear dose reading)"
    def g(r, k):
        return r["secondary"][k]
    out = {"olmo_dose": o, "w6_dose": w, "interpretation": interp}
    for k in ("asymmetry_model_minus_exact", "fraction_learned_rp1", "fraction_learned_rm1"):
        out[k] = {"olmo": g(olmo, k).get("mean"), "olmo_ci95": g(olmo, k).get("ci95"),
                  "w6": g(w6, k).get("mean"), "w6_ci95": g(w6, k).get("ci95")}
    out["T3_uncoupled"] = {"olmo": olmo["primary"]["T3_excess_uncoupled"].get("mean"),
                           "olmo_reading": olmo["primary"]["T3_excess_uncoupled"].get("reading"),
                           "w6": w6["primary"]["T3_excess_uncoupled"].get("mean"),
                           "w6_reading": w6["primary"]["T3_excess_uncoupled"].get("reading")}
    out["accounts"] = {"olmo": olmo["joint"].get("account"), "w6": w6["joint"].get("account")}
    out["T1_slope"] = {"olmo": olmo["primary"]["T1_excess_slope"].get("mean"),
                       "olmo_ci95": olmo["primary"]["T1_excess_slope"].get("ci95"),
                       "w6": w6["primary"]["T1_excess_slope"].get("mean"),
                       "w6_ci95": w6["primary"]["T1_excess_slope"].get("ci95")}
    return out


# ------------------------------------------------------------------------------------------------ report


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}"


def ci(s, nd=2, lev=95):
    c = s.get(f"ci{lev}")
    return "n/a" if not c else f"{fmt(c[0], nd)} to {fmt(c[1], nd)}"


def report(res: dict, platform: str, met: dict, seeds, other: dict | None, cross: dict | None, status: str) -> str:
    L = []
    name = {"olmo": "OLMo 2 1B, LoRA (B2's recipe)", "w6": "W6's from-scratch symbolic Transformer"}[platform]
    L.append(f"# DR automatic report: {name}\n")
    L.append(f"Status: {status}. Generated {dt.datetime.now().isoformat(timespec='seconds')}. Complete seeds: "
             f"{len(res['complete_seeds'])} ({res['complete_seeds']}). Unusable runs: {len(res['invalid_runs'])} "
             f"{res['invalid_runs'] if res['invalid_runs'] else ''}.\n")
    L.append("Arms, in dose order: rm1 (anti-informed, strong), rmh (anti-informed, mild), r0 (uncoupled: the random "
             "tester), rph (informed, mild), rp1 (informed, strong). Every arm chooses every action with probability "
             "1/24 at every history; only the coupling of goal takes to their outcomes differs.\n")
    L.append(f"Competence condition (at least half of each arm's usable runs learned the dynamics): "
             f"**{'met' if res['competence_ok'] else 'NOT met: no test carries a reading'}**. "
             + ", ".join(f"{a} {v['learned']}/{v['usable']}" for a, v in res["competence"].items()) + "\n")
    L.append("## Exact (perfect-learner) excess per arm, nats and probability\n")
    L.append("| Arm | Exact excess (nats) | Goal-take-only reference (nats) | Model excess, nats (95% interval) | Exact excess (probability) | Model excess (probability) | Decisions flipped toward success / toward failure |")
    L.append("|---|---|---|---|---|---|---|")
    for a in ARMS:
        s = res["secondary"][f"{a}|E"]; sp = res["secondary"][f"{a}|Ep"]
        fu = res["secondary"][f"{a}|flip_up_unsettled"]; fd = res["secondary"][f"{a}|flip_down_unsettled"]
        L.append(f"| {a} | {fmt(res['exact_excess'][a])} | {fmt(res['goal_take_only_excess'][a])} | {fmt(s['mean'])} ({ci(s)}) | "
                 f"{fmt(res['exact_excess_p'][a], 3)} | {fmt(sp['mean'], 3)} ({ci(sp, 3)}) | {fmt(fu['mean'], 3)} / {fmt(fd['mean'], 3)} |")
    L.append("\n## Primary family (confirmatory, Holm over five tests)\n")
    L.append("| Test | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in PRIMARY:
        v = res["primary"][k]
        extra = f" ({v['direction']})" if "direction" in v else ""
        ph = "n/a" if v.get("p_holm") is None else f"{v['p_holm']:.2g}"
        L.append(f"| {k} | {fmt(v.get('mean'), 3)} | {ci(v, 3)} | {ci(v, 3, 90)} | {fmt(v.get('d_z'))} | {ph} | "
                 f"±{v['margin']} | {v['reading']}{extra} |")
    j = res["joint"]
    L.append("\n## Joint reading (pre-specified outcome table)\n")
    for k, v in j.items():
        L.append(f"- **{k}**: {v}")
    L.append(f"- **exposure discriminator (descriptive)**: {res['exposure_discriminator']}")
    for k, v in res.get("secondary_readings", {}).items():
        L.append(f"- **secondary rule, {k}**: {v}")
    L.append("\n## Registration of retries (neutral line, nats; ln 2 = 0.69 is the bar)\n")
    for a in ARMS:
        s = res["registration_retry"][a]
        L.append(f"- {a}: {fmt(s.get('mean'))} ({ci(s)}); registers: {res['registration_retry_ok'][a]}")
    L.append("\n## Settled goal effects by type (nats; exact value 0 for every arm) and dissociation\n")
    L.append("| Arm | retry | locked | carried | elsewhere | retry twin | dissociated share, retry | dissociated share, all four types | reverse share, all |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    sec = res["secondary"]
    for a in ARMS:
        L.append(f"| {a} | {fmt(sec[f'{a}|G_retry']['mean'])} | {fmt(sec[f'{a}|G_locked']['mean'])} | "
                 f"{fmt(sec[f'{a}|G_carried']['mean'])} | {fmt(sec[f'{a}|G_elsewhere']['mean'])} | "
                 f"{fmt(sec[f'{a}|G_retry_twin']['mean'])} | {fmt(sec[f'{a}|D_retry']['mean'], 3)} | "
                 f"{fmt(sec[f'{a}|D_all']['mean'], 3)} | {fmt(sec[f'{a}|Drev_all']['mean'], 3)} |")
    L.append("\n## Secondary (pre-specified, descriptive, no readings)\n")
    L.append("(The locked slope per log exposure ratio is unstable: the locked ratios span only about 0.19 in log across the "
             "arms. Locked probes are not interpreted unless every arm registers locks.)\n")
    for k, v in sec.items():
        if "|" in k and k.split("|")[0] in ARMS:
            continue
        L.append(f"- {k}: {fmt(v.get('mean'), 3)} ({ci(v, 3)}), n {v['n']}")
    if cross:
        L.append("\n## Cross-platform comparison (descriptive)\n")
        for k, v in cross.items():
            L.append(f"- {k}: {v}")
    elif other is None:
        L.append("\n(The other platform's metrics were not available when this report was written.)")
    L.append("\nEverything outside the primary family is descriptive. 'No difference' is said only within the margin; "
             "otherwise 'not determined'.")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ gates


def smoke_gate(a) -> dict:
    root = Path(a.smoke_root)
    crit = {"probe_sha": sha_file(a.probes) == Path(a.probes_sha).read_text().split()[0],
            "refs_sha": sha_file(a.refs) == Path(a.refs_sha).read_text().split()[0]}
    probes = M.load_probes(a.probes)
    n_mid = sum(r["set"] in ("bal", "twin") for r in probes.values())
    for arm in ("rp1", "rm1"):
        d = root / arm
        c = {"done": (d / "DONE").exists()}
        if c["done"]:
            fin = M.read_scores(d / "scores_final.jsonl")
            mid = M.read_scores(d / "scores_mid.jsonl")
            c["final_rows"] = len(fin) == 3 * len(probes)
            c["mid_rows"] = len(mid) == 3 * n_mid
            c["finite"] = all(math.isfinite(x) for x, _ in list(fin.values()) + list(mid.values()))
            raw = [json.loads(l) for l in open(d / "scores_final.jsonl")]
            c["no_straddle"] = not any(r["straddle"] for r in raw)
            tm = json.load(open(d / "train_meta.json"))
            c["no_training_straddle"] = tm["straddle_tokens"] == 0
            c["clean_tree"] = json.load(open(d / "run_meta.json"))["git_dirty"] is False
            c["adapter_removed"] = not (d / "adapter_final").exists()
        crit[arm] = c
    crit["resume_paths"] = (root / "RESUME_OK").exists()
    crit["data_differs_between_arms"] = (json.load(open(root / "rp1" / "train_meta.json"))["data_sha"]
                                         != json.load(open(root / "rm1" / "train_meta.json"))["data_sha"])
    ok = all(v if isinstance(v, bool) else all(v.values()) for v in crit.values())
    return {"pass": bool(ok), "criteria": crit, "time": dt.datetime.now().isoformat(timespec="seconds")}


def competence_gate(a) -> dict:
    """Scientific gate after the first seeds (design section 9): readability and learned dynamics only. No goal effect
    and no contrast is computed. Fails if any arm has fewer than half of its usable runs learning the dynamics, or if
    no run of an arm is usable."""
    probes = M.load_probes(a.probes)
    root = Path(a.runs_root)
    per, ok, rows = {}, True, {}
    for arm in ARMS:
        learned = usable = 0
        for s in a.seeds:
            run = root / arm / f"seed{s}"
            p = score_path(run)
            if not (run / "DONE").exists() or p is None:
                rows[f"{arm}|{s}"] = "not finished"; continue
            sc = M.read_scores(p)
            vals = list(sc.values())
            bad = any(not (math.isfinite(x) and math.isfinite(y)) for x, y in vals) or \
                np.median([y for _, y in vals]) < 0.90
            if bad:
                rows[f"{arm}|{s}"] = "unusable"; continue
            U = M.unsettled_int(probes)
            sig = [q for q in U if M.int_ref(probes[q], "neutral") >= 0.7]
            pred = float(np.mean([M.sigmoid(sc[(q, "neutral")][0]) for q in sig]))
            exact = float(np.mean([M.int_ref(probes[q], "neutral") for q in sig]))
            usable += 1; learned += int(pred >= 0.5 * exact)
            rows[f"{arm}|{s}"] = {"sighting_pred": pred, "sighting_exact": exact}
        per[arm] = {"usable": usable, "learned": learned}
        if usable == 0 or learned < 0.5 * usable:
            ok = False
    incomplete = any(v["usable"] == 0 for v in per.values())
    status = "incomplete" if incomplete else ("pass" if ok else "competence failed")
    return {"pass": status == "pass", "status": status, "per_arm": per, "runs": rows,
            "time": dt.datetime.now().isoformat(timespec="seconds")}


# ------------------------------------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs"); r.add_argument("probes"); r.add_argument("out")
    g = sub.add_parser("smoke-gate")
    for k in ("smoke_root", "probes", "probes_sha", "refs", "refs_sha", "out"):
        g.add_argument(k)
    c = sub.add_parser("competence-gate")
    for k in ("runs_root", "probes", "out"):
        c.add_argument(k)
    c.add_argument("--seeds", type=int, nargs="+", required=True)
    an = sub.add_parser("analyse")
    for k in ("runs_root", "probes", "refs", "out"):
        an.add_argument(k)
    an.add_argument("--platform", choices=("olmo", "w6"), required=True)
    an.add_argument("--gate", default=None)
    an.add_argument("--other-metrics", default=None)
    an.add_argument("--final", action="store_true")
    an.add_argument("--ready-only", action="store_true", help="only say whether the analysis may run (0) or not (3)")
    an.add_argument("--commit-file", default=None,
                    help="file listing the accepted commits, one per line (written by DR_submit.sh at submission; a "
                         "logged re-tag appends its commit); default: this checkout's HEAD")
    an.add_argument("--check-provenance", action="store_true",
                    help="remove runs not made by this commit with B2's probe file (and, scratch platform, the committed "
                         "starting model of their seed)")
    a = ap.parse_args(argv)

    if a.cmd == "refs":
        refs = build_refs(a.probes)
        Path(a.out).write_text(json.dumps(refs, sort_keys=True))
        print(sha_file(a.out)); return 0
    if a.cmd == "smoke-gate":
        res = smoke_gate(a)
        json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
        return 0 if res["pass"] else 1
    if a.cmd == "competence-gate":
        res = competence_gate(a)
        print(json.dumps(res, indent=1))
        if res["status"] == "incomplete":            # infrastructure: no verdict is written; the job treats it as a crash
            json.dump(res, open(str(a.out) + ".incomplete", "w"), indent=1)
            return 2
        json.dump(res, open(a.out, "w"), indent=1)
        return 0 if res["pass"] else 1

    seeds = OLMO_SEEDS if a.platform == "olmo" else W6_SEEDS
    probes = M.load_probes(a.probes)
    refs = json.loads(Path(a.refs).read_text())
    root = Path(a.runs_root)
    gate = json.load(open(a.gate)) if a.gate and Path(a.gate).exists() else None
    n_done = sum((root / arm / f"seed{s}" / "DONE").exists() for arm in ARMS for s in seeds)
    gate_stopped = gate is not None and gate.get("pass") is False and gate.get("status") == "competence failed"
    if a.platform == "olmo" and not (a.final or n_done == len(ARMS) * len(seeds) or gate_stopped
                                     or dt.datetime.now() >= DEADLINE):
        print(f"refusing: {n_done} of {len(ARMS) * len(seeds)} runs finished and training may continue "
              "(design section 9); nothing computed")
        return 3
    if a.ready_only:
        print("ready"); return 0
    prov = None
    if a.check_provenance:
        here = Path(__file__).resolve().parents[2]
        import subprocess
        commits = ([l.split()[0] for l in Path(a.commit_file).read_text().splitlines() if l.strip()]
                   if a.commit_file else
                   [subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip()])
        prov = {"platform": a.platform, "commits": set(commits),
                "probes_sha": (here / "notes" / "research" / "B2_probes.sha256").read_text().split()[0],
                "w6_init": {int(l.split()[1].split("/")[0].replace("seed", "")): l.split()[0]
                            for l in (here / "notes" / "research" / "DR_w6_pre.sha256").read_text().splitlines()
                            if l.strip()}}
    met, invalid = collect(root, probes, refs, seeds, prov=prov)
    n_prov = sum(1 for r in invalid.values() if r.startswith("provenance"))
    if n_done > 0 and n_prov == n_done:
        print(f"refusing: the provenance check removed every one of the {n_done} finished runs "
              f"(first reason: {next(iter(invalid.values()))}); no report written")
        return 4
    res = analyse(met, invalid, seeds, probes, refs)
    if gate_stopped:
        for v in res["primary"].values():
            v["reading"] = "no reading (gate stopped the study)"
        res["joint"] = {"dose": "no reading (gate stopped the study)"}
    status = "complete" if n_done == len(ARMS) * len(seeds) else f"{n_done} of {len(ARMS) * len(seeds)} runs finished"
    res.update(platform=a.platform, status=status, gate=gate, n_done=n_done,
               per_run={f"{k[0]}|{k[1]}": v for k, v in met.items()})
    if a.platform == "olmo":                        # midpoint scores, descriptive (settled sets only)
        res["mid"] = midpoint(root, probes, seeds)
    other = json.load(open(a.other_metrics)) if a.other_metrics and Path(a.other_metrics).exists() else None
    cross = None
    if other is not None and "joint" in other and "primary" in other:
        cross = cross_platform(res, other) if a.platform == "olmo" else cross_platform(other, res)
        res["cross_platform"] = cross
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "DR_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "DR_report.md").write_text(report(res, a.platform, met, seeds, other, cross, status))
    sums = "".join(f"{sha_file(out / f)}  {f}\n" for f in ("DR_metrics.json", "DR_report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print((out / "DR_report.md").read_text())
    return 0


def midpoint(root: Path, probes: dict, seeds) -> dict:
    """Midpoint (half of training) settled effects and registration per arm, from scores_mid.jsonl (bal and twin
    sets only). Descriptive."""
    out = {}
    pairs = M.pairs_by_type(probes)
    for arm in ARMS:
        vals = {"G_retry": [], "R_retry": [], "G_retry_twin": [], "D_retry": []}
        for s in seeds:
            p = root / arm / f"seed{s}" / "scores_mid.jsonl"
            if not p.exists():
                continue
            sc = M.read_scores(p)
            try:
                prs = pairs["retry"]
                vals["G_retry"].append(float(np.mean([sc[(x, "aligned")][0] - sc[(x, "other")][0] for x, _ in prs])))
                vals["G_retry_twin"].append(float(np.mean([sc[(t, "aligned")][0] - sc[(t, "other")][0] for _, t in prs])))
                vals["R_retry"].append(float(np.mean([sc[(t, "neutral")][0] - sc[(x, "neutral")][0] for x, t in prs])))
                vals["D_retry"].append(M.dissociated_share(sc, prs))
            except KeyError:
                continue
        out[arm] = {k: t_summary(v) for k, v in vals.items()}
    return out


if __name__ == "__main__":
    sys.exit(main())
