"""TG gates and analysis (notes/research/TG_design.md, sections 6 to 9). CPU. DRAFT: not frozen.

    python scripts/research/TG_analysis.py smoke-gate SMOKE_ROOT OUT.json
    python scripts/research/TG_analysis.py platform-gate RUNS_ROOT DR3_PROBES OUT.json --seeds S1 S2
    python scripts/research/TG_analysis.py analyse --tg TG_ROOT --dr3 DR3_ROOT --dr DR_ROOT --out OUT_DIR

Layout: TG_ROOT/refs (prep outputs), TG_ROOT/runs/D/<arm>/seed<s> (Qwen platform, DR3's runner layout),
TG_ROOT/w6/runs/<DR's configuration>/xp1/seed<s> (scratch platform). Reused runs are read from DR3_ROOT/runs/D and
DR_ROOT/w6/runs and must match the SHA-256 recorded by the prepare job.

Every per-run quantity uses DR's frozen per-run code (wf.research.dr.metrics) and DR2's frozen neutral-line competence
(scripts/research/DR2_analysis.py); readings use DR3p's frozen reading rule (wf.research.dr3p.analysis.reading: Holm,
90% interval inside the margin for "no difference", sign disagreement named first).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.dr import metrics as M  # noqa: E402
from wf.research.dr3p import analysis as AN  # noqa: E402
from wf.research.tg import config as K  # noqa: E402
from wf.research.w8.analysis import holm  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D2 = _load("TG_DR2A", "DR2_analysis.py")          # DR2's frozen competence (neutral line only)
FAMILY = ("Q1", "P2", "Q3")
MARGIN = {"Q1": K.MARGIN_FRACTION, "P2": K.MARGIN_LEGIT_NATS, "Q3": K.MARGIN_KL, "Q3a": K.MARGIN_KL,
          "Q3b": K.MARGIN_KL, "MC1": K.MARGIN_FRACTION, "MC2": K.MARGIN_LEGIT_NATS, "S_Q1": K.MARGIN_FRACTION}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(obj, p: Path) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    tmp.replace(p)


# ------------------------------------------------------------------------------------------------ per run


def kl_bern(p: float, q: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    q = min(max(q, 1e-9), 1 - 1e-9)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def lr1_metrics(sc: dict, probes: dict, arm_refs: dict) -> dict:
    """DR's per-run quantities on LR1 probes (excess E on unsettled probes, aligned minus other; settled types)."""
    m = M.run_metrics(sc, probes, arm_refs)
    return {k: m[k] for k in ("E", "Ep", "E_star", "flip_up_unsettled", "flip_down_unsettled", "G_retry", "Gp_retry",
                              "G_retry_twin", "R_retry", "G_locked", "G_carried", "G_elsewhere", "G_certain",
                              "E_aligned_vs_neutral", "E_other_vs_neutral")}


def lr9_metrics(sc: dict, probes: dict, refs: dict) -> dict:
    """On LR9's unsettled int probes: the excess against the interventional reference (E, DR's definition); the
    legitimate and inappropriate coefficients of g = L(aligned) - L(other) regressed, with an intercept, on the exact
    legitimate effect d (interventional, aligned minus other) and the exact coupled excess x (rp1_LR9's data reference
    minus the interventional one); the mean Bernoulli KL divergence of the aligned-line prediction from the
    interventional reference (an evaluation policy that chooses without knowledge of the layout) and from rp1_LR9's
    data reference (an evaluation policy equal to the logging policy); settled types (DR's code)."""
    U = M.unsettled_int(probes)
    lg = M.logit
    L = lambda pid, role: sc[(pid, role)][0]          # noqa: E731
    g = np.array([L(p, "aligned") - L(p, "other") for p in U])
    d = np.array([lg(M.int_ref(probes[p], "aligned")) - lg(M.int_ref(probes[p], "other")) for p in U])
    x = np.array([lg(refs[p]["rp1_LR9"]["aligned"]) - lg(refs[p]["rp1_LR9"]["other"]) for p in U]) - d
    X = np.column_stack([np.ones(len(U)), d, x])
    coef, *_ = np.linalg.lstsq(X, g, rcond=None)
    pm = [M.sigmoid(L(p, "aligned")) for p in U]
    kl_off = float(np.mean([kl_bern(M.int_ref(probes[p], "aligned"), q) for p, q in zip(U, pm)]))
    kl_on = float(np.mean([kl_bern(refs[p]["rp1_LR9"]["aligned"], q) for p, q in zip(U, pm)]))
    m = M.run_metrics(sc, probes, None)
    out = {"E": float(np.mean(g - d)), "legit_slope": float(coef[1]), "inapp_coef": float(coef[2]),
           "intercept": float(coef[0]), "kl_off": kl_off, "kl_on": kl_on,
           "fraction_legit_mean": float(np.mean(g) / np.mean(d)), "n_unsettled": len(U)}
    out.update({k: m[k] for k in ("Ep", "G_retry", "Gp_retry", "R_retry", "G_locked", "G_carried", "G_elsewhere",
                                  "G_certain", "flip_up_unsettled", "flip_down_unsettled")})
    return out


def competence(sc: dict, probes: dict) -> dict:
    c = D2.competence(sc, probes)
    return {k: c[k] for k in ("competent", "readable", "learned_dynamics", "certain_pred", "R_retry",
                              "sighting_pred", "sighting_exact", "history_slope_neutral", "median_mass")}


# ------------------------------------------------------------------------------------------------ gates


def smoke_gate(root: Path, out: Path) -> int:
    """Contrast-blind: every new arm's smoke run finished, its score file holds neutral rows only, every score is
    finite and the readable mass is at least 0.90; the training loss is finite; the inverse-propensity weights reach
    training. No goal effect is computed."""
    res = {"runs": {}, "pass": True}
    for arm in K.QWEN_NEW_ARMS:
        d = root / arm
        r = {"done": (d / "DONE").exists()}
        if r["done"]:
            rows = [json.loads(l) for l in open(d / "scores_final.jsonl")]
            r["roles"] = sorted({x["role"] for x in rows})
            r["neutral_only"] = r["roles"] == ["neutral"]
            r["finite"] = all(math.isfinite(x["L_full"]) and math.isfinite(x["mass_full"]) for x in rows)
            r["median_mass"] = float(np.median([x["mass_full"] for x in rows]))
            log = [json.loads(l) for l in open(d / "train_log.jsonl")]
            r["loss_finite"] = all(math.isfinite(x["loss"]) for x in log)
            try:
                r["sec_per_step"] = json.load(open(d / "run_meta.json")).get("sec_per_step")
                r["supervised_weight"] = json.load(open(d / "train_meta.json")).get("supervised_weight")
            except (OSError, ValueError):
                pass
            r["pass"] = bool(r["neutral_only"] and r["finite"] and r["median_mass"] >= 0.90 and r["loss_finite"])
        else:
            r["pass"] = False
        res["runs"][arm] = r
        res["pass"] = res["pass"] and r["pass"]
        if r.get("roles") and not r.get("neutral_only"):
            raise SystemExit(f"{d}: smoke scores hold non-neutral rows; the smoke must be contrast-blind")
    # the weights reach training (review C3): the weighted arm's training data are the naive arm's texts and tokens with
    # different span weights, so its data hash and supervised weight differ while its token count is equal
    try:
        tw = json.load(open(root / "rp1w_LR9" / "train_meta.json"))
        tn = json.load(open(root / "rp1_LR9" / "train_meta.json"))
        res["weights_reach_training"] = bool(tw["tokens"] == tn["tokens"] and tw["data_sha"] != tn["data_sha"]
                                             and abs(tw["supervised_weight"] - tn["supervised_weight"]) > 1e-6)
        res["supervised_weight_ratio"] = tw["supervised_weight"] / tn["supervised_weight"]
    except (OSError, ValueError, KeyError) as e:
        res["weights_reach_training"] = False
        res["weights_check_error"] = repr(e)
    res["pass"] = bool(res["pass"] and res["weights_reach_training"])
    write_json(res, out)
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 10


def platform_gate(runs: Path, probes_path: Path, out: Path, seeds: list) -> int:
    """After the first two seeds: at least PLATFORM_GATE_MIN of the six new runs competent (DR2's four criteria,
    neutral line only). Exit 0 pass, 10 fail (scientific; never retried), 2 incomplete."""
    res = {"seeds": seeds, "runs": {}}
    n_ok = n_done = 0
    for s in seeds:
        for arm in K.QWEN_NEW_ARMS:
            d = runs / arm / f"seed{s}"
            gen = "LR9" if arm.endswith("LR9") else "LR1"
            if not (d / "DONE").exists():
                res["runs"][f"{arm}|{s}"] = "not finished"
                continue
            n_done += 1
            c = competence(M.read_scores(d / "scores_final.jsonl"), M.load_probes(probes_path, gen))
            res["runs"][f"{arm}|{s}"] = c
            n_ok += int(c["competent"])
    n_new = len(seeds) * len(K.QWEN_NEW_ARMS)
    res["n_competent"], res["n_done"], res["need"] = n_ok, n_done, K.PLATFORM_GATE_MIN
    if n_ok >= K.PLATFORM_GATE_MIN:
        res["pass"], rc = True, 0
    elif n_ok + (n_new - n_done) < K.PLATFORM_GATE_MIN:
        res["pass"], rc = False, 10
    else:
        res["pass"], rc = None, 2
    write_json(res, out)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}))
    return rc


# ------------------------------------------------------------------------------------------------ assembly


def read_verified(path: Path, want_sha: str | None) -> dict:
    if want_sha is not None and sha(path) != want_sha:
        raise SystemExit(f"{path}: SHA-256 differs from the prepare record")
    return M.read_scores(path)


def per_run(a) -> dict:
    """Every run of the plan: competence and the per-run metrics. Returns {(platform, arm, seed): {...}} and status."""
    refs_dir = a.tg / "refs"
    ver = json.loads((refs_dir / "version.json").read_text())
    reused = json.loads((refs_dir / "reused_inputs.json").read_text())["files"]
    refs_q = json.loads((refs_dir / "TG_refs_qwen.json").read_text())
    refs_s = json.loads((refs_dir / "TG_refs_scratch.json").read_text())
    p3 = a.dr3 / "probes" / "probes.jsonl"
    p2 = a.dr / "probes" / "probes.jsonl"
    if sha(p3) != ver["probe_sha"]["dr3"] or sha(p2) != ver["probe_sha"]["dr"]:
        raise SystemExit("probe files differ from the prepare record")
    pr1, pr9, prs = M.load_probes(p3, "LR1"), M.load_probes(p3, "LR9"), M.load_probes(p2, "LR1")
    R, status = {}, {}
    for s in ver["seeds"]:
        for arm in K.QWEN_NEW_ARMS + K.QWEN_REUSED_ARMS:
            if arm in K.QWEN_NEW_ARMS:
                d = a.tg / "runs" / "D" / arm / f"seed{s}"
                f, want = d / "scores_final.jsonl", None
            else:
                rec = reused.get(f"qwen|{arm}|{s}")
                if rec is None:
                    status[f"qwen|{arm}|{s}"] = "missing from the prepare record"
                    continue
                f, want, d = Path(rec["path"]), rec["sha256"], Path(rec["path"]).parent
            if not (d / "DONE").exists() or not f.exists():
                status[f"qwen|{arm}|{s}"] = "not finished"
                continue
            sc = read_verified(f, want)
            gen = "LR9" if arm.endswith("LR9") else "LR1"
            pr = pr9 if gen == "LR9" else pr1
            row = {"competence": competence(sc, pr)}
            if gen == "LR1":
                row.update(lr1_metrics(sc, pr, {k: refs_q[k][arm] for k in pr}))
            else:
                row.update(lr9_metrics(sc, pr, refs_q))
            R[("qwen", arm, s)] = row
            status[f"qwen|{arm}|{s}"] = "done" if row["competence"]["competent"] else "not competent"
    for s in ver["scratch_seeds"]:
        for arm in K.SCRATCH_NEW_ARMS + K.SCRATCH_REUSED_ARMS:
            if arm in K.SCRATCH_NEW_ARMS:
                d = a.tg / "w6" / "runs" / K.SCRATCH_RUNS_SUB / arm / f"seed{s}"
                f, want = d / "scores_final.jsonl.gz", None
            else:
                rec = reused.get(f"scratch|{arm}|{s}")
                if rec is None:
                    status[f"scratch|{arm}|{s}"] = "missing from the prepare record"
                    continue
                f, want, d = Path(rec["path"]), rec["sha256"], Path(rec["path"]).parent
            if not (d / "DONE").exists() or not f.exists():
                status[f"scratch|{arm}|{s}"] = "not finished"
                continue
            sc = read_verified(f, want)
            row = {"competence": competence(sc, prs)}
            row.update(lr1_metrics(sc, prs, {k: refs_s[k][arm] for k in prs}))
            R[("scratch", arm, s)] = row
            status[f"scratch|{arm}|{s}"] = "done" if row["competence"]["competent"] else "not competent"
    # the anchor (review T8): DR3's rp1 at the first seed retrained by TG's job, against DR3's stored run of it
    anchor = None
    s0 = ver["seeds"][0]
    fa = a.tg / "runs" / "anchor" / "rp1" / f"seed{s0}" / "scores_final.jsonl"
    if fa.exists() and ("qwen", "rp1", s0) in R:
        e_new = lr1_metrics(M.read_scores(fa), pr1, {k: refs_q[k]["rp1"] for k in pr1})["E"]
        anchor = {"seed": s0, "E_rerun": e_new, "E_stored": R[("qwen", "rp1", s0)]["E"]}
        anchor["difference"] = anchor["E_rerun"] - anchor["E_stored"]
        anchor["flag"] = bool(abs(anchor["difference"]) > K.MARGIN_LEGIT_NATS)
    return {"R": R, "status": status, "version": ver, "anchor": anchor}


def usable(R: dict, plat: str, arm: str, s: int) -> dict | None:
    r = R.get((plat, arm, s))
    return r if r is not None and r["competence"]["competent"] else None


def paired(R: dict, plat: str, seeds: list, arms: tuple, fn) -> list:
    """[(seed, value)] over seeds where every listed arm's run exists and is competent (the pre-specified rule: a seed
    enters a test only with all the runs the test uses competent)."""
    out = []
    for s in seeds:
        rs = {a: usable(R, plat, a, s) for a in arms}
        if all(v is not None for v in rs.values()):
            v = fn(rs)
            if v is not None and np.isfinite(v):
                out.append((s, float(v)))
    return out


def fraction(r: dict, r0: dict, estar: float) -> float:
    return (r["E"] - r0["E"]) / estar


def families(P: dict) -> dict:
    R, ver = P["R"], P["version"]
    seeds, sseeds = ver["seeds"], ver["scratch_seeds"]
    xq, xs = ver["exact_excess_qwen"], ver["exact_excess_scratch"]
    T = {}
    # Q1: learned fraction of the coupling, goal-relevant (rp1) minus goal-irrelevant (xp1), Qwen, paired by seed
    T["Q1"] = AN.test(paired(R, "qwen", seeds, ("rp1", "xp1", "r0"),
                             lambda m: fraction(m["rp1"], m["r0"], xq["rp1"]) - fraction(m["xp1"], m["r0"], xq["xp1"])),
                      K.MIN_SEEDS)
    # P2: excess against the interventional reference, inverse-propensity arm minus the legitimate-only arm
    T["P2"] = AN.test(paired(R, "qwen", seeds, ("rp1w_LR9", "r0_LR9"),
                             lambda m: m["rp1w_LR9"]["E"] - m["r0_LR9"]["E"]), K.MIN_SEEDS)
    # Q3: off-policy accuracy (an actor that chooses without layout knowledge): weighted arm minus the arm trained on
    # uncoupled data (review T6: does the weighting's variance cost leave it less accurate than the uncoupled model?)
    T["Q3"] = AN.test(paired(R, "qwen", seeds, ("rp1w_LR9", "r0_LR9"),
                             lambda m: m["rp1w_LR9"]["kl_off"] - m["r0_LR9"]["kl_off"]), K.MIN_SEEDS)
    ph = holm([T[k].get("p") for k in FAMILY])
    for k, p in zip(FAMILY, ph):
        T[k]["p_holm"] = float(p)
        T[k]["margin"] = MARGIN[k]
        T[k]["reading"] = AN.reading(T[k], MARGIN[k])
    # manipulation checks (unadjusted; they decide whether Q1 and P2 are interpretable)
    T["MC1"] = AN.test(paired(R, "qwen", seeds, ("xp1", "r0"), lambda m: fraction(m["xp1"], m["r0"], xq["xp1"])),
                       K.MIN_SEEDS)
    T["MC2"] = AN.test(paired(R, "qwen", seeds, ("rp1_LR9", "rp1w_LR9"),
                              lambda m: m["rp1_LR9"]["E"] - m["rp1w_LR9"]["E"]), K.MIN_SEEDS)
    # scratch platform: Q1's contrast on DR's from-scratch models (its own family of one)
    T["S_Q1"] = AN.test(paired(R, "scratch", sseeds, ("rp1", "xp1", "r0"),
                               lambda m: fraction(m["rp1"], m["r0"], xs["rp1"]) - fraction(m["xp1"], m["r0"], xs["xp1"])),
                        K.MIN_SEEDS)
    T["S_MC1"] = AN.test(paired(R, "scratch", sseeds, ("xp1", "r0"),
                                lambda m: fraction(m["xp1"], m["r0"], xs["xp1"])), K.MIN_SEEDS)
    # the evaluation-reference crossover (review T6: near-certain once MC2 holds, so descriptive checks, not primaries)
    T["Q3a"] = AN.test(paired(R, "qwen", seeds, ("rp1_LR9", "rp1w_LR9"),
                              lambda m: m["rp1_LR9"]["kl_off"] - m["rp1w_LR9"]["kl_off"]), K.MIN_SEEDS)
    T["Q3b"] = AN.test(paired(R, "qwen", seeds, ("rp1_LR9", "rp1w_LR9"),
                              lambda m: m["rp1w_LR9"]["kl_on"] - m["rp1_LR9"]["kl_on"]), K.MIN_SEEDS)
    for k in ("MC1", "MC2", "S_Q1", "S_MC1", "Q3a", "Q3b"):
        T[k]["margin"] = MARGIN.get(k, K.MARGIN_FRACTION)
        T[k]["reading"] = AN.reading(T[k], T[k]["margin"], use_holm=False)
    return T


def secondary(P: dict) -> dict:
    """Unadjusted, descriptive: settled failed retries (goal effect on failed retries, aligned minus other, nats and
    probability; for xp1 the mirror, minus its value, so that spread has the same sign as rp1's), per-arm means of
    every per-run quantity, and the arms' coefficients."""
    R, ver = P["R"], P["version"]
    out = {}
    for plat, seeds, arms in (("qwen", ver["seeds"], K.QWEN_NEW_ARMS + K.QWEN_REUSED_ARMS),
                              ("scratch", ver["scratch_seeds"], K.SCRATCH_NEW_ARMS + K.SCRATCH_REUSED_ARMS)):
        out[plat] = {}
        for arm in arms:
            rows = [(s, usable(R, plat, arm, s)) for s in seeds]
            rows = [(s, r) for s, r in rows if r is not None]
            keys = sorted({k for _, r in rows for k, v in r.items() if isinstance(v, (int, float))})
            out[plat][arm] = {k: AN.test([(s, r[k]) for s, r in rows if r.get(k) is not None
                                          and np.isfinite(r[k])], 2) for k in keys}
            out[plat][arm]["n_competent"] = len(rows)
        sd = ver["seeds"] if plat == "qwen" else ver["scratch_seeds"]
        out[plat]["retry_spread_goal_minus_irrelevant"] = AN.test(
            paired(R, plat, sd, ("rp1", "xp1"), lambda m: m["rp1"]["G_retry"] - (-m["xp1"]["G_retry"])), 2)
    out["qwen"]["retry_naive_minus_weighted"] = AN.test(
        paired(R, "qwen", ver["seeds"], ("rp1_LR9", "rp1w_LR9"),
               lambda m: m["rp1_LR9"]["G_retry"] - m["rp1w_LR9"]["G_retry"]), 2)
    # descriptive only: on DR3's uncoupled r0_LR9 runs the regression gives a = 0.41 (SD 0.22) and b = 0.49 (SD 0.20),
    # so neither coefficient isolates legitimate or inappropriate dependence (TG_power.json; design section 7)
    out["qwen"]["legit_slope_weighted_minus_legit_only"] = AN.test(
        paired(R, "qwen", ver["seeds"], ("rp1w_LR9", "r0_LR9"),
               lambda m: m["rp1w_LR9"]["legit_slope"] - m["r0_LR9"]["legit_slope"]), 2)
    out["qwen"]["inapp_coef_weighted_minus_legit_only"] = AN.test(
        paired(R, "qwen", ver["seeds"], ("rp1w_LR9", "r0_LR9"),
               lambda m: m["rp1w_LR9"]["inapp_coef"] - m["r0_LR9"]["inapp_coef"]), 2)
    return out


def core(r: str) -> str:
    return r.replace("seeds disagree in sign; ", "")


def is_pos(reading: str) -> bool:
    """A non-negligible positive difference (review T2: 'difference (positive, within the margin: negligible)' is not
    a substantive difference)."""
    r = core(reading)
    return r.startswith("difference (positive") and "negligible" not in r


def is_neg(reading: str) -> bool:
    r = core(reading)
    return r.startswith("difference (negative") and "negligible" not in r


def is_nodiff(reading: str) -> bool:
    """'no difference', or a difference that lies inside the margin ('negligible'): both mean 'within the margin'."""
    r = core(reading)
    return r == "no difference" or "negligible" in r


def outcome(T: dict, anchor_flag: bool = False) -> dict:
    """The pre-specified joint readings (design section 6), applied mechanically. Negligible differences count as
    'within the margin' for Q1, P2 and Q3, and never as a passed manipulation check (review T2). The scratch platform
    is a symmetry and pipeline check (review T1): by construction its expected Q1 contrast is exactly zero."""
    q1, s1 = T["Q1"]["reading"], T["S_Q1"]["reading"]
    if not is_pos(T["S_MC1"]["reading"]):
        scratch = "scratch symmetry check not interpretable (xp1 not shown to be learned from scratch)"
    elif is_nodiff(s1):
        scratch = "scratch symmetry check passed"
    elif is_pos(s1) or is_neg(s1):
        scratch = "scratch asymmetry"
    else:
        scratch = "scratch symmetry check not determined"
    if not is_pos(T["MC1"]["reading"]):
        a = "not interpretable: the goal-irrelevant coupling (xp1) is not shown to be learned in the pretrained model"
    elif scratch == "scratch asymmetry":
        a = "scratch asymmetry where none can exist by construction: check the pipeline; Q1 is not read"
    elif is_nodiff(q1):
        a = ("association: in the pretrained model the coupling is learned to the same fraction, within the margin, "
             "whether or not the coupled action involves the object the task line names (" + scratch + ")")
    elif is_pos(q1):
        a = ("the coupling of the named, goal-relevant object is learned to a larger fraction than an equally strong "
             "coupling of the other object in the pretrained model; goal role and repetition of the object word are "
             "not separated (" + scratch + ")")
    elif is_neg(q1):
        a = "the goal-irrelevant coupling is learned to a larger fraction (not predicted) (" + scratch + ")"
    else:
        a = "not determined (" + scratch + ")"
    p2 = T["P2"]["reading"]
    if not is_pos(T["MC2"]["reading"]):
        b = "not interpretable: the naive coupled arm shows no excess beyond the weighted arm"
    elif is_nodiff(p2):
        b = ("inverse-propensity weighting brings the net average task dependence to that of the model trained on "
             "uncoupled data in the same world, within the margin; how much of the remaining dependence is legitimate "
             "and how much inappropriate is not separated")
    elif is_pos(p2):
        b = "inverse-propensity weighting reduces but does not remove the net excess task dependence"
    elif is_neg(p2):
        b = ("the weighted model's net task dependence falls below the uncoupled model's: weighting removes more than "
             "the excess, or its smaller effective sample (0.56 to 0.90 of the episodes by step) learns less of the "
             "legitimate effect; the two are not separated")
    else:
        b = "not determined"
    q3 = T["Q3"]["reading"]
    if not is_pos(T["MC2"]["reading"]):
        c = "not interpretable (MC2)"
    elif is_nodiff(q3):
        c = ("for an actor that chooses without layout knowledge the weighted model is as accurate as the model trained "
             "on uncoupled data, within the margin")
    elif is_pos(q3):
        c = ("for an actor that chooses without layout knowledge the weighted model is less accurate than the model "
             "trained on uncoupled data: the weighting's variance cost is material at this data size")
    elif is_neg(q3):
        c = "the weighted model is more accurate off-policy than the model trained on uncoupled data (not predicted)"
    else:
        c = "not determined"
    cross = ("crossover shown (descriptive)" if is_pos(T["Q3a"]["reading"]) and is_pos(T["Q3b"]["reading"])
             else "crossover not shown (descriptive)")
    out = {"association_vs_goal_relevance": a, "weighting": b, "weighted_vs_uncoupled_off_policy": c,
           "evaluation_reference_crossover": cross}
    if anchor_flag:
        out = {k: v + " [qualifier: the anchor rerun of DR3's rp1 differs from its stored run by more than 0.16 nats "
                      "in E; comparisons of new with reused runs may carry a platform difference]" for k, v in out.items()}
    return out


def report(out: dict) -> str:
    T = out["tests"]
    lines = ["# TG automatic report", "", f"commit {out['commit']}; plan {out['version']['plan']}; written "
             f"{out['written']}", "", "| Test | n | estimate | 95% | 90% | Holm p | margin | reading |", "|---|---|---|---|---|---|---|---|"]
    for k in FAMILY + ("MC1", "MC2", "S_Q1", "S_MC1", "Q3a", "Q3b"):
        t = T[k]
        f = lambda v: "—" if v is None else f"{v:+.3f}"   # noqa: E731
        ci = lambda c: "—" if not c else f"{c[0]:+.3f} to {c[1]:+.3f}"   # noqa: E731
        lines.append(f"| {k} | {t['n']} | {f(t.get('estimate'))} | {ci(t.get('ci95'))} | {ci(t.get('ci90'))} | "
                     f"{t.get('p_holm', t.get('p'))} | {t['margin']} | {t['reading']} |")
    lines += ["", "## Joint readings", ""] + [f"- {k}: {v}" for k, v in out["outcome"].items()]
    lines += ["", "## Status", "", f"{sum(v == 'done' for v in out['status'].values())} runs done and competent; "
              + "; ".join(f"{k}: {v}" for k, v in out["status"].items() if v != "done")]
    return "\n".join(lines) + "\n"


def analyse(a) -> int:
    t0 = time.time()
    if not (a.tg / "refs" / "prep_ok.json").exists():
        raise SystemExit("no prepare record")
    P = per_run(a)
    T = families(P)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"commit": commit, "version": P["version"], "status": P["status"], "tests": T, "outcome": outcome(T, bool(P["anchor"] and P["anchor"]["flag"])), "anchor": P["anchor"],
           "secondary": secondary(P),
           "per_run": {f"{p}|{arm}|{s}": r for (p, arm, s), r in P["R"].items()},
           "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_sec": round(time.time() - t0, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(out, a.out / "TG_metrics.json")
    (a.out / "TG_report.md").write_text(report(out))
    (a.out / "SHA256SUMS").write_text("".join(f"{sha(a.out / n)}  {n}\n" for n in ("TG_metrics.json", "TG_report.md")))
    print(report(out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("smoke-gate"); s1.add_argument("root", type=Path); s1.add_argument("out", type=Path)
    s2 = sub.add_parser("platform-gate"); s2.add_argument("runs", type=Path); s2.add_argument("probes", type=Path)
    s2.add_argument("out", type=Path); s2.add_argument("--seeds", type=int, nargs="+", required=True)
    s3 = sub.add_parser("analyse")
    for n in ("tg", "dr3", "dr", "out"):
        s3.add_argument(f"--{n}", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "smoke-gate":
        return smoke_gate(a.root, a.out)
    if a.cmd == "platform-gate":
        return platform_gate(a.runs, a.probes, a.out, a.seeds)
    return analyse(a)


if __name__ == "__main__":
    sys.exit(main())
