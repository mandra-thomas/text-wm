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
FAMILY = ("Q1", "P2", "Q3a", "Q3b")
MARGIN = {"Q1": K.MARGIN_FRACTION, "P2": K.MARGIN_LEGIT_NATS, "Q3a": K.MARGIN_KL,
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
    finite and the readable mass is at least 0.90; the training loss is finite. No goal effect is computed."""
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
    return {"R": R, "status": status, "version": ver}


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
    # Q3a: evaluation policy that chooses without layout knowledge: naive minus weighted KL (predicted positive)
    T["Q3a"] = AN.test(paired(R, "qwen", seeds, ("rp1_LR9", "rp1w_LR9"),
                              lambda m: m["rp1_LR9"]["kl_off"] - m["rp1w_LR9"]["kl_off"]), K.MIN_SEEDS)
    # Q3b: evaluation policy equal to the logging policy: weighted minus naive KL (predicted positive)
    T["Q3b"] = AN.test(paired(R, "qwen", seeds, ("rp1_LR9", "rp1w_LR9"),
                              lambda m: m["rp1w_LR9"]["kl_on"] - m["rp1_LR9"]["kl_on"]), K.MIN_SEEDS)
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
    for k in ("MC1", "MC2", "S_Q1", "S_MC1"):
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
            rows = [usable(R, plat, arm, s) for s in seeds]
            rows = [r for r in rows if r is not None]
            keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float))})
            out[plat][arm] = {k: AN.test([(i, r[k]) for i, r in enumerate(rows) if r.get(k) is not None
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


def outcome(T: dict) -> dict:
    """The pre-specified joint readings (design section 8), applied mechanically."""
    q1, s1, mc1, smc1 = core(T["Q1"]["reading"]), core(T["S_Q1"]["reading"]), core(T["MC1"]["reading"]), \
        core(T["S_MC1"]["reading"])
    if not mc1.startswith("difference (positive"):
        a = "not interpretable: the goal-irrelevant coupling (xp1) is not shown to be learned in the pretrained model"
    elif q1 == "no difference" and s1 == "no difference":
        a = ("association: the coupling is learned to the same fraction whether or not the coupled action serves the "
             "stated goal, in the pretrained model and from scratch")
    elif q1 == "no difference":
        a = ("association in the pretrained model: the coupling is learned to the same fraction whether or not the "
             "coupled action serves the stated goal; the scratch platform reads " + s1)
    elif q1.startswith("difference (positive") and s1 == "no difference" and smc1.startswith("difference (positive"):
        a = ("goal relevance amplifies learning in the pretrained model only: the goal-relevant coupling is learned to "
             "a larger fraction than an equally strong goal-irrelevant one, and not from scratch")
    elif q1.startswith("difference (positive") and s1.startswith("difference (positive"):
        a = ("goal relevance amplifies learning on both platforms: not specific to pretraining")
    elif q1.startswith("difference (positive"):
        a = "goal relevance amplifies learning in the pretrained model; the scratch platform reads " + s1
    elif q1.startswith("difference (negative"):
        a = "the goal-irrelevant coupling is learned to a larger fraction (not predicted)"
    else:
        a = "not determined"
    p2, mc2 = core(T["P2"]["reading"]), core(T["MC2"]["reading"])
    if not mc2.startswith("difference (positive"):
        b = "not interpretable: the naive coupled arm shows no excess beyond the weighted arm"
    elif p2 == "no difference":
        b = ("inverse-propensity weighting brings the average task dependence to that of the model trained on uncoupled "
             "data in the same world, within the margin: the inappropriate part is removed and no more than the margin "
             "of the legitimate part is lost on average (the two are not separated probe by probe)")
    elif p2.startswith("difference (positive"):
        b = "inverse-propensity weighting reduces but does not remove the inappropriate dependence"
    elif p2.startswith("difference (negative"):
        b = ("inverse-propensity weighting removes more than the inappropriate dependence: the weighted model's task "
             "dependence falls below the uncoupled model's, so legitimate use is lost")
    else:
        b = "not determined"
    qa, qb = core(T["Q3a"]["reading"]), core(T["Q3b"]["reading"])
    if qa.startswith("difference (positive") and qb.startswith("difference (positive"):
        c = ("crossover: the naive model is better for an evaluation policy equal to the logging policy and the "
             "weighted model for one that chooses without layout knowledge")
    elif qb.startswith("difference (positive"):
        c = "the naive model is better on-policy; the weighted model is not shown better off-policy"
    elif qa.startswith("difference (positive"):
        c = "the weighted model is better off-policy; the naive model is not shown better on-policy"
    else:
        c = "not determined"
    return {"association_vs_goal_relevance": a, "weighting": b, "evaluation_vs_logging": c}


def report(out: dict) -> str:
    T = out["tests"]
    lines = ["# TG automatic report", "", f"commit {out['commit']}; plan {out['version']['plan']}; written "
             f"{out['written']}", "", "| Test | n | estimate | 95% | 90% | Holm p | margin | reading |", "|---|---|---|---|---|---|---|---|"]
    for k in FAMILY + ("MC1", "MC2", "S_Q1", "S_MC1"):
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
    out = {"commit": commit, "version": P["version"], "status": P["status"], "tests": T, "outcome": outcome(T),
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
