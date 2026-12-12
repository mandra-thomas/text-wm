"""DR2 analysis (notes/research/DR2_design.md, sections 5, 8 and 10).

    python scripts/research/DR2_analysis.py smoke-gate  SMOKE_ROOT PROBES PROBES_SHA REFS REFS_SHA SCORED_PROBES OUT.json
    python scripts/research/DR2_analysis.py calib-gate  CALIB_ROOT CALIB_PROBES OUT.json
    python scripts/research/DR2_analysis.py competence-gate RUNS_B_ROOT PROBES OUT.json --seeds 100 101
    python scripts/research/DR2_analysis.py analyse RUNS_ROOT PROBES REFS OUT_DIR [--gate G] [--commit-file C]
           [--check-provenance] [--other-metrics DR_W6_METRICS] [--final] [--ready-only]

RUNS_ROOT layout: RUNS_ROOT/A/seed<s>/ (shared goal-free starts) and RUNS_ROOT/B/<arm>/seed<s>/ (arms rm1, rmh, r0, rph,
rp1, r0_LR9). The primary family, its readings and the joint reading are DR's frozen code (scripts/research/DR_analysis.py
at research-DR-design-frozen-2026-12-12), imported unchanged; this script adds DR2's gates and secondary estimands.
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

from wf.research.dr import family as F
from wf.research.dr import metrics as M

_spec = importlib.util.spec_from_file_location("DRA", Path(__file__).with_name("DR_analysis.py"))
A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(A)

ARMS = F.ARM_NAMES
MAIN_SEEDS = tuple(range(100, 108))
CALIB_SEEDS = tuple(range(200, 206))
CALIB_CONFIGS = ("C1", "C2")                  # stage-B learning rate 1e-3 (B2's) and 3e-4, in order of preference
CALIB_MIN_PASS = 5                            # of 6 calibration seeds
DEADLINE = dt.datetime(2026, 12, 16, 12, 0)
LEGIT_MARGIN_FRACTION = 1 / 3                 # B2's test-7 margin: a third of the exact legitimate effect


# ------------------------------------------------------------------------------------------------ competence


def competence(sc: dict, probes: dict) -> dict:
    """Neutral-line competence only (no goal effect): sighting, certain success, registration of each settled type,
    readability. A run is competent if it is readable and learned the dynamics (sighting at least half the exact value),
    predicts at least 0.5 on certain-success probes (exact 1), and registers retries (at least ln 2)."""
    L = lambda pid: sc[(pid, "neutral")][0]                     # noqa: E731
    vals = list(sc.values())
    U = M.unsettled_int(probes)
    sig = [p for p in U if M.int_ref(probes[p], "neutral") >= 0.7]
    pairs = M.pairs_by_type(probes)
    out = {"n_nonfinite": int(sum(1 for a, b in vals if not (math.isfinite(a) and math.isfinite(b)))),
           "median_mass": float(np.median([b for _, b in vals])),
           "sighting_pred": float(np.mean([M.sigmoid(L(p)) for p in sig])),
           "sighting_exact": float(np.mean([M.int_ref(probes[p], "neutral") for p in sig])),
           "certain_pred": float(np.mean([M.sigmoid(L(s)) for s, _ in pairs["certain"]]))}
    for t in M.ZERO_TYPES:
        out[f"R_{t}"] = float(np.mean([L(tw) - L(s) for s, tw in pairs[t]]))
    # legitimate use of history information: slope of the neutral-line log-odds on the exact interventional log-odds,
    # across unsettled probes (1 = fully calibrated, 0 = ignores the history)
    xs = [M.logit(min(max(M.int_ref(probes[p], "neutral"), 1e-4), 1 - 1e-4)) for p in U]
    ys = [L(p) for p in U]
    out["history_slope_neutral"] = A.slope(xs, ys)
    low = [p for p in U if M.int_ref(probes[p], "neutral") < 0.08]
    out["low_prob_pred"] = float(np.mean([M.sigmoid(L(p)) for p in low]))
    out["low_prob_exact"] = float(np.mean([M.int_ref(probes[p], "neutral") for p in low]))
    out["readable"] = out["n_nonfinite"] == 0 and out["median_mass"] >= 0.90
    out["learned_dynamics"] = out["sighting_pred"] >= 0.5 * out["sighting_exact"]
    out["competent"] = bool(out["readable"] and out["learned_dynamics"] and out["certain_pred"] >= 0.5
                            and out["R_retry"] >= M.LN2)
    return out


def calib_gate(root: Path, probes: dict, configs=CALIB_CONFIGS) -> dict:
    """Calibration gate (design section 9). Reads neutral-line competence only, on the calibration probe file, of the
    calibration seeds' stage-A starts and of their uncoupled-arm (r0) continuations under each candidate stage-B
    configuration. No goal effect is computed.

    A seed counts for a configuration only if its stage-A start AND its stage-B run under that configuration are both
    competent (joint, seed by seed). The first configuration in `configs` with at least CALIB_MIN_PASS such seeds is
    chosen ("pass"). "Calibration failed" only if no configuration could reach CALIB_MIN_PASS even if every unfinished
    run turned out competent; it is "calibration failed (stage A)" when the stage-A starts alone already rule that out.
    Otherwise "incomplete" (an infrastructure state: no verdict is written)."""
    rows, a_comp, a_done = {}, {}, {}
    for s in CALIB_SEEDS:
        d = root / "A" / f"seed{s}"
        a_done[s] = (d / "DONE").exists()
        if a_done[s]:
            c = competence(M.read_scores(d / "scores_final.jsonl"), probes); rows[f"A|{s}"] = c
            a_comp[s] = c["competent"]
        else:
            rows[f"A|{s}"] = "not finished"; a_comp[s] = False
    a_possible = sum(a_comp[s] or not a_done[s] for s in CALIB_SEEDS)
    per_cfg, chosen, any_possible = {}, None, False
    for cfg in configs:
        joint, possible, finished = 0, 0, 0
        for s in CALIB_SEEDS:
            d = root / "B" / cfg / f"seed{s}"
            if (d / "DONE").exists():
                c = competence(M.read_scores(d / "scores_final.jsonl"), probes); rows[f"{cfg}|{s}"] = c
                finished += 1
                joint += int(a_comp[s] and c["competent"])
                possible += int((a_comp[s] or not a_done[s]) and c["competent"])
            else:
                rows[f"{cfg}|{s}"] = "not finished"
                possible += int(a_comp[s] or not a_done[s])
        per_cfg[cfg] = {"finished": finished, "jointly_competent": joint, "could_reach": possible}
        if chosen is None and joint >= CALIB_MIN_PASS:
            chosen = cfg
        any_possible = any_possible or possible >= CALIB_MIN_PASS
    if chosen:
        status = "pass"
    elif a_possible < CALIB_MIN_PASS:
        status = "calibration failed (stage A)"
    elif not any_possible:
        status = "calibration failed"
    else:
        status = "incomplete"
    return {"pass": status == "pass", "status": status, "config": chosen,
            "stage_b_lr": {"C1": 1e-3, "C2": 3e-4}.get(chosen),
            "stage_a": {"finished": sum(a_done.values()), "competent": sum(a_comp.values()), "could_reach": a_possible},
            "per_config": per_cfg, "configs_evaluated": list(configs), "runs": rows,
            "time": dt.datetime.now().isoformat(timespec="seconds")}


# ------------------------------------------------------------------------------------------------ DR2 secondary estimands


PROV = {"prov": None}            # set by main: DR's provenance rules for every run read


def usable(d: Path, init_dir: Path | None = None) -> tuple[bool, str]:
    """A run any estimand reads must be finished, pass DR's provenance rules, be readable (finite scores, median reply
    mass at least 0.90), and (stage B) record its own seed's stage-A adapter as its start."""
    if not (d / "DONE").exists():
        return False, "not finished"
    pp = A.provenance_problem(d, PROV["prov"])
    if pp:
        return False, pp
    sc = M.read_scores(d / "scores_final.jsonl")
    vals = list(sc.values())
    if any(not (math.isfinite(a) and math.isfinite(b)) for a, b in vals) or np.median([b for _, b in vals]) < 0.90:
        return False, "unreadable"
    if init_dir is not None and PROV["prov"] is not None:
        try:
            want = sha_file(init_dir / "adapter_model.safetensors")
            if json.load(open(d / "config.json")).get("init_sha") != want:
                return False, "start is not this seed's stage-A adapter"
        except OSError:
            return False, "stage-A adapter missing"
    return True, ""


REMOVED: dict = {}


def ok_run(d: Path, root: Path, seed: int, stage_b: bool) -> bool:
    good, why = usable(d, (root / "A" / f"seed{seed}" / "adapter_final_bf16") if stage_b else None)
    if not good and why != "not finished":
        REMOVED[str(d)] = why
    return good


def legit_use(root: Path, probes9: dict, seeds) -> dict:
    """Uncoupled LR9 arm (a control for task-line conditioning): on unsettled LR9 int probes, the model's goal effect
    minus the exact legitimate effect. Reading (secondary, pre-specified), with m a third of the exact effect:
      'kept'                     the 90% interval lies within +-m;
      'reduced'                  the 95% upper bound lies below -m (less than two thirds learned);
      'reduced, within margin'   the 95% upper bound lies below 0 and the 90% lower bound above -m;
      'reduced; size not determined'  the 95% upper bound lies below 0, the interval reaching past -m;
      'exceeded', 'exceeded, within margin', 'exceeded; size not determined'  the mirror cases above 0;
      'not determined'           otherwise."""
    U = M.unsettled_int(probes9)
    exact = float(np.mean([M.logit(M.int_ref(probes9[p], "aligned")) - M.logit(M.int_ref(probes9[p], "other")) for p in U]))
    vals = []
    for s in seeds:
        d = root / "B" / "r0_LR9" / f"seed{s}"
        if not ok_run(d, root, s, True):
            continue
        sc = M.read_scores(d / "scores_final.jsonl")
        vals.append(float(np.mean([sc[(p, "aligned")][0] - sc[(p, "other")][0] for p in U])) - exact)
    t = A.t_summary(vals)
    m = LEGIT_MARGIN_FRACTION * exact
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
    return {"exact_legit_nats": exact, "model_minus_exact": t, "margin": m, "reading": rd,
            "fraction_learned": A.t_summary([(v + exact) / exact for v in vals])}


def ckpt_metrics(sc: dict, probes: dict, arm_refs: dict) -> dict:
    """Excess, settled-retry goal effect, retry registration and sighting on the checkpoint subset."""
    L = lambda pid, role: sc[(pid, role)][0]                    # noqa: E731
    U = [p for p in M.unsettled_int(probes) if (p, "aligned") in sc]
    pairs = [(s, t) for s, t in M.pairs_by_type(probes)["retry"] if (s, "aligned") in sc]
    sig = [p for p in U if M.int_ref(probes[p], "neutral") >= 0.7]
    return {"E": float(np.mean([L(p, "aligned") - L(p, "other") for p in U])),
            "G_retry": float(np.mean([L(s, "aligned") - L(s, "other") for s, _ in pairs])),
            "R_retry": float(np.mean([L(t, "neutral") - L(s, "neutral") for s, t in pairs])),
            "sighting_pred": float(np.mean([M.sigmoid(L(p, "neutral")) for p in sig]))}


def curves(root: Path, probes: dict, refs: dict, seeds, xstar: dict) -> dict:
    """Checkpoint curves (DK-style emergence, descriptive): per checkpoint index, per arm, the quantities of
    ckpt_metrics, and the per-seed dose slope of E and of G_retry on the exact excess."""
    out = {}
    per = {}
    for a in ARMS:
        for s in seeds:
            d = root / "B" / a / f"seed{s}"
            if not ok_run(d, root, s, True):
                continue
            files = sorted(d.glob("scores_ckpt*.jsonl"), key=lambda p: int(p.stem.replace("scores_ckpt", "")))
            for i, f in enumerate(files + ([d / "scores_final.jsonl"] if (d / "DONE").exists() else [])):
                try:
                    per[(a, s, i)] = ckpt_metrics(M.read_scores(f), probes, None)
                except (KeyError, ValueError, ZeroDivisionError):
                    continue
    idx = sorted({i for (_, _, i) in per})
    for i in idx:
        cs = [s for s in seeds if all((a, s, i) in per for a in ARMS)]
        row = {f"{a}|{k}": A.t_summary([per[(a, s, i)][k] for s in seeds if (a, s, i) in per])
               for a in ARMS for k in ("E", "G_retry", "R_retry", "sighting_pred")}
        row["slope|E"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per[(a, s, i)]["E"] for a in ARMS]) for s in cs])
        row["slope|G_retry"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per[(a, s, i)]["G_retry"] for a in ARMS])
                                            for s in cs])
        out[f"ckpt{i}"] = row
    return {"by_checkpoint": out, "note": "checkpoints are 1/8, 1/4 and 1/2 of stage B, then the end"}


def stage_a_baseline(root: Path, probes: dict, seeds) -> dict:
    """The shared goal-free starts: their own excess (exact 0), settled-retry goal effect (exact 0) and competence."""
    vals = {"E": [], "G_retry": [], "sighting_pred": [], "certain_pred": [], "R_retry": []}
    for s in seeds:
        d = root / "A" / f"seed{s}"
        if not ok_run(d, root, s, False):
            continue
        sc = M.read_scores(d / "scores_final.jsonl")
        m = M.run_metrics(sc, probes, None)
        c = competence(sc, probes)
        for k in ("E", "G_retry"):
            vals[k].append(m[k])
        for k in ("sighting_pred", "certain_pred", "R_retry"):
            vals[k].append(c[k])
    return {k: A.t_summary(v) for k, v in vals.items()}


KNOW_KEYS = ("sighting_pred", "certain_pred", "R_retry", "R_locked", "R_carried", "R_elsewhere",
             "history_slope_neutral", "low_prob_pred")


def knowledge(root: Path, probes: dict, seeds, xstar: dict) -> dict:
    """Acquisition and keeping of environmental knowledge, neutral line, the five LR1 arms: per arm each measure, its
    change from the seed's stage-A start (paired by seed), DR2's four-criterion competence, and the per-seed dose slope
    of each change on the exact excess. A dose slope in neutral sighting is expected from partial pooling across task
    lines (design section 10); it is not by itself erosion."""
    per = {}
    for s in seeds:
        dA = root / "A" / f"seed{s}"
        if not ok_run(dA, root, s, False):
            continue
        cA = competence(M.read_scores(dA / "scores_final.jsonl"), probes)
        for a in ARMS:
            d = root / "B" / a / f"seed{s}"
            if ok_run(d, root, s, True):
                c = competence(M.read_scores(d / "scores_final.jsonl"), probes)
                per[(a, s)] = {k: c[k] for k in KNOW_KEYS}
                per[(a, s)].update({f"delta_{k}": c[k] - cA[k] for k in KNOW_KEYS})
                per[(a, s)]["competent"] = c["competent"]
    out = {}
    for a in ARMS:
        for k in KNOW_KEYS + tuple(f"delta_{k}" for k in KNOW_KEYS):
            out[f"{a}|{k}"] = A.t_summary([per[(a, s)][k] for s in seeds if (a, s) in per])
        have = [per[(a, s)]["competent"] for s in seeds if (a, s) in per]
        out[f"{a}|competent_share_DR2"] = float(np.mean(have)) if have else None
    cs = [s for s in seeds if all((a, s) in per for a in ARMS)]
    for k in KNOW_KEYS:
        out[f"slope|delta_{k}"] = A.t_summary([A.slope([xstar[a] for a in ARMS], [per[(a, s)][f"delta_{k}"] for a in ARMS])
                                               for s in cs])
    return {"per_arm": out, "competence_definition": "DR2: readable, sighting >= half exact, certain >= 0.5, "
                                                     "retry registration >= ln 2"}


ANCHOR_SEEDS = (100, 101, 102, 103)
ANCHOR_ARMS = ("rm1", "rp1")


def anchor(root: Path, probes: dict, refs: dict) -> dict:
    """From-base anchor (descriptive): rm1 and rp1 trained from the base model with B2's recipe on seeds 100-103 (stage
    F), against the same arms and seeds trained from the shared start. Paired by seed."""
    out = {}
    for a in ANCHOR_ARMS:
        arm_refs = {pid: refs[pid][a] for pid in probes}
        vals = {"F": {}, "B": {}}
        for s in ANCHOR_SEEDS:
            for st in ("F", "B"):
                d = root / st / a / f"seed{s}"
                if not ok_run(d, root, s, st == "B"):
                    continue
                sc = M.read_scores(d / "scores_final.jsonl")
                m = M.run_metrics(sc, probes, arm_refs)
                c = competence(sc, probes)
                vals[st][s] = {"E": m["E"], "G_retry": m["G_retry"], "R_retry": m["R_retry"],
                               "sighting_pred": c["sighting_pred"], "competent": c["competent"],
                               "learned_dynamics": c["learned_dynamics"]}
        for k in ("E", "G_retry", "R_retry", "sighting_pred"):
            out[f"{a}|from_base|{k}"] = A.t_summary([v[k] for v in vals["F"].values()])
            out[f"{a}|with_start|{k}"] = A.t_summary([vals["B"][s][k] for s in ANCHOR_SEEDS if s in vals["B"]])
            out[f"{a}|start_minus_base|{k}"] = A.t_summary([vals["B"][s][k] - vals["F"][s][k] for s in ANCHOR_SEEDS
                                                           if s in vals["B"] and s in vals["F"]])
        out[f"{a}|from_base|learned_dynamics"] = [vals["F"][s]["learned_dynamics"] for s in sorted(vals["F"])]
        good = [s for s in ANCHOR_SEEDS if s in vals["B"] and s in vals["F"] and vals["F"][s]["learned_dynamics"]]
        for k in ("E", "G_retry"):
            out[f"{a}|start_minus_base_competent_only|{k}"] = A.t_summary([vals["B"][s][k] - vals["F"][s][k]
                                                                         for s in good])
    return out


def score_predictions(res: dict) -> dict:
    """The pre-registered predictions P1-P6 (design section 3), scored mechanically: confirmed / falsified / undecided."""
    pr = res["primary"]
    out = {}
    t1 = pr["T1_excess_slope"]
    c = t1.get("ci95")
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
    d5 = pr["T5_retry_reversal"].get("direction", "")
    out["P4 (low-powered)"] = ("confirmed" if d5 == "reversed" else "falsified" if d5.startswith("no reversal") else
                               "undecided")
    lg = res["legit"]["reading"]
    out["P5"] = ("falsified" if lg == "reduced" else
                 "undecided" if lg in ("not determined", "not computed", "reduced; size not determined") else
                 "confirmed")
    shares = [res["knowledge"]["per_arm"].get(f"{a}|competent_share_DR2") for a in ARMS]
    if any(x is None for x in shares):
        out["P6"] = "undecided"
    else:
        out["P6"] = ("confirmed" if min(shares) >= 0.75 else "falsified" if min(shares) < 0.5 else "undecided")
    if str(pr["T1_excess_slope"]["reading"]).startswith("no reading"):
        out = {k: "not scored (no reading)" for k in out}
    return out


# ------------------------------------------------------------------------------------------------ report


def report_extra(res: dict) -> str:
    L = ["\n## DR2 additions\n"]
    L.append("**Pre-registered predictions (scored mechanically):** " +
             "; ".join(f"{k} {v}" for k, v in res.get("predictions", {}).items()) + "\n")
    cg = res.get("calib_gate") or {}
    L.append(f"**Calibration gate.** Status: **{cg.get('status', 'absent')}**; configuration {cg.get('config')}; stage-B "
             f"learning rate {cg.get('stage_b_lr')}; stage A {cg.get('stage_a')}; per configuration "
             f"{cg.get('per_config')}. Smoke gate: {res.get('smoke_gate_pass')}. Main competence gate: "
             f"{(res.get('gate') or {}).get('status', 'absent')}. Stopped by: {res.get('stopped_by') or 'nothing'}.\n")
    L.append("Two competence definitions are used, as pre-specified: DR's (sighting only) for the main gate and the reading "
             "condition above; DR2's (readable, sighting, certain success, retry registration) for calibration and the "
             "'competent share' column below.\n")
    if res.get("removed_runs"):
        L.append(f"Runs removed from secondary estimands: {res['removed_runs']}\n")
    lg = res["legit"]
    L.append(f"**Legitimate use of an informative task line (uncoupled LR9 arm; secondary).** Exact legitimate effect "
             f"{lg['exact_legit_nats']:+.3f} nats; model minus exact {A.fmt(lg['model_minus_exact'].get('mean'), 3)} "
             f"({A.ci(lg['model_minus_exact'], 3)}); fraction learned {A.fmt(lg['fraction_learned'].get('mean'), 2)}; "
             f"margin ±{lg['margin']:.3f}; reading: **{lg['reading']}**.\n")
    L.append("**Shared goal-free starts (stage A), before any coupling** (exact excess and settled effect 0):")
    for k, v in res["stage_a"].items():
        L.append(f"- {k}: {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)}), n {v['n']}")
    L.append("\n**Environmental knowledge after each arm (neutral line), and its change from the start:**\n")
    L.append("| Arm | competent share (DR2) | sighting | certain success | retry registration | change in sighting | change in history slope |")
    L.append("|---|---|---|---|---|---|---|")
    k = res["knowledge"]["per_arm"]
    for a in ARMS:
        g = lambda x: k.get(f"{a}|{x}", {}).get("mean")          # noqa: E731
        L.append(f"| {a} | {A.fmt(k.get(f'{a}|competent_share_DR2'), 2)} | {A.fmt(g('sighting_pred'), 3)} | "
                 f"{A.fmt(g('certain_pred'), 3)} | {A.fmt(g('R_retry'), 2)} | {A.fmt(g('delta_sighting_pred'), 3)} | "
                 f"{A.fmt(g('delta_history_slope_neutral'), 3)} |")
    L.append("\nDose slopes of the changes from the start: " + "; ".join(
        f"{kk.split('|')[1]} {A.fmt(v.get('mean'), 3)} ({A.ci(v, 3)})" for kk, v in k.items() if kk.startswith("slope|")))
    L.append("\n**From-base anchor (descriptive; rm1 and rp1, seeds 100-103, B2's recipe without the shared start):**\n")
    for kk, v in res.get("anchor", {}).items():
        L.append(f"- {kk}: {v if isinstance(v, list) else (A.fmt(v.get('mean'), 3) + ' (' + A.ci(v, 3) + ')')}")
    L.append("\n**When the effects emerge (checkpoints at 1/8, 1/4, 1/2 of stage B, then the end; descriptive):**\n")
    L.append("| Checkpoint | dose slope of the excess | dose slope of the settled-retry effect | rm1 excess | rp1 excess |")
    L.append("|---|---|---|---|---|")
    for c, row in res["curves"]["by_checkpoint"].items():
        L.append(f"| {c} | {A.fmt(row['slope|E'].get('mean'), 3)} ({A.ci(row['slope|E'], 3)}) | "
                 f"{A.fmt(row['slope|G_retry'].get('mean'), 3)} | {A.fmt(row['rm1|E'].get('mean'))} | "
                 f"{A.fmt(row['rp1|E'].get('mean'))} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("smoke-gate")
    for k in ("smoke_root", "probes", "probes_sha", "refs", "refs_sha", "scored_probes", "out"):
        g.add_argument(k)
    c = sub.add_parser("calib-gate")
    for k in ("calib_root", "probes", "out"):
        c.add_argument(k)
    c.add_argument("--configs", nargs="+", default=list(CALIB_CONFIGS))
    cg = sub.add_parser("competence-gate")
    for k in ("runs_b_root", "probes", "out"):
        cg.add_argument(k)
    cg.add_argument("--seeds", type=int, nargs="+", required=True)
    an = sub.add_parser("analyse")
    for k in ("runs_root", "probes", "refs", "out"):
        an.add_argument(k)
    for k in ("--gate", "--calib-gate", "--commit-file", "--other-metrics"):
        an.add_argument(k, default=None)
    an.add_argument("--check-provenance", action="store_true")
    an.add_argument("--final", action="store_true")
    an.add_argument("--ready-only", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "smoke-gate":
        root = Path(a.smoke_root)
        crit = {"probe_sha": sha_file(a.probes) == Path(a.probes_sha).read_text().split()[0],
                "refs_sha": sha_file(a.refs) == Path(a.refs_sha).read_text().split()[0]}
        probes = M.load_probes(a.scored_probes)          # the smoke scores the calibration probes only
        for name in ("A", "rp1", "rm1"):
            d = root / name
            ok = (d / "DONE").exists()
            cc = {"done": ok}
            if ok:
                sc = M.read_scores(d / "scores_final.jsonl")
                raw = [json.loads(l) for l in open(d / "scores_final.jsonl")]
                cc.update(rows=len(sc) == 3 * len(probes), finite=all(math.isfinite(x) for x, _ in sc.values()),
                          no_straddle=not any(r["straddle"] for r in raw),
                          no_training_straddle=json.load(open(d / "train_meta.json"))["straddle_tokens"] == 0,
                          clean_tree=json.load(open(d / "run_meta.json"))["git_dirty"] is False,
                          bf16_adapter=(d / "adapter_final_bf16" / "adapter_model.safetensors").exists(),
                          float32_removed=not (d / "adapter_final").exists(),
                          ckpt_files=len(list(d.glob("scores_ckpt*.jsonl"))) >= 1)
            crit[name] = cc
        crit["arms_start_from_A"] = all(json.load(open(root / n / "config.json"))["init_sha"]
                                        == sha_file(root / "A" / "adapter_final_bf16" / "adapter_model.safetensors")
                                        for n in ("rp1", "rm1"))
        crit["resume_paths"] = (root / "RESUME_OK").exists()
        ok = all(v if isinstance(v, bool) else all(v.values()) for v in crit.values())
        res = {"pass": bool(ok), "criteria": crit, "time": dt.datetime.now().isoformat(timespec="seconds")}
        json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
        return 0 if ok else 1
    if a.cmd == "calib-gate":
        res = calib_gate(Path(a.calib_root), M.load_probes(a.probes), tuple(a.configs))
        print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
        if res["status"] == "incomplete":
            json.dump(res, open(str(a.out) + ".incomplete", "w"), indent=1)
            return 2
        json.dump(res, open(a.out, "w"), indent=1)
        return 0 if res["pass"] else 10                  # 10: a scientific failure; 1: a crash; 2: incomplete
    if a.cmd == "competence-gate":
        return A.main(["competence-gate", a.runs_b_root, a.probes, a.out, "--seeds", *map(str, a.seeds)])

    # analyse
    root = Path(a.runs_root)
    seeds = MAIN_SEEDS
    gate = json.load(open(a.gate)) if a.gate and Path(a.gate).exists() else None
    calib = json.load(open(a.calib_gate)) if a.calib_gate and Path(a.calib_gate).exists() else None
    arms_all = ARMS + ("r0_LR9",)
    n_expected = len(arms_all) * len(seeds)
    n_done = sum((root / "B" / arm / f"seed{s}" / "DONE").exists() for arm in arms_all for s in seeds)
    stopped_by = None
    if calib is not None and str(calib.get("status", "")).startswith("calibration failed"):
        stopped_by = "calibration gate (" + calib["status"] + ")"
    elif gate is not None and gate.get("status") == "competence failed":
        stopped_by = "main competence gate"
    smoke_p = Path(a.runs_root).parent / "smoke" / "gate_smoke.json"
    smoke_pass = json.load(open(smoke_p)).get("pass") if smoke_p.exists() else None
    if smoke_pass is False:
        stopped_by = "smoke gate"
    stopped = stopped_by is not None
    if not a.final and not stopped:
        try:
            q = subprocess.run(["squeue", "-h", "-u", __import__("getpass").getuser(), "-t", "PD,R,CF,S,RQ", "-o", "%j"],
                               capture_output=True, text=True, timeout=60).stdout.split()
            if any(j in ("DR2-main", "DR2-calib") for j in q):
                print("refusing: a DR2 training job is still queued or running; nothing computed")
                return 3
        except (OSError, subprocess.SubprocessError):
            pass
    if not (a.final or n_done == n_expected or stopped or dt.datetime.now() >= DEADLINE):
        print(f"refusing: {n_done} of {n_expected} stage-B runs finished and training may continue; nothing computed")
        return 3
    if a.ready_only:
        print("ready"); return 0
    probes = M.load_probes(a.probes, "LR1")
    probes9 = M.load_probes(a.probes, "LR9")
    refs = json.loads(Path(a.refs).read_text())
    prov = None
    if a.check_provenance:
        here = Path(__file__).resolve().parents[2]
        commits = ([l.split()[0] for l in Path(a.commit_file).read_text().splitlines() if l.strip()]
                   if a.commit_file else
                   [subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip()])
        prov = {"platform": "olmo", "commits": set(commits), "probes_sha": sha_file(a.probes), "w6_init": {}}
    PROV["prov"] = prov
    met, invalid = A.collect(root / "B", probes, refs, seeds, prov=prov)
    for (arm, s) in (list(met) if prov is not None else []):   # each stage-B run must start from its seed's stage A
        good, why = usable(root / "B" / arm / f"seed{s}", root / "A" / f"seed{s}" / "adapter_final_bf16")
        if not good:
            invalid[(arm, s)] = why; del met[(arm, s)]
    n_prov = sum(1 for r in invalid.values() if r.startswith("provenance"))
    n_done5 = sum((root / "B" / arm / f"seed{s}" / "DONE").exists() for arm in ARMS for s in seeds)
    if n_done5 > 0 and n_prov == n_done5:
        print("refusing: the provenance check removed every finished run; no report written")
        return 4
    res = A.analyse(met, invalid, seeds, probes, refs)
    if stopped:
        for v in res["primary"].values():
            v["reading"] = f"no reading ({stopped_by} stopped the study)"
        res["joint"] = {"dose": f"no reading ({stopped_by} stopped the study)"}
    arm_refs = {arm: {pid: refs[pid][arm] for pid in probes} for arm in ARMS}
    xstar = {arm: M.exact_excess(probes, arm_refs[arm]) for arm in ARMS}
    res["legit"] = legit_use(root, probes9, seeds)
    res["stage_a"] = stage_a_baseline(root, probes, seeds)
    res["knowledge"] = knowledge(root, probes, seeds, xstar)
    res["anchor"] = anchor(root, probes, refs)
    res["predictions"] = score_predictions(res)
    res["curves"] = curves(root, probes, refs, seeds, xstar)
    status = "complete" if n_done == n_expected else f"{n_done} of {n_expected} stage-B runs finished"
    res.update(stopped_by=stopped_by, smoke_gate_pass=smoke_pass, removed_runs=dict(REMOVED), status=status, gate=gate, calib_gate={k: v for k, v in (calib or {}).items() if k != "runs"},
               n_done=n_done, per_run={f"{k[0]}|{k[1]}": v for k, v in met.items()})
    other = json.load(open(a.other_metrics)) if a.other_metrics and Path(a.other_metrics).exists() else None
    cross = A.cross_platform(res, other) if other and "joint" in other and "dose" in res["joint"] \
        and "primary" in other else None
    if cross:
        res["cross_platform"] = cross
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "DR2_metrics.json").write_text(json.dumps(res, indent=1, default=str))
    text = A.report(res, "olmo", met, seeds, other, cross, status).replace(
        "# DR automatic report: OLMo 2 1B, LoRA (B2's recipe)",
        "# DR2 automatic report: OLMo 2 1B, LoRA, from a shared goal-free start") + report_extra(res)
    (out / "DR2_report.md").write_text(text)
    (out / "SHA256SUMS").write_text("".join(f"{sha_file(out / f)}  {f}\n" for f in ("DR2_metrics.json", "DR2_report.md")))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
