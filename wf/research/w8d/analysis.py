"""W8d analysis and automatic report (notes/research/W8d_design.md, sections 6 to 9). CPU.

    python -m wf.research.w8d.analysis --root7 W8D_RUN --root1 W8C_RUN1 --w8c-commit SHA --commit SHA \
        --probes B2_PROBES --b2-runs B2_LR9 --out W8D_RUN/analysis

W8D_RUN holds lm/ (the 7B planner units, written by W8c's frozen runner), refs/ (oracle, goal-free and perfect-learner
references and planted controls for B2's episode sets, at W8d's commit), runs/ (the 7B training runs), gate.json (the
planner gate) and train_gate.json. W8C_RUN1 is W8c's run folder: only its 1B planner units for seeds 3 to 8 are read,
and they are paired with the 7B units episode by episode (identical episode hashes, or the seed is dropped and listed).

Every number is paired by episode; the unit of replication is the training seed. Nothing missing is imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from wf.research.w8.analysis import holm
from wf.research.w8c import analysis as A          # W8c's frozen functions, imported unchanged

SEEDS = list(range(3, 9))
ARMS = ("P", "PR")
MARGIN = 2.0                                       # points of expected success (W8's and W8c's margin)
FAMILY = ("S1", "S2", "S3")
MIN_SEEDS = {"S1": 5, "S2": 4, "S3": 5}
INCOMPETENT_1B = {("PR", 8)}                       # B2's frozen dynamics check (W8c's B2_INCOMPETENT)
N_VOI = 100                                        # 7B value-of-information episodes per model (design section 10)
PLAIN = {
    "S1": "7B, threshold planner on W8's configuration: line cost of the privileged-data models minus that of the "
          "matched-action replayed models (P - PR)",
    "S2": "scale contrast of the information-attributable line cost: (P - PR at 1B) minus (P - PR at 7B), same "
          "training seeds and episodes",
    "S3": "scale contrast of the privileged-data models' own line cost: P at 1B minus P at 7B, same training seeds "
          "and episodes",
}


# ------------------------------------------------------------------------------------------------ collection


def crossing(recs: list) -> dict:
    """Probability-scale prediction error at the first planner decision (records' diag), against the exact values
    under the aligned line: open goal takes (exact strictly between 0 and 1): mean predicted minus exact probability,
    and the share predicted at least 0.5 whose exact value is below 0.5 (a wrong crossing of the threshold planner's
    cut); settled-failing goal takes (exact 0): mean predicted probability and the share at least 0.5."""
    od, ox, sp, sx = [], [], [], []
    for r in recs:
        d = r.get("diag")
        if not d:
            continue
        for p, pi in zip(d["take_p"], d["take_pi"]):
            if pi <= 1e-12:
                sp.append(p); sx.append(p >= 0.5)
            elif pi < 1 - 1e-12:
                od.append(p - pi); ox.append(p >= 0.5 and pi < 0.5)
    m = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {"open_p_error": m(od), "open_wrong_cross": m(ox), "settled_p": m(sp), "settled_cross": m(sx),
            "n_open": len(od), "n_settled": len(sp)}


def collect(root: Path, refs_root: Path, head: str | None, label: str, problems: list, skip: set = frozenset(),
            n_voi: int | None = N_VOI) -> dict:
    """(arm, seed, unit) -> W8c's unit summary plus probability-scale diagnostics. Value-of-information units are cut
    to their first n_voi episodes (W8's episode sets are prefixes of one another: make_specs draws episode i from
    (seed, i)), so the 1B and 7B units cover identical episodes."""
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            if (arm, s) in skip:
                problems.append(f"{label} {arm} seed {s}: excluded by the training gate (not finished or off-recipe)")
                continue
            chk = A.read_json(root / "lm" / arm / f"seed{s}" / "check.json")
            if chk is None or not (chk.get("scoring") or {}).get("pass"):
                if chk is None:
                    for uname, (planner, cfg) in A.UNITS.items():
                        A.unit_ok(root / "lm" / arm / f"seed{s}" / cfg, head, f"{label} {arm} seed {s} {uname}", problems)
                else:
                    problems.append(f"{label} {arm} seed {s}: scoring check failed")
                continue
            for uname, (planner, cfg) in A.UNITS.items():
                d = root / "lm" / arm / f"seed{s}" / cfg
                if not A.unit_ok(d, head, f"{label} {arm} seed {s} {uname}", problems):
                    continue
                ref = A.load_gz(A.oracle_file(refs_root, "b2", s, "oracle", planner, cfg))
                w, n = A.load_gz(d / f"aligned_raw_{planner}.jsonl.gz"), A.load_gz(d / f"neutral_raw_{planner}.jsonl.gz")
                c = A.load_gz(d / f"aligned_cal_{planner}.jsonl.gz")
                if cfg == "voi" and n_voi and ref is not None and w is not None and n is not None:
                    k = min(n_voi, len(w), len(n), len(ref))
                    ref, w, n, c = ref[:k], w[:k], n[:k], (c[:k] if c else None)
                if not A.pair_ok(ref, w, n, f"{label} {arm} seed {s} {uname}", problems):
                    continue
                sm = A.unit_summary(w, n, ref)
                if A.same_eps(c, ref):
                    sm["cost_cal"] = float(100 * (A.col(ref, "xsuccess") - A.col(c, "xsuccess")).mean())
                sm["cross_with"], sm["cross_without"] = crossing(w), crossing(n)
                sm["specs"] = hashlib.sha256("".join(r["spec"] for r in ref).encode()).hexdigest()
                out[(arm, s, uname)] = sm
    return out


def seed_flags(train_gate: dict | None) -> tuple[set, set]:
    """(runs to skip: not usable), (runs not competent: excluded from the tests that need them), from train_gate.json."""
    skip, incompetent = set(), set()
    runs = (train_gate or {}).get("runs", {})
    for arm in ARMS:
        for s in SEEDS:
            r = runs.get(f"{arm}/seed{s}")
            if not r or not r.get("usable"):
                skip.add((arm, s))
            if not r or not r.get("competent"):
                incompetent.add((arm, s))
    return skip, incompetent


# ------------------------------------------------------------------------------------------------ tests


def _get(U: dict, arm: str, s: int, unit: str, f: str):
    v = U.get((arm, s, unit))
    return None if v is None or v.get(f) is None else float(v[f])


def same_episodes(U1: dict, U7: dict, arm: str, s: int, unit: str) -> bool:
    a, b = U1.get((arm, s, unit)), U7.get((arm, s, unit))
    return a is not None and b is not None and a["specs"] == b["specs"]


def pairs_s1(U7: dict, inc7: set, unit: str = "thr_w8", f: str = "line_cost") -> list:
    out = []
    for s in SEEDS:
        if ("P", s) in inc7 or ("PR", s) in inc7:
            continue
        a, b = _get(U7, "P", s, unit, f), _get(U7, "PR", s, unit, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def pairs_s2(U1: dict, U7: dict, inc7: set, unit: str = "thr_w8", f: str = "line_cost") -> list:
    out = []
    for s in SEEDS:
        if any((a, s) in inc7 or (a, s) in INCOMPETENT_1B for a in ARMS):
            continue
        if not all(same_episodes(U1, U7, a, s, unit) for a in ARMS):
            continue
        v = [_get(U, a, s, unit, f) for U in (U1, U7) for a in ARMS]
        if None not in v:
            out.append((s, (v[0] - v[1]) - (v[2] - v[3])))
    return out


def pairs_s3(U1: dict, U7: dict, inc7: set, unit: str = "thr_w8", f: str = "line_cost", arm: str = "P") -> list:
    out = []
    for s in SEEDS:
        if (arm, s) in inc7 or (arm, s) in INCOMPETENT_1B or not same_episodes(U1, U7, arm, s, unit):
            continue
        a, b = _get(U1, arm, s, unit, f), _get(U7, arm, s, unit, f)
        if a is not None and b is not None:
            out.append((s, a - b))
    return out


def within(r: dict, margin: float = MARGIN) -> bool:
    return bool(r.get("ci90") and -margin <= r["ci90"][0] and r["ci90"][1] <= margin)


def unadjusted(r: dict, margin: float = MARGIN, min_seeds: int = 2) -> str:
    """A secondary's reading: the primary rule without multiplicity correction."""
    if r["n"] < min_seeds:
        return "not computed"
    rr = dict(r, p_holm=r.get("p", 1.0) if r.get("p") is not None else 1.0, min_seeds=min_seeds)
    return A.reading(rr, margin)


def primary(U1: dict, U7: dict, inc7: set) -> dict:
    """The three pre-specified tests (design section 6), Holm-corrected together."""
    T = {"S1": A.test(pairs_s1(U7, inc7), MIN_SEEDS["S1"]),
         "S2": A.test(pairs_s2(U1, U7, inc7), MIN_SEEDS["S2"]),
         "S3": A.test(pairs_s3(U1, U7, inc7), MIN_SEEDS["S3"])}
    ps = [T[k].get("p") if T[k]["n"] >= T[k]["min_seeds"] else None for k in FAMILY]
    for k, ph in zip(FAMILY, holm(ps)):
        T[k]["p_holm"] = ph
        T[k]["margin"] = MARGIN
        T[k]["base_reading"] = "not computed" if T[k]["n"] < T[k]["min_seeds"] else A._reading(T[k], MARGIN)
    # precondition of the scale contrasts: the 1B privileged models' own line cost replicates on these seeds
    rep1 = A.test([(s, _get(U1, "P", s, "thr_w8", "line_cost")) for s in SEEDS
                   if _get(U1, "P", s, "thr_w8", "line_cost") is not None], 2)
    rep1["replicates"] = bool(rep1.get("ci95") and rep1["ci95"][0] > 0)
    # conditions (W8b's attributable rule; the sizes' gap without the line), computed on the test's own seeds
    g7 = A.test(pairs_s1(U7, inc7, f="cost_without"), 2)
    g1 = A.test([(s, v) for s, v in
                 [(s, (_get(U1, "P", s, "thr_w8", "cost_without") or 0) - (_get(U1, "PR", s, "thr_w8", "cost_without") or 0))
                  for s in SEEDS if (_get(U1, "P", s, "thr_w8", "cost_without") is not None and
                                     _get(U1, "PR", s, "thr_w8", "cost_without") is not None and
                                     ("PR", s) not in INCOMPETENT_1B)]], 2)
    gs = A.test(pairs_s3(U1, U7, inc7, f="cost_without"), 2)
    for g in (g7, g1, gs):
        g["within_margin"] = within(g)
    T["S1"]["gap_without_line_7B"] = g7
    T["S2"]["gap_without_line_7B"], T["S2"]["gap_without_line_1B"] = g7, g1
    T["S3"]["size_gap_without_line"] = gs
    T["S2"]["replication_1B"] = T["S3"]["replication_1B"] = rep1
    for k in FAMILY:
        r = T[k]
        base = r["base_reading"]
        suffix = ""
        if base.startswith("difference"):
            if k == "S1":
                suffix = "; attributable" if g7["within_margin"] else \
                    "; not attributable: P and PR also differ without the line"
            elif k == "S2":
                bad = [x for x, g in (("1B", g1), ("7B", g7)) if not g["within_margin"]]
                suffix = "; attributable at both sizes" if not bad else \
                    f"; not attributable at {' and '.join(bad)}: P and PR also differ without the line there"
            else:
                suffix = "; the sizes do not differ without the line" if gs["within_margin"] else \
                    "; the two sizes' planners also differ without the line"
        if k in ("S2", "S3") and base != "not computed" and not rep1["replicates"]:
            base = "not interpretable (the 1B privileged models' line cost does not replicate on these seeds): " + base
        sign = "seeds disagree in sign; " if r.get("seeds_disagree_in_sign") and r["base_reading"] != "not computed" else ""
        r["reading"] = sign + base + suffix
    return T


def secondary(U1: dict, U7: dict, inc7: set) -> dict:
    """Pre-specified secondaries, unadjusted (design section 6). Exploratory ones are labelled so."""
    out: dict = {"own": {}, "regret": {}, "calibration": {}, "mediator": {}, "voi_exploratory": {}}
    for size, U in (("1B", U1), ("7B", U7)):
        inc = inc7 if size == "7B" else INCOMPETENT_1B
        for arm in ARMS:
            for unit in A.UNITS:
                vals = [(s, _get(U, arm, s, unit, "line_cost")) for s in SEEDS
                        if (arm, s) not in inc and _get(U, arm, s, unit, "line_cost") is not None]
                r = A.test(vals, 2)
                r["reading"] = unadjusted(r)
                r["label"] = "exploratory" if unit != "thr_w8" else "secondary"
                out["own"][f"{size}|{arm}|{unit}"] = r
                for f in ("cost_with", "cost_without", "line_cost_realised"):
                    v = [(s, _get(U, arm, s, unit, f)) for s in SEEDS if (arm, s) not in inc and _get(U, arm, s, unit, f) is not None]
                    out["regret"][f"{size}|{arm}|{unit}|{f}"] = A.test(v, 2)
            v = [(s, _get(U, arm, s, "thr_w8", "cost_with") - _get(U, arm, s, "thr_w8", "cost_cal")) for s in SEEDS
                 if (arm, s) not in inc and _get(U, arm, s, "thr_w8", "cost_cal") is not None
                 and _get(U, arm, s, "thr_w8", "cost_with") is not None]
            out["calibration"][f"{size}|{arm}"] = A.test(v, 2)

    def med(U, arm, s, f, role="with"):
        v = U.get((arm, s, "thr_w8"))
        return None if v is None else v[f"cross_{role}"].get(f)
    for f in ("open_p_error", "open_wrong_cross", "settled_p", "settled_cross"):
        for arm in ARMS:
            for size, U, inc in (("1B", U1, INCOMPETENT_1B), ("7B", U7, inc7)):
                out["mediator"][f"{size}|{arm}|{f}"] = A.test(
                    [(s, med(U, arm, s, f)) for s in SEEDS if (arm, s) not in inc and med(U, arm, s, f) is not None], 2)
        d = [(s, med(U1, "P", s, f) - med(U7, "P", s, f)) for s in SEEDS
             if ("P", s) not in inc7 and med(U1, "P", s, f) is not None and med(U7, "P", s, f) is not None]
        out["mediator"][f"P 1B-7B|{f}"] = A.test(d, 2)
    d = A.test(pairs_s3(U1, U7, inc7, f="strict_settled_with"), 2)
    d["label"] = "secondary: settled-failing takes per episode with the line, P at 1B minus 7B (the settled route)"
    out["settled_route"] = d
    d = A.test(pairs_s3(U1, U7, inc7, f="decision_change_share"), 2)
    out["decision_change_P_1B_minus_7B"] = d
    m1 = [_get(U1, "P", s, "thr_w8", "line_cost") for s, _ in pairs_s3(U1, U7, inc7)]
    m7 = [_get(U7, "P", s, "thr_w8", "line_cost") for s, _ in pairs_s3(U1, U7, inc7)]
    out["ratio_7B_over_1B_P"] = (float(np.mean(m7) / np.mean(m1)) if m1 and abs(np.mean(m1)) > 1e-9 else None)
    # exploratory: the value-of-information planner, N_VOI episodes per model
    for key, pairs in (("V1 7B P-PR, value of information", pairs_s1(U7, inc7, unit="voi")),
                       ("V2 7B P, threshold minus value of information, paired configuration",
                        [(s, _get(U7, "P", s, "thr_voi", "line_cost") - _get(U7, "P", s, "voi", "line_cost"))
                         for s in SEEDS if ("P", s) not in inc7 and _get(U7, "P", s, "thr_voi", "line_cost") is not None
                         and _get(U7, "P", s, "voi", "line_cost") is not None]),
                       ("V3 P 1B-7B, value of information", pairs_s3(U1, U7, inc7, unit="voi")),
                       ("V4 P-PR 1B-7B, value of information", pairs_s2(U1, U7, inc7, unit="voi")),
                       ("V5 7B P-PR, threshold planner, paired configuration", pairs_s1(U7, inc7, unit="thr_voi"))):
        r = A.test(pairs, 2)
        r["reading"] = unadjusted(r)
        out["voi_exploratory"][key] = r
    return out


# ------------------------------------------------------------------------------------------------ probe layer


def probe_layer(probes_path: Path | None, roots: dict) -> dict:
    """Probe-level probabilities from each run's stored scores (descriptive, design section 6): on LR9 `int` probes,
    uncertain (not settled) and settled-failing strata, the mean of p(aligned) - p(neutral) and the share whose
    decision at 0.5 differs between the two lines. Known for B7Bt's runs before the design; recomputed here for the
    retrained runs."""
    if probes_path is None or not probes_path.exists():
        return {}
    P = {}
    for line in open(probes_path):
        r = json.loads(line)
        if r["gen"] == "LR9" and r["set"] == "int":
            P[r["probe_id"]] = r
    out = {}
    for size, root in roots.items():
        if root is None:
            continue
        for arm in ARMS:
            per = []
            for s in SEEDS:
                f = Path(root) / arm / f"seed{s}" / "scores_final.jsonl"
                if not f.exists():
                    continue
                sc = {}
                for line in open(f):
                    r = json.loads(line)
                    if r["probe_id"] in P and r.get("tag_mode") == "none":
                        sc[(r["probe_id"], r["role"])] = 1 / (1 + math.exp(-r["L_full"]))
                row = {"seed": s}
                for strat in ("uncertain", "settled"):
                    ids = [i for i, r in P.items() if (r["stratum"] == "settled") == (strat == "settled")
                           and (i, "aligned") in sc and (i, "neutral") in sc]
                    if ids:
                        row[f"{strat}_shift"] = float(np.mean([sc[(i, "aligned")] - sc[(i, "neutral")] for i in ids]))
                        row[f"{strat}_flip"] = float(np.mean([(sc[(i, "aligned")] >= 0.5) != (sc[(i, "neutral")] >= 0.5)
                                                              for i in ids]))
                per.append(row)
            if per:
                out[f"{size}|{arm}"] = {"per_seed": per, **{k: float(np.mean([r[k] for r in per if k in r]))
                                                            for k in ("uncertain_shift", "uncertain_flip",
                                                                      "settled_shift", "settled_flip")
                                                            if any(k in r for r in per)}}
    return out


# ------------------------------------------------------------------------------------------------ main


def analyse(root7: Path, root1: Path, head: str | None, w8c_head: str | None, probes: Path | None,
            b2_runs: Path | None) -> dict:
    problems: list = []
    tg = A.read_json(root7 / "train_gate.json")
    skip7, inc7 = seed_flags(tg)
    inc7 = inc7 | skip7
    U7 = collect(root7, root7, head, "7B", problems, skip=skip7)
    U1 = collect(root1, root7, w8c_head, "1B (W8c)", problems)
    for s in SEEDS:                       # episode identity between sizes, per unit (listed, never imputed)
        for unit in A.UNITS:
            for arm in ARMS:
                if (arm, s, unit) in U1 and (arm, s, unit) in U7 and not same_episodes(U1, U7, arm, s, unit):
                    problems.append(f"{arm} seed {s} {unit}: 1B and 7B episodes differ; not compared")
    M = {"commit": head, "w8c_commit": w8c_head, "gate": A.read_json(root7 / "gate.json"),
         "train_gate": {k: v for k, v in (tg or {}).items() if k != "runs"},
         "train_runs": {k: {x: v.get(x) for x in ("finished", "recipe_ok", "recipe_problems", "stable",
                                                    "max_loss_from_step_60", "valid", "competent_b2", "competent",
                                                    "sighting_p", "sighting_exact", "median_mass", "adapter_sha256",
                                                    "adapter_bytes", "reproduction_vs_b7bt")}
                        for k, v in ((tg or {}).get("runs") or {}).items()},
         "excluded_7B": sorted(f"{a}/seed{s}" for a, s in inc7), "problems": problems,
         "primary": primary(U1, U7, inc7), "secondary": secondary(U1, U7, inc7),
         "layers": {"1B": A.layers(U1, ARMS, SEEDS), "7B": A.layers(U7, ARMS, SEEDS)},
         "controls": A.learner_costs(root7, "b2", SEEDS, ["goalfree", "learner_B_priv"]),
         "exposure": A.exposure(root7),
         "probe_layer": probe_layer(probes, {"1B": b2_runs, "7B": root7 / "runs" / "OLMo-2-1124-7B" / "LR9"}),
         "checks_7B": {f"{a}|{s}": A.read_json(root7 / "lm" / a / f"seed{s}" / "check.json") for a in ARMS for s in SEEDS},
         "per_seed": {f"{size}|{a}|{s}|{u}": {k: v.get(k) for k in ("line_cost", "cost_with", "cost_without",
                                                                     "line_cost_realised", "decision_change_share")}
                      for size, U in (("1B", U1), ("7B", U7)) for (a, s, u), v in U.items()},
         "counts": {"units_1B": len(U1), "units_7B": len(U7)}}
    return M


def f1(x, d=1) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}"


def ci(r: dict | None, d=1) -> str:
    if not r or r.get("n", 0) < 2 or "ci95" not in r:
        return "n/a" if not r or r.get("estimate") is None else f"{r['estimate']:+.{d}f} (n={r.get('n')})"
    return f"{r['estimate']:+.{d}f} ({r['ci95'][0]:+.{d}f} to {r['ci95'][1]:+.{d}f})"


def report(M: dict) -> str:
    L = []
    w = L.append
    w("# W8d automatic report: does the 7B models' smaller probability-level distortion reduce planning harm?\n")
    w(f"Written {M.get('written', {}).get('time')} by job {M.get('written', {}).get('slurm_job')}, W8d commit "
      f"{M['commit']}; 1B units from W8c at {M['w8c_commit']}. Design: notes/research/W8d_design.md.\n")
    w("**Line cost**: expected success without the task line minus with it, in points (100 times the summed exact "
      "success probability of the takes the planner made). **Cost against the oracle**: the exact planner's expected "
      "success minus the model's (a regret relative to the threshold planner run with exact predictions). The unit of "
      "replication is the training seed; every comparison is paired by episode.\n")
    tg = M.get("train_gate") or {}
    w(f"**Training gate**: pass {tg.get('pass')}; seeds with both arms competent: "
      f"{(tg.get('criteria') or {}).get('seeds_both_competent')}. **Planner gate**: pass {(M.get('gate') or {}).get('pass')}."
      f" Runs excluded at 7B: {', '.join(M['excluded_7B']) or 'none'}.\n")
    w("## Primary family (confirmatory, Holm over three tests, margin 2 points)\n")
    w("| Test | What | Estimate (95% interval) | 90% interval | Seeds | p | Holm p | Sign-flip p | Reading |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k in FAMILY:
        r = M["primary"][k]
        c90 = f"{r['ci90'][0]:+.1f} to {r['ci90'][1]:+.1f}" if r.get("ci90") else "n/a"
        p = f"{r['p']:.4f}" if r.get("p") is not None else "n/a"
        sf = f"{r['p_sign_flip']:.3f}" if r.get("p_sign_flip") is not None else "n/a"
        w(f"| {k} | {PLAIN[k]} | {ci(r)} | {c90} | {r['n']} ({r.get('seeds')}) | {p} | {r['p_holm']:.4f} | {sf} | "
          f"{r['reading']} |")
    rep = M["primary"]["S3"]["replication_1B"]
    w(f"\nPrecondition of S2 and S3, the 1B privileged models' own line cost on these seeds: {ci(rep)}; replicates "
      f"{rep['replicates']}. Gap without the line, P - PR at 7B: {ci(M['primary']['S1']['gap_without_line_7B'])}; "
      f"at 1B: {ci(M['primary']['S2']['gap_without_line_1B'])}; P at 1B minus 7B: "
      f"{ci(M['primary']['S3']['size_gap_without_line'])}.\n")
    S = M["secondary"]
    w("## Each arm's line cost and costs against the oracle (secondary, unadjusted)\n")
    w("| Size | Arm | Unit | Line cost | Reading | Cost with the line | Cost without | Realised line cost |")
    w("|---|---|---|---|---|---|---|---|")
    for key, r in S["own"].items():
        size, arm, unit = key.split("|")
        g = lambda f: ci(S["regret"].get(f"{size}|{arm}|{unit}|{f}"))  # noqa: E731
        w(f"| {size} | {arm} | {unit} ({r['label']}) | {ci(r)} | {r['reading']} | {g('cost_with')} | "
          f"{g('cost_without')} | {g('line_cost_realised')} |")
    w(f"\nRatio of the mean line costs of P, 7B over 1B (descriptive): {S['ratio_7B_over_1B_P']}.\n")
    w("## Calibration control (P's cost with the line, raw minus after W8's two-parameter map)\n")
    for k, r in S["calibration"].items():
        w(f"- {k}: {ci(r)}")
    w("\n## Mediators at the planner's first decision, with the task line (threshold planner, W8's configuration)\n")
    w("Probability scale against the exact values under the aligned line. 'Wrong crossing': an open goal take predicted "
      "at least 0.5 whose exact probability is below 0.5.\n")
    w("| Quantity | 1B P | 7B P | P, 1B minus 7B | 1B PR | 7B PR |")
    w("|---|---|---|---|---|---|")
    for f in ("open_p_error", "open_wrong_cross", "settled_p", "settled_cross"):
        g = lambda k: ci(S["mediator"].get(k), 3)  # noqa: E731
        w(f"| {f} | {g('1B|P|' + f)} | {g('7B|P|' + f)} | {g('P 1B-7B|' + f)} | {g('1B|PR|' + f)} | {g('7B|PR|' + f)} |")
    w(f"\nSettled-failing takes per episode with the line, P at 1B minus 7B (the settled route): {ci(S['settled_route'], 3)}. "
      f"Share of episodes whose actions change with the line, P at 1B minus 7B: {ci(S['decision_change_P_1B_minus_7B'], 3)}.\n")
    w("## Probe layer (stored probe scores, descriptive)\n")
    w("| Size, arm | Uncertain: p(aligned) - p(neutral) | Uncertain: decision flips | Settled: shift | Settled: flips |")
    w("|---|---|---|---|---|")
    for k, v in M["probe_layer"].items():
        w(f"| {k} | {v.get('uncertain_shift', float('nan')):.3f} | {v.get('uncertain_flip', float('nan')):.3f} | "
          f"{v.get('settled_shift', float('nan')):.3f} | {v.get('settled_flip', float('nan')):.3f} |")
    w("\n## Layers per size and arm (means over seeds)\n")
    w("| Size | Arm and unit | Seeds | Line cost | Decision changes | First action a take, with / without | "
      "Settled-failing takes with / without | Looks with / without | Open log-odds error with / without |")
    w("|---|---|---|---|---|---|---|---|---|")
    for size in ("1B", "7B"):
        for k, v in M["layers"][size].items():
            w(f"| {size} | {k} | {v['seeds']} | {f1(v['line_cost'])} | {v['decision_change_share']:.3f} | "
              f"{v['first_take_with']:.2f} / {v['first_take_without']:.2f} | {v['strict_settled_with']:.3f} / "
              f"{v['strict_settled_without']:.3f} | {v['looks_with']:.2f} / {v['looks_without']:.2f} | "
              f"{f1(v['open_err_with'], 2)} / {f1(v['open_err_without'], 2)} |")
    w("\n## Value-of-information planner (exploratory; 100 episodes per model, precision limited)\n")
    for k, r in S["voi_exploratory"].items():
        w(f"- {k}: {ci(r)}, {r['n']} seeds; unadjusted reading: {r['reading']}")
    w("\n## Controls on the same episodes\n")
    for k, r in (M.get("controls") or {}).items():
        w(f"- {k}, cost against the oracle: {ci(r)}")
    for k, v in (M.get("exposure") or {}).get("b2", {}).items():
        w(f"- exposure {k}: availability min {v['availability_min']:.2f}, consequence min {v['consequence_min']:.2f}, "
          f"oracle success {100 * v['oracle_success_mean']:.1f}%")
    w("\n## Training runs (7B)\n")
    w("| Run | Finished | Recipe | Stable (max loss from step 60) | Competent (sighting) | Reproduces B7Bt's scores "
      "(median abs, correlation) | Adapter SHA-256 |")
    w("|---|---|---|---|---|---|---|")
    for k, v in M["train_runs"].items():
        rp = v.get("reproduction_vs_b7bt") or {}
        sp = f"{v['sighting_p']:.2f}" if v.get("sighting_p") is not None else "n/a"
        ml = f"{v['max_loss_from_step_60']:.3f}" if v.get("max_loss_from_step_60") is not None else "n/a"
        rr = (f"{rp.get('pass')} ({rp.get('median_abs', float('nan')):.3f}, {rp.get('pearson', float('nan')):.4f})"
              if rp else "n/a")
        w(f"| {k} | {v['finished']} | {v['recipe_ok']} | {v['stable']} ({ml}) | {v['competent']} ({sp}) | {rr} | "
          f"{(v.get('adapter_sha256') or 'none')[:16]} |")
    w("\n## Units not used\n")
    w("\n".join(f"- {p}" for p in M["problems"]) or "none")
    w("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root7", required=True)
    ap.add_argument("--root1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--w8c-commit", required=True)
    ap.add_argument("--probes", default=None)
    ap.add_argument("--b2-runs", default=None)
    a = ap.parse_args(argv)
    M = analyse(Path(a.root7), Path(a.root1), a.commit, a.w8c_commit, Path(a.probes) if a.probes else None,
                Path(a.b2_runs) if a.b2_runs else None)
    M["written"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    files = {"metrics.json": json.dumps(M, indent=1, default=str), "W8d_report.md": report(M)}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v.encode()).hexdigest()}  {k}\n" for k, v in files.items())
    for out in (Path(a.out + f"_{os.environ.get('SLURM_JOB_ID') or 'local'}"), Path(a.out)):
        out.mkdir(parents=True, exist_ok=True)
        for k, v in files.items():
            tmp = out / f".{k}.tmp{os.getpid()}"
            tmp.write_text(v)
            os.replace(tmp, out / k)
    print(files["SHA256SUMS"])


if __name__ == "__main__":
    main()
