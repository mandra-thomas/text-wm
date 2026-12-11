"""W5 analysis and automatic report (design sections 5, 6 and 9). CPU only.

    python scripts/research/W5_analysis.py --w5-probes W5_PROBES.jsonl --b-probes B_PROBES.jsonl \
        --b-runs B_RUNS_ROOT --rescore W5_RESCORE_ROOT --train W5_TRAIN_ROOT --out ANALYSIS_DIR [--no-coverage]

Writes ANALYSIS_DIR/W5_metrics.json, ANALYSIS_DIR/W5_report.md and ANALYSIS_DIR/SHA256SUMS.
Every number in the report is read from W5_metrics.json. Nothing is selected after reading: the tables are fixed here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.w5 import analysis as A  # noqa: E402

B_SETS = ("int", "int_long", "onpol_P", "onpol_S")
B_ARMS = ("rand", "S", "P", "P5", "PR", "Q", "M25", "M50", "M75")
RESCORED_ARMS = B_ARMS
W5_TRAINED = {"S5": "S5", "H3": "H3", "S": "S_w5"}       # run directory name -> analysis name
BASES = ("OLMo-2-0425-1B", "OLMo-2-0425-1B-Instruct")


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def by_set(probes):
    d = defaultdict(list)
    for r in probes:
        d[r["set"]].append(r)
    return d


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def b_gate_module():
    spec = importlib.util.spec_from_file_location("B_gate", ROOT / "scripts/research/B_gate.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def collect(a) -> dict:
    w5 = by_set([r for r in load_jsonl(a.w5_probes) if r["gen"] == "LR9"])
    bprobes_all = load_jsonl(a.b_probes)
    bp = {g: by_set([r for r in bprobes_all if r["gen"] == g]) for g in ("LR1", "LR9")}
    res = {"inputs": {"w5_probes_sha": sha(Path(a.w5_probes)), "b_probes_sha": sha(Path(a.b_probes))},
           "runs": {}, "excluded": [], "rescore_checks": {}}
    M_w5, M_b = {}, {}
    raw = {}                      # (arm, seed) -> W5 score dict, for the coverage analysis

    # rescored B adapters on the W5 deployment sets
    for arm in RESCORED_ARMS:
        for s in A.SEEDS:
            d = Path(a.rescore) / arm / f"seed{s}"
            chk = json.load(open(d / "check.json")) if (d / "check.json").exists() else None
            res["rescore_checks"][f"{arm}|{s}"] = chk
            if not (d / "DONE").exists():
                res["excluded"].append({"run": f"rescore {arm} seed{s}", "reason": "not complete"}); continue
            if not (chk and chk.get("pass")):
                res["excluded"].append({"run": f"rescore {arm} seed{s}", "reason": "scoring check failed"}); continue
            sc = A.read_scores(d / "scores_w5.jsonl")
            raw[(arm, s)] = sc
            for pset in A.DEP_SETS:
                m = A.cell_metrics(arm, sc, w5[pset])
                if m is not None:
                    M_w5[(arm, s, pset)] = m

    # W5-trained arms (S5, H3, and the S retrain): W5 sets and B's int/onpol sets
    gate = b_gate_module()
    lr9_int = {r["probe_id"]: r for r in bp["LR9"]["int"]}
    res["new_arm_competence"] = {}
    for dname, arm in W5_TRAINED.items():
        for s in A.SEEDS:
            d = Path(a.train) / dname / f"seed{s}"
            if not (d / "DONE").exists():
                if not (dname == "S" and s != 0):
                    res["excluded"].append({"run": f"train {dname} seed{s}", "reason": "not complete"})
                continue
            sc = A.read_scores(d / "scores_w5.jsonl")
            raw[(arm, s)] = sc
            for pset in A.DEP_SETS:
                m = A.cell_metrics(arm, sc, w5[pset])
                if m is not None:
                    M_w5[(arm, s, pset)] = m
            sb = A.read_scores(d / "scores_final.jsonl")
            for pset in ("int", "onpol_P", "onpol_S"):
                m = A.cell_metrics(arm, sb, bp["LR9"][pset])
                if m is not None:
                    M_b[("OLMo-2-0425-1B", "LR9", arm, s, pset)] = m
            try:
                res["new_arm_competence"][f"{arm}|{s}"] = gate.gate(d, lr9_int)
            except Exception as e:  # noqa: BLE001
                res["new_arm_competence"][f"{arm}|{s}"] = {"error": repr(e)}
            res["runs"][f"train {dname} seed{s}"] = {
                "train_meta": json.load(open(d / "train_meta.json")), "val": json.load(open(d / "val.json")),
                "run_meta": {k: v for k, v in json.load(open(d / "run_meta.json")).items() if k != "pip_freeze"}}

    # B's stored scores on B's sets (descriptive matrix columns int, int_long, onpol_P, onpol_S)
    for base in BASES:
        for gen in ("LR1", "LR9"):
            for arm in B_ARMS:
                for s in A.SEEDS:
                    d = Path(a.b_runs) / base / gen / arm / f"seed{s}"
                    if not (d / "DONE").exists():
                        continue
                    sc = A.read_scores(d / "scores_final.jsonl")
                    for pset in B_SETS:
                        m = A.cell_metrics(arm, sc, bp[gen][pset])
                        if m is not None:
                            M_b[(base, gen, arm, s, pset)] = m
                    if base == BASES[0] and gen == "LR9" and arm == "S" and s == 0:
                        res["b_S_seed0_data_sha"] = json.load(open(d / "train_meta.json")).get("data_sha")

    # pipeline check: data identity and K_int agreement
    M_b_lr9 = {(arm, s, ps): m for (b, g, arm, s, ps), m in M_b.items() if b == BASES[0] and g == "LR9"}
    pc = A.pipeline_check(M_w5, M_b_lr9)
    w5s = res["runs"].get("train S seed0", {}).get("train_meta", {}).get("data_sha")
    pc["data_sha_identical"] = bool(w5s is not None and w5s == res.get("b_S_seed0_data_sha"))
    pc["pass"] = bool(pc["pass"] and pc["data_sha_identical"])
    res["pipeline_check"] = pc

    res["primary"] = A.primary_family(M_w5, t4_interpretable=pc["pass"])
    res["primary_other_scales"] = A.secondary_scales(M_w5)
    res["matrix_w5"] = A.arm_cells(M_w5)
    res["matrix_b"] = {f"{b}|{g}": A.arm_cells({(arm, s, ps): m for (bb, gg, arm, s, ps), m in M_b.items()
                                                if bb == b and gg == g}) for b in BASES for g in ("LR1", "LR9")}
    res["ranking_w5"] = A.ranking_agreement(M_w5)
    bl = A.fit_baselines(bp["LR9"]["int"])
    res["baselines_lr9"] = A.baseline_cells(bl, {**{k: w5[k] for k in A.DEP_SETS},
                                                 **{k: bp["LR9"][k] for k in B_SETS}})
    res["exact_deployment_selection"] = {
        ps: float(np.mean([r["cues"][A.probe_roles(r)[0]]["ref"][A.DEP_REF[ps]] - r["cues"][A.probe_roles(r)[0]]["ref"]["int"]
                           for r in w5[ps]])) for ps in A.DEP_SETS}
    res["per_run_w5"] = {f"{arm}|{s}|{ps}": m for (arm, s, ps), m in M_w5.items()}
    res["t4_vs_best_component"] = t4_vs_best(M_w5)
    t4 = res["primary"]["T4"]
    wide = t4.get("lo90") is not None and (t4["hi90"] - t4["lo90"]) > 2 * A.MARGIN
    res["expansion"] = {"rule": "T4 not determined and its 90% interval wider than +-margin (design 7.5)",
                        "triggered": bool(t4.get("reading", "").startswith("not determined") and wide)}
    if not a.no_coverage:
        res["coverage"] = coverage(w5, raw)
    res["cells_computed"] = {"w5_arm_cells": len(res["matrix_w5"]),
                             "b_arm_cells": sum(len(v) for v in res["matrix_b"].values()),
                             "per_run_w5": len(res["per_run_w5"])}
    return res, M_w5


def t4_vs_best(M: dict) -> dict:
    """Exploratory: H3's held-out interventional error minus the best single component's (chosen per seed)."""
    ds = []
    for s in A.SEEDS:
        v = {arm: [M.get((arm, s, ps), {}).get("K_int") for ps in A.HELD_OUT] for arm in ("H3",) + A.H3_COMPONENTS}
        if any(None in x for x in v.values()):
            continue
        m = {k: float(np.mean(x)) for k, x in v.items()}
        ds.append(m["H3"] - min(m[c] for c in A.H3_COMPONENTS))
    return A.t_test(ds)


BANDS = ((0, 0, "0"), (1, 9, "1-9"), (10, 10**9, "10+"))


def coverage(w5: dict, raw: dict, n_train: int = 20000) -> dict:
    """Exploratory (design 8.2): exact training-context counts of each deployment query, per arm and seed, and the mean
    learning residual K_own by coverage band. Needs the training sequences, regenerated from the seeds on CPU."""
    from wf.research.house import data as D
    from wf.research.w5 import data as WD
    out = {}
    for arm in ("rand", "S5", "S", "P", "P5", "PR", "Q", "H3"):
        for s in A.SEEDS:
            seqs = WD.build_sequences("LR9", arm, n_train, s) if arm in ("S5", "H3") else \
                D.build_sequences("LR9", arm, n_train, s)
            cov = A.take_contexts(seqs)
            band_res = {b[2]: [] for b in BANDS}
            for ps in A.DEP_SETS:
                cb = A.coverage_bands(cov, w5[ps], lambda r, role: D.probe_prompt(r, role))
                n = [c for (_pid, _r, c) in cb]
                sc = raw.get((arm, s))
                if sc:
                    recs = {r["probe_id"]: r for r in w5[ps]}
                    for pid, role, c in cb:
                        row = sc.get(pid, {}).get(role)
                        if row is None:
                            continue
                        k = A.kl(A.own_ref_for(arm, recs[pid], role), A.sig(row["L_full"]))
                        for lo, hi, name in BANDS:
                            if lo <= c <= hi:
                                band_res[name].append(k)
                out[f"{arm}|{s}|{ps}"] = {"share_seen": float(np.mean([c > 0 for c in n])),
                                         "share_seen_10plus": float(np.mean([c >= 10 for c in n])),
                                         "median_count": float(np.median(n))}
            out[f"{arm}|{s}|_bands"] = {b: {"K_own": float(np.mean(v)) if v else None, "n": len(v)}
                                        for b, v in band_res.items()}
    return out


# ------------------------------------------------------------------------------------------ report


def f(x, nd=3):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def report(res: dict) -> str:
    L = []
    P = res["primary"]
    L.append("# W5 results: training-policy by deployment-policy matrix in the house world (automatic report)\n")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `scripts/research/W5_analysis.py` from "
             f"`W5_metrics.json`. Design: `notes/research/W5_crosspolicy_design.md`. W5 probe file SHA-256 "
             f"`{res['inputs']['w5_probes_sha'][:16]}...`; B probe file `{res['inputs']['b_probes_sha'][:16]}...`.\n")
    L.append("All error numbers are mean Bernoulli KL divergences in nats per query, on the task line the deployed "
             "episode actually had. A seed is one training run; contrasts are paired by seed (seeds 0, 1, 2; t on 2 "
             "degrees of freedom). Generator LR9, OLMo 2 1B base, LoRA.\n")
    L.append("## 1. Primary family (confirmatory, pre-specified, Holm over four tests)\n")
    L.append("Readings: *difference* if the Holm-adjusted p is at most 0.05; *no difference* only if the unadjusted 90% "
             f"interval lies inside plus or minus {A.MARGIN} nats; otherwise *not determined*.\n")
    L.append("| Test | Question | Estimate | 95% interval | 90% interval | p | Holm p | Per-seed values | Reading |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, t in P.items():
        ps = ", ".join(f"{v:+.4f}" for v in t.get("per_seed", []))
        L.append(f"| {k} | {t['question']} | {f(t.get('mean'), 4)} | {f(t.get('lo95'), 4)} to {f(t.get('hi95'), 4)} | "
                 f"{f(t.get('lo90'), 4)} to {f(t.get('hi90'), 4)} | {f(t.get('p'), 4)} | {f(t.get('holm_p'), 4)} | "
                 f"{ps} | {t['reading']} |")
    L.append("")
    L.append("**The same contrasts on the other pre-specified scales (descriptive).** Squared probability error (sq_int), signed probability error "
             "(model minus interventional), share of queries whose success/failure decision differs from the "
             "interventional one (both directions, then optimistic and pessimistic separately), and the log-odds "
             "error on unsettled queries. For T1 only the privileged-minus-same-information difference on dep_P is "
             "given, since the evaluation-selection term on these scales is model-free (section 3).\n")
    L.append("| Scale | Contrast | Estimate | 95% interval | n |")
    L.append("|---|---|---|---|---|")
    for key, d in res["primary_other_scales"].items():
        for name, t in d.items():
            L.append(f"| {key} | {name} | {f(t.get('mean'), 4)} | {f(t.get('lo95'), 4)} to {f(t.get('hi95'), 4)} | {t.get('n')} |")
    L.append("")
    L.append("## 2. Validity checks\n")
    pc = res["pipeline_check"]
    L.append(f"- Pipeline equivalence (W5 retrain of the same-information arm, seed 0, against B's run): identical "
             f"training data {pc.get('data_sha_identical')}; absolute K_int difference on B's int set "
             f"{f(pc.get('int_K_int'), 4)}, on the held-out deployment mean {f(pc.get('heldout_K_int'), 4)}; tolerance "
             f"{A.PIPE_TOL}; pass {pc.get('pass')}. If it fails, T4 is reported as not interpretable.")
    n_fail = sum(1 for v in res["rescore_checks"].values() if not (v and v.get("pass")))
    L.append(f"- Scoring reproduction of B's stored scores on check probes: {len(res['rescore_checks']) - n_fail} of "
             f"{len(res['rescore_checks'])} rescored runs pass (median absolute difference at most 0.02 nats, 95th "
             "percentile at most 0.10).")
    L.append(f"- Excluded runs: {json.dumps(res['excluded']) if res['excluded'] else 'none'}.")
    L.append("- Competence of the new runs (B's four gate criteria on B's int probes; descriptive, no exclusion):")
    for k, v in res.get("new_arm_competence", {}).items():
        L.append(f"  - {k}: pass {v.get('pass')}, KL {f(v.get('kl_model'), 4)} (blind {f(v.get('kl_blind_baseline'), 3)}), "
                 f"AUC settled {f(v.get('auc_unsettled_vs_settled'), 3)}, AUC high/low {f(v.get('auc_high_vs_low'), 3)}, "
                 f"median mass {f(v.get('median_mass'), 4)}")
    L.append("\n**Negative-control baselines** (no model): interventional KL of a history-blind predictor (one constant "
             "per task line) and a cue-only predictor (mean exact probability by task line, whether a look reported "
             "the object in the queried box, and whether the history shows a surface settlement), both fitted on B's "
             "LR9 int probes.\n")
    L.append("| Set | Blind | Cue-only | Queries |")
    L.append("|---|---|---|---|")
    for ps, v in res["baselines_lr9"].items():
        L.append(f"| {ps} | {v['K_int_blind']:.4f} | {v['K_int_cue']:.4f} | {v['n']} |")
    L.append("\n**Exact selection of each deployment policy** (mean of its on-policy success probability minus the "
             "interventional one over its queries; model-free):\n")
    L.append("| Set | Mean on-policy minus interventional probability |")
    L.append("|---|---|")
    for ps, v in res["exact_deployment_selection"].items():
        L.append(f"| {ps} | {v:+.4f} |")
    L.append("\n## 3. The matrix (descriptive)\n")
    L.append("Seed means (95% t interval) of the interventional error K_int, the on-policy-outcome error K_dep, a "
             "perfect learner's interventional error Kstar (exact), and the learning residual K_own, per training "
             "arm (rows) and deployment set (columns).\n")
    MW = res["matrix_w5"]
    arms = sorted({k.split("|")[0] for k in MW})
    for key in ("K_int", "K_dep", "Kstar", "K_own", "ES", "bias", "Sigma", "R", "flip"):
        L.append(f"**{key}**\n")
        L.append("| Arm | " + " | ".join(A.DEP_SETS) + " |")
        L.append("|---|" + "---|" * len(A.DEP_SETS))
        for arm in arms:
            cells = []
            for ps in A.DEP_SETS:
                c = MW.get(f"{arm}|{ps}|{key}")
                cells.append("" if not c or c.get("mean") is None else
                             (f"{c['mean']:.4f}" + (f" ({c['lo95']:.4f} to {c['hi95']:.4f})" if c.get("lo95") is not None else "")))
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("**Ranking of arms by on-policy-outcome scoring against interventional scoring** (Kendall tau over seed "
             "means; descriptive):\n")
    L.append("| Set | Kendall tau | Best by on-policy outcomes | Best by interventional |")
    L.append("|---|---|---|---|")
    for ps, v in res["ranking_w5"].items():
        L.append(f"| {ps} | {v['kendall_tau']:+.3f} | {v['best_by_dep']} | {v['best_by_int']} |")
    L.append("\n### B's existing sets (stored B scores; descriptive)\n")
    for bg, cells in res["matrix_b"].items():
        if not cells:
            continue
        arms_b = sorted({k.split("|")[0] for k in cells})
        L.append(f"**{bg}, K_int / K_dep / K_own (seed means)**\n")
        L.append("| Arm | " + " | ".join(B_SETS) + " |")
        L.append("|---|" + "---|" * len(B_SETS))
        for arm in arms_b:
            row = []
            for ps in B_SETS:
                v = [cells.get(f"{arm}|{ps}|{k}", {}).get("mean") for k in ("K_int", "K_dep", "K_own")]
                row.append("" if v[0] is None else " / ".join(f"{x:.4f}" for x in v))
            L.append(f"| {arm} | " + " | ".join(row) + " |")
        L.append("")
    if "coverage" in res:
        L.append("## 4. Coverage (exploratory)\n")
        L.append("Share of deployment queries whose exact text context occurs at least once (and at least ten times) in "
                 "the arm's training data, seed mean.\n")
        L.append("| Arm | " + " | ".join(A.DEP_SETS) + " |")
        L.append("|---|" + "---|" * len(A.DEP_SETS))
        cv = res["coverage"]
        for arm in ("rand", "S5", "S", "P", "P5", "PR", "Q", "H3"):
            row = []
            for ps in A.DEP_SETS:
                v = [cv.get(f"{arm}|{s}|{ps}") for s in A.SEEDS]
                v = [x for x in v if x]
                row.append("" if not v else f"{np.mean([x['share_seen'] for x in v]):.2f} / "
                                            f"{np.mean([x['share_seen_10plus'] for x in v]):.2f}")
            L.append(f"| {arm} | " + " | ".join(row) + " |")
        L.append("")
        L.append("Mean learning residual K_own by how often the query's exact context occurs in the training data "
                 "(all deployment sets pooled; seed mean, number of queries):\n")
        L.append("| Arm | 0 times | 1 to 9 | 10 or more |")
        L.append("|---|---|---|---|")
        for arm in ("rand", "S5", "S", "P", "P5", "PR", "Q", "H3"):
            row = []
            for _lo, _hi, name in BANDS:
                v = [cv.get(f"{arm}|{s}|_bands", {}).get(name) for s in A.SEEDS]
                v = [x for x in v if x and x["K_own"] is not None]
                row.append("" if not v else f"{np.mean([x['K_own'] for x in v]):.4f} ({int(np.mean([x['n'] for x in v]))})")
            L.append(f"| {arm} | " + " | ".join(row) + " |")
        L.append("")
    e = res.get("t4_vs_best_component", {})
    L.append("## 4b. Heterogeneity against the best single component (exploratory)\n")
    L.append(f"H3 minus the best of rand, S5, S per seed, held-out mean: {f(e.get('mean'), 4)} "
             f"({f(e.get('lo95'), 4)} to {f(e.get('hi95'), 4)}), n = {e.get('n')}.\n")
    L.append("## 5. Expansion rule and cells computed\n")
    L.append(f"Expansion rule (design 7.5): triggered = {res.get('expansion', {}).get('triggered')}.\n")
    L.append(f"{json.dumps(res['cells_computed'])}. Only the four primary tests carry the readings difference, no "
             "difference or not determined; every other number is descriptive.\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w5-probes", required=True); ap.add_argument("--b-probes", required=True)
    ap.add_argument("--b-runs", required=True); ap.add_argument("--rescore", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-coverage", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res, _ = collect(a)
    (out / "W5_metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    (out / "W5_report.md").write_text(report(res))
    (out / "expansion.json").write_text(json.dumps(res["expansion"], indent=1))
    with open(out / "SHA256SUMS", "w") as fh:
        for p in ("W5_metrics.json", "W5_report.md", "expansion.json"):
            fh.write(f"{sha(out / p)}  {p}\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
