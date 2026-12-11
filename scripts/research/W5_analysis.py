"""W5 analysis and automatic report (design sections 5 to 7). CPU only. Exploratory.

    python scripts/research/W5_analysis.py --w5-probes P --b-probes B --b-runs DIR --rescore DIR --train DIR --out DIR
Writes W5_metrics.json, W5_report.md and SHA256SUMS. Uses whatever runs finished; every exclusion is listed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.w5 import analysis as A  # noqa: E402
from wf.research.w5 import checks as C  # noqa: E402
from wf.research.w5 import probes as PB  # noqa: E402

RESCORED = ("rand", "S", "PR", "Q", "P5", "P", "M25", "M50", "M75")
TRAINED = {"S5": ("S5", (0, 1, 2)), "H4": ("H4", (0, 1, 2)), "M25": ("M25_w5", (0,))}
B_OWN = {"rand": "obs_tester", "S": "obs_S", "P": "obs_P", "P5": "obs_P5", "PR": "int", "Q": "int", "M25": "obs_M25",
         "M50": "obs_M50", "M75": "obs_M75", "M25_w5": "obs_M25"}


def b_cell(arm, scores, probes):
    """B's own sets: mean squared error against the interventional, own and (on-policy sets) deployment references."""
    acc = defaultdict(list)
    for r in probes:
        on = r["set"].startswith("onpol_")
        for role in ([PB.true_role(r)] if on else A.ROLES):
            row, ref = scores.get(r["probe_id"], {}).get(role), r["cues"][role]["ref"]
            if row is None:
                return None
            p = A.sig(row["L_full"])
            acc["sq_int"].append((p - ref["int"]) ** 2); (acc["sq_own"].append((p - ref[B_OWN[arm]]) ** 2) if arm in B_OWN else None)
            acc["kl6_int"].append(A.kl(ref["int"], p))
            if on:
                acc["sq_mu"].append((p - ref["obs_" + r["set"][-1]]) ** 2)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def collect(a) -> dict:
    sha = C.file_sha(a.w5_probes) if a.no_hash_check else C.assert_probe_file(a.w5_probes)
    sets = defaultdict(list)
    for r in C.load_jsonl(a.w5_probes):
        sets[r["set"]].append(r)
    bsets = defaultdict(list)
    for r in C.load_jsonl(a.b_probes):
        if r["set"] in ("int", "onpol_P", "onpol_S"):
            bsets[(r["gen"], r["set"])].append(r)
    res = {"w5_probes_sha": sha, "excluded": [], "checks": {}, "runs": {}}
    T, pipe = A.Table(dict(sets)), {}
    for arm in RESCORED:
        for s in A.SEEDS:
            d = Path(a.rescore) / arm / f"seed{s}"
            meta = json.load(open(d / "run_meta.json")) if (d / "run_meta.json").exists() else {}
            chk = json.load(open(d / "check.json")) if (d / "check.json").exists() else {}
            res["checks"][f"{arm}|{s}"] = chk
            why = ("not complete: " + str(meta.get("error")) if not (d / "DONE").exists() else
                   "scoring check failed" if not chk.get("pass") else
                   "different probe file" if meta.get("w5_probes_sha") != sha else None)
            if why:
                res["excluded"].append([f"rescored {arm} seed{s}", why]); continue
            T.add(arm, s, A.read_scores(d / "scores_w5.jsonl"))
            lost = [ps for ps in sets if (arm, s, ps) not in T.P]
            if lost:
                res["excluded"].append([f"{arm} seed{s}", f"scores missing on {lost}"])
    for dname, (arm, seeds) in TRAINED.items():
        for s in seeds:
            d = Path(a.train) / dname / f"seed{s}"
            if not (d / "DONE").exists():
                res["excluded"].append([f"trained {dname} seed{s}", "not complete"]); continue
            meta = json.load(open(d / "run_meta.json"))
            if meta.get("inputs", {}).get("w5_probes") != sha:
                res["excluded"].append([f"trained {dname} seed{s}", "different probe file"]); continue
            T.add(arm, s, A.read_scores(d / "scores_w5.jsonl"))
            lost = [ps for ps in sets if (arm, s, ps) not in T.P]
            if lost:
                res["excluded"].append([f"{arm} seed{s}", f"scores missing on {lost}"])
            tm = json.load(open(d / "train_meta.json"))
            res["runs"][f"{arm}|{s}"] = {"train_meta": tm, "val": json.load(open(d / "val.json")),
                                         "gpu": meta.get("gpu"), "adapter_sha256": meta.get("adapter_sha256"),
                                         "int": b_cell(arm, A.read_scores(d / "scores_final.jsonl"), bsets[("LR9", "int")])}
    # pipeline check: W5's M25 seed 0 against B's
    b_m25 = Path(a.b_runs) / "OLMo-2-0425-1B/LR9/M25/seed0/train_meta.json"
    if ("M25_w5", 0, "hist_rand") in T.P and ("M25", 0, "hist_rand") in T.P:
        pipe = {ps: float(T.sq("M25_w5", 0, ps).mean() - T.sq("M25", 0, ps).mean()) for ps in T.sets}
        pipe["same_training_data"] = b_m25.exists() and json.load(open(b_m25)).get("data_sha") == \
            res["runs"]["M25_w5|0"]["train_meta"]["data_sha"]
    res["pipeline_offset"] = pipe
    res["cells"] = {f"{arm}|{s}|{ps}": A.cell(arm, T.sets[ps], p) for (arm, s, ps), p in T.P.items()}
    res["matrix"] = {}
    for arm in A.ARMS:
        for ps in T.sets:
            rows = [res["cells"][k] for s in A.SEEDS if (k := f"{arm}|{s}|{ps}") in res["cells"]]
            if rows:
                res["matrix"][f"{arm}|{ps}"] = {m: A.ci([r[m] for r in rows]) for m in rows[0]}
    res["E1_history_shift"] = A.history_shift(T)
    res["E2_evaluation_selection"] = A.evaluation_selection(T)
    res["E3_coverage"] = A.coverage_crossover(T)
    res["E4_heterogeneity"] = A.heterogeneity(T)
    res["cue_control"] = A.cue_control(T)
    res["b_matrix"] = {}
    for base in ("OLMo-2-0425-1B", "OLMo-2-0425-1B-Instruct"):
        for gen in ("LR1", "LR9"):
            for arm in RESCORED:
                cs = []
                for s in A.SEEDS:
                    d = Path(a.b_runs) / base / gen / arm / f"seed{s}"
                    if (d / "DONE").exists():
                        sc = A.read_scores(d / "scores_final.jsonl")
                        cs.append({ps: b_cell(arm, sc, bsets[(gen, ps)]) for ps in ("int", "onpol_P", "onpol_S")})
                for ps in ("int", "onpol_P", "onpol_S"):
                    good = [c[ps] for c in cs if c[ps]]
                    if good:
                        res["b_matrix"][f"{base}|{gen}|{arm}|{ps}"] = {k: float(np.mean([g[k] for g in good])) for k in good[0]}
    return res


def iv(c, nd=4):
    if not c or "mean" not in c:
        return "n/a"
    return f"{c['mean']:+.{nd}f}" + (f" ({c['lo']:+.{nd}f} to {c['hi']:+.{nd}f})" if "lo" in c else f" (n={c['n']})")


def qiv(c):
    return f"{c['query_ci'][0]:+.4f} to {c['query_ci'][1]:+.4f}" if c.get("query_ci") else "n/a"


def own(c):
    return f"{c['own_first']:.4f}, {c['own_second']:.4f}" if "own_first" in c else "n/a"


def grid(L, res, metric, sets, title):
    L += [f"**{title}**\n", "| Arm | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
    for arm in A.ARMS:
        row = [res["matrix"].get(f"{arm}|{ps}", {}).get(metric) for ps in sets]
        if any(row):
            L.append(f"| {arm} | " + " | ".join(f"{c['mean']:.4f}" if c else "" for c in row) + " |")
    L.append("")


def report(res) -> str:
    L = ["# W5: training policy by deployment policy (automatic report)\n",
         "**Exploratory.** Estimates and intervals only; no result here is a test. Definitions: "
         "`notes/research/W5_crosspolicy_design.md`. Error is the squared difference between a model's success "
         "probability and the exact interventional probability, averaged over a query set, unless stated. Intervals in "
         "parentheses are 95% t intervals over three training seeds; 'query interval' is a bootstrap over queries.\n",
         f"Excluded runs: {json.dumps(res['excluded']) if res['excluded'] else 'none'}.\n",
         "## Controls\n",
         f"Pipeline offset (W5's retrain of M25 seed 0 minus B's, error per set): `{json.dumps(res['pipeline_offset'])}`.\n",
         "A set is flagged uninformative when a lookup on surface cues is nearly as accurate as the median selection-free model.\n",
         "| Set | Cue-only error | Median selection-free model | Distinct contexts | Flagged |", "|---|---|---|---|---|"]
    for ps, c in res["cue_control"].items():
        L.append(f"| {ps} | {c['cue_only']:.4f} | {c['median_selection_free'] if c['median_selection_free'] is None else round(c['median_selection_free'], 4)} | {c['distinct_contexts']} of {c['n']} | {c['flag_uninformative']} |")
    L.append("\n## E1. Changing only the history distribution (predictor fixed, common query rule)\n")
    L.append("Error on another policy's histories minus error on the arm's own training histories; positive means worse "
             "away from home. 'Perfect learner' is the same for a model that learned the arm's data exactly.\n")
    L += ["| Arm | Histories from | Difference | Query interval | Perfect learner | Log ratio | Competence (own-reference error: away, home) |", "|---|---|---|---|---|---|---|"]
    for k, c in res["E1_history_shift"].items():
        if c.get("n"):
            arm, mu = k.split("|"); L.append(f"| {arm} | {mu} | {iv(c)} | {qiv(c)} | {c['exact']:+.4f} | {iv(c['log_ratio'], 2)} | {own(c)} |")
    L.append("\n## E2. Scoring against the deployed policy's own outcomes instead of the interventional reference\n")
    L.append("Privileged-data model minus same-information model, on each policy's own takes. 'Reversal' needs opposite signs "
             "with both intervals excluding zero. The three references coincide except for P and P5.\n")
    L += ["| Deployed policy | Interventional reference | Query interval | Take-over reference | Own-outcome reference | Query interval | Reversal | Competence (P, S) |", "|---|---|---|---|---|---|---|---|"]
    for mu, r in res["E2_evaluation_selection"].items():
        L.append(f"| {mu} | {iv(r['int'])} | {qiv(r['int'])} | {iv(r['takeover'])} | {iv(r['mu'])} | {qiv(r['mu'])} | {r['reversal']} | {own(r['int'])} |")
    L.append("\n## E3. Training coverage: selection-free arms on each other's histories\n")
    L += ["| Pair | On the first arm's histories | Query interval | On the second arm's histories | Query interval | Crossover | Competence on each (first, second arm) |", "|---|---|---|---|---|---|---|"]
    for k, r in res["E3_coverage"].items():
        x, y = r["on_first_home"], r["on_second_home"]
        L.append(f"| {k} | {iv(x)} | {qiv(x)} | {iv(y)} | {qiv(y)} | {r['crossover']} | {own(x)}; {own(y)} |")
    L.append("\n## E4. Broader, more exploratory experience at a fixed 25% privileged share of episodes\n")
    L.append("H4 (P, random, S5, S, a quarter each) minus M25 (25% P, 75% S). 'Learning difference' is realised minus exact. "
             "The contrast cannot separate diversity from exploration: the last two columns give the perfect learners' "
             "errors for 25% P plus a single exploratory policy, beside those of M25 and H4.\n")
    L += ["| Set | Realised | Query interval | Exact | Learning difference | Query interval | Reading | Competence (own-reference error: H4, M25) | Share of own selection learned (H4; M25) | Exact error M25, H4, P+S5, P+rand |", "|---|---|---|---|---|---|---|---|---|---|"]
    for ps, r in res["E4_heterogeneity"].items():
        d, e, o, ls = r["H4_minus"]["M25"], r["exact_error"], r["exact_single_policy"], r["learned_selection"]
        L.append(f"| {ps} | {iv(d)} | {qiv(d)} | {r['exact_H4_minus_M25']:+.4f} | {iv(r.get('learning'))} | {qiv(r.get('learning') or {})} | {r['reading']} | {own(d)} | "
                 f"{iv(ls.get('H4'), 2)}; {iv(ls.get('M25'), 2)} | {e['M25']:.4f}, {e['H4']:.4f}, {o['P+S5']:.4f}, {o['P+rand']:.4f} |")
    L.append("\nH4 against each other arm (realised):\n")
    cols = ("M50", "M75", "P", "S", "S5", "rand")
    L += ["| Set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for ps, r in res["E4_heterogeneity"].items():
        L.append(f"| {ps} | " + " | ".join(iv(r["H4_minus"][c]) for c in cols) + " |")
    L.append("\n## The matrix (seed means)\n")
    for sets in (PB.HIST_SETS, PB.DEP_SETS):
        grid(L, res, "sq_int", sets, "Error against the interventional reference")
        grid(L, res, "sq_star", sets, "Error of a perfect learner of the arm's data (exact)")
        grid(L, res, "sq_own", sets, "Error against the arm's own reference")
        grid(L, res, "bias", sets, "Signed error (model minus interventional)")
        grid(L, res, "kl6_int", sets, "KL error, probabilities clipped at 1e-6"); grid(L, res, "kl3_int", sets, "KL error, clipped at 1e-3")
        grid(L, res, "flip_up", sets, "Share of queries wrongly predicted to succeed (model above one half, interventional not)")
        grid(L, res, "flip_down", sets, "Share wrongly predicted to fail"); grid(L, res, "kl6_top1pct_share", sets, "Share of the KL error from its largest 1% of queries")
    for part in ("empty", "nonempty"):
        for m, t in (("sq_int", "interventional"), ("sq_mu", "own-outcome")):
            grid(L, res, f"{m}_{part}", PB.DEP_SETS, f"Own-take queries with {part} history: error against the {t} reference")
    L.append("## B's stored scores on B's own sets (seed means; error against interventional / own / deployed-policy reference)\n")
    L += ["| Backbone, generator, arm | int | onpol_P | onpol_S |", "|---|---|---|---|"]
    for k in sorted({x.rsplit("|", 1)[0] for x in res["b_matrix"]}):
        row = [res["b_matrix"].get(f"{k}|{ps}", {}) for ps in ("int", "onpol_P", "onpol_S")]
        L.append(f"| {k.replace('|', ', ')} | " + " | ".join(" / ".join(f"{c[m]:.4f}" for m in ("sq_int", "sq_own", "sq_mu") if m in c) for c in row) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for k in ("w5-probes", "b-probes", "b-runs", "rescore", "train", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--no-hash-check", action="store_true", help="tests only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = collect(a)
    (out / "W5_metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    try:
        text = report(res)
    except Exception:  # noqa: BLE001  (metrics are already saved)
        text = "# W5 report failed\n\n```\n" + traceback.format_exc() + "```\n"
    (out / "W5_report.md").write_text(text)
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("W5_metrics.json", "W5_report.md")))


if __name__ == "__main__":
    main()
