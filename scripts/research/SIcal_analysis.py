"""SIcal smoke gate and report (SIcal design, sections 7 and 8). CPU.

    python scripts/research/SIcal_analysis.py smoke  SMOKE_RUN_DIR PROBES_DIR OUT.json
    python scripts/research/SIcal_analysis.py report RUNS_ROOT PROBES_DIR OUT_DIR

smoke : the tiny run finished; tokenization check passed; no held-out settlement in its training text; its config is a
        smoke config; every file's score rows are complete and are neutral-line-U rows only; every competence number is
        finite; and the fast scorer agrees with SI2's own scorer (equivalence check).
report: SIcal_metrics.json, SIcal_report.md (numbers from the JSON), SHA256SUMS. Runs that are missing, unfinished or
        unusable are listed, never imputed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.sical import analysis_cal as AC
from wf.research.sical import probes_cal as PC
from wf.research.sical import recipes as RC


def smoke(d: Path, pdir: Path) -> dict:
    probes = AC.load_probes(pdir)
    j = lambda f: json.load(open(d / f)) if (d / f).exists() else {}
    rec = AC.run_record(d, probes, j("config.json").get("recipe", "R0"), RC.SMOKE_SEED, smoke=True,
                        probe_sha=AC.probe_shas(pdir))
    comp = j("competence.json")
    finite = all(np.isfinite(comp.get(f, {}).get("auc", np.nan)) for f in PC.FILES) and all(
        np.isfinite(comp.get("F1", {}).get(k, np.nan)) for k in ("kl_model", "kl_blind"))
    eq = (comp.get("F1") or {}).get("equivalence") or {}
    c = {"done": (d / "DONE").exists(), "tokcheck": bool(j("tokcheck.json").get("pass")),
         "run_checks": rec["usable"], "finite": bool(finite),
         "equivalence_rows": eq.get("n") == RC.SMOKE["equiv_n"]}
    return {"pass": bool(all(c.values())), "checks": c, "problems": rec["problems"], "equivalence": eq,
            "wall_sec": j("run_meta.json").get("wall_sec")}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def f(v, nd=3):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


def ci(o, nd=3):
    if o.get("n", 0) >= 2:
        return f"{f(o['mean'], nd)} ({f(o['ci90'][0], nd)} to {f(o['ci90'][1], nd)})"
    return f"{f(o.get('mean'), nd)} (one seed)" if o.get("n") == 1 else "n/a"


def md(m: dict) -> str:
    v, L = m["verdict"], []
    L += ["# SIcal results: is the natural world model reliably competent? (generated)", "",
          "**Post hoc, new question on new data.** SIcal was designed on 2026-12-12, after SI2 and SI2c stopped at SI2's "
          "competence rule. Across those studies 4 of 12 natural-arm seeds scored below the AUC threshold of 0.90 "
          "(0.898, 0.896, 0.889, 0.848). SIcal does not change that rule or re-read those studies. It trains SI2's natural "
          "world model on fresh seeds (41 to 46) under three recipes and measures SI2's competence rule, unchanged, on "
          "fresh probe files. It never scores a probe or a line from which a dependence on the task line could be computed.",
          "",
          "*Competence* (SI2's rule, per run): on the competence probes, the model's KL divergence from the exact answer is "
          "at most half of a history-blind baseline's, and the AUC for telling unsettled probes (outcome still open) from "
          "settled failures under the line that names no object, uninformative template, is at least 0.90.", "",
          "Recipes: " + "; ".join(f"{k}, {w}" for k, w in RC.WORDS.items()) + ".", "",
          "## Primary verdict (pre-specified): is the twice-trained recipe reliably competent?", "",
          f"**{v['reading']}.**", "",
          "The rule, fixed before any data: all six fresh seeds competent by SI2's rule on the primary fresh file (F1), "
          "with median readout mass at least 0.90; every AUC at least 0.92 (a margin of 0.02) on F1 and on the second "
          "fresh file (F2), and at least 0.90 on SI2's own file (S); and the one-sided 90% prediction bound for a new "
          "seed's AUC on F1, from a normal model of log(1 - AUC) with its SD floored at 0.30, at least 0.90. What it is "
          "meant to guarantee: a fresh seed passes SI2's threshold with probability at least 0.95. 'Reliable' holds under "
          "that normal model; six passes in six alone bound that probability below only at 0.68 (90%). 'Not certified' is "
          "not evidence that the recipe is bad.", "",
          f"Candidate AUCs on F1: {', '.join(f(x) for x in v['auc_F1']) or 'none'}; on F2: "
          f"{', '.join(f(x) for x in v['auc_F2']) or 'none'}; on S: {', '.join(f(x) for x in v['auc_S']) or 'none'}. "
          f"Prediction bound for a new seed: {f(v['prediction_bound'].get('lower_auc'))} (log-scale SD observed "
          f"{f(v['prediction_bound'].get('sd_observed'), 2)}, used {f(v['prediction_bound'].get('sd_used'), 2)}).", ""]
    if v["seeds_not_usable"]:
        L += ["Unusable candidate runs (listed, not imputed): " + "; ".join(
            f"seed {s}: {', '.join(p)}" for s, p in v["seeds_not_usable"].items()), ""]
    L += ["## Every run", "",
          "| Recipe | Seed | Usable | AUC F1 | AUC F2 | AUC S (SI2's file) | KL ratio F1 | Readout mass F1 | "
          "Validation loss | SI2-competent | Note | Problems |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in m["runs"].items():
        a, ms = r.get("auc", {}), r.get("median_mass", {})
        comp = ("yes" if r.get("si2_competent") and r.get("mass_ok") else
                ("no (" + ", ".join(r.get("failed_parts", [])) + ")" if r["usable"] else "n/a"))
        L.append(f"| {r['recipe']} | {r['seed']} | {'yes' if r['usable'] else 'no'} | {f(a.get('F1'))} | "
                 f"{f(a.get('F2'))} | {f(a.get('S'))} | {f(r.get('kl_ratio_F1'))} | {f(ms.get('F1'), 4)} | "
                 f"{f(r.get('val_loss'), 4)} | {comp} | "
                 f"{'scored from the reloaded bfloat16 adapter' if r.get('reloaded_bf16') else ''} | "
                 f"{'; '.join(r['problems']) or ''} |")
    L += ["", "Readout mass here is the median over F1's six scored lines on its 1,800 probes; SI2's was the median over "
          "every row it scored (all its probe sets). Adapters are kept for the archive; their SHA-256 are in the metrics "
          "file. Under SIcal's rule they are never scored on anything but the three competence files."]
    L += ["", "## Exploratory diagnosis (pre-specified, not part of the verdict)", "",
          "Seed means with 90% t intervals over seeds. Paired differences pair recipes at the same seed. With three or "
          "four pairs only changes of about 0.05 (E1) or 0.07 (E2) can be shown, and E6's interval is about 0.034 wide "
          "on each side; 'not determined' is the likeliest reading of all three. Spreads, correlations, the side that "
          "moves, the file comparison and the shortfall table are descriptive only.", "",
          "| Recipe | Seeds | AUC F1 | lowest | at or above 0.90 | AUC F2 | AUC S | gap: u_low minus failures (nats) | "
          "failures' log-odds |", "|---|---|---|---|---|---|---|---|---|"]
    for rp, row in m["summary"].items():
        L.append(f"| {rp} | {len(row['seeds'])} of {row['n_planned']} | {ci(row['auc_F1'])} | {f(row['auc_F1']['min'])} | "
                 f"{row['auc_F1']['n_at_or_above_090']} | {ci(row['auc_F2'])} | {ci(row['auc_S'])} | "
                 f"{ci(row['gap_F1'], 2)} | {ci(row['failure_logodds_F1'], 2)} |")
    for key, title in (("length_RT_minus_R0", "E1, training length: twice-trained minus SI2's recipe"),
                       ("lr_RL_minus_R0", "E2, learning rate: 0.002 minus 0.001")):
        p = m[key]
        L += ["", f"**{title}** (seeds {', '.join(map(str, p['seeds'])) or 'none'}): AUC on F1 {ci(p['auc_F1'])}; "
              f"reading: {p['reading']}. On F2 {ci(p['auc_F2'])}; on S {ci(p['auc_S'])}; gap {ci(p['gap_F1'], 2)} nats; "
              f"failures' log-odds {ci(p['failure_logodds_F1'], 2)} (their 90th percentile "
              f"{ci(p['failure_logodds_q90_F1'], 2)}); u_low log-odds {ci(p['ulow_logodds_F1'], 2)}."]
    fc = m["files"]
    L += ["", f"**E4, probe files.** F2 minus F1 per run {ci(fc['F2_minus_F1'])}; SI2's file minus F1 "
          f"{ci(fc['S_minus_F1'])}. Single-file SD {f(fc['file_sd'])} against pooled between-seed SD "
          f"{f(fc['seed_sd_pooled'])} (ratio {f(fc['ratio'], 2)}): {fc['reading']}. Sampling SE of one AUC from the "
          f"probe counts alone (Hanley and McNeil): {f(fc['hanley_mcneil_se_at_mean_auc'])}; stratified bootstrap SD "
          f"of one run's F1 AUC, mean over runs: {f(fc.get('bootstrap_sd_F1_mean'))}. The files share some histories, "
          f"so both understate file-to-file variation.", "",
          "**E5, where the shortfall sits** (share of 1 - AUC on F1, mean over seeds; u_low is expected to hold most of "
          "it for any model). Shares are seed means; seed intervals for u_low and retry are listed below the table. "
          "Consistency: mean correlation over seed pairs of the failures' log-odds, probe by probe, within failure kind.",
          "", "| Recipe | u_low | from u_low probes with exact p below 0.01 (share of the total) | u_mid | u_high | retry | carried | elsewhere | "
          "failures' 90th percentile log-odds | consistency | reading |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rp, row in m["summary"].items():
        a, b = row["deficit_share_by_unsettled_F1"], row["deficit_share_by_failure_F1"]
        L.append(f"| {rp} | {f(a['u_low']['mean'], 2)} | {f(row['deficit_share_ulow_split_F1']['below_0.01']['mean'], 2)} | "
                 + " | ".join(f(a[s]["mean"], 2) for s in PC.POS[1:]) + " | " +
                 " | ".join(f(b[t]["mean"], 2) for t in PC.NEG) +
                 f" | {ci(row['failure_logodds_q90_F1'], 2)} | {f(row['failure_probe_consistency_F1'], 2)} | "
                 f"{m['shortfall'][rp]} |")
    L += [""] + [f"- {rp}: u_low share {ci(row['deficit_share_by_unsettled_F1']['u_low'], 2)}; retry share "
                 f"{ci(row['deficit_share_by_failure_F1']['retry'], 2)}; seeds without any shortfall "
                 f"{row['deficit_share_by_unsettled_F1']['u_low'].get('seeds_without_shortfall', 0)}"
                 for rp, row in m["summary"].items()]
    lk, co = m["linkage"], m["correlations"]
    par = co.get("auc_by_parity", {})
    L += ["", f"**E6, linkage to the six published AUCs of SI2's own recipe** (SI2's file; SI2's three seeds and SI2c's "
          f"level L2): R0 mean {f(lk.get('r0_mean'))} against "
          f"{f(lk.get('historical_mean'))}; difference {f(lk.get('difference'))} "
          f"({f((lk.get('ci90') or [None])[0])} to {f((lk.get('ci90') or [None, None])[1])}); {lk['reading']}.", "",
          f"**E7, correlations over runs** (n = {co.get('n')}): AUC against gap {f(co.get('auc_vs_gap'), 2)}; against "
          f"failures' log-odds {f(co.get('auc_vs_failure_logodds'), 2)}; the same seed under SI2's recipe and the "
          f"twice-trained one {f(co.get('within_seed_R0_RT'), 2)}; under SI2's recipe and the doubled learning rate "
          f"{f(co.get('within_seed_R0_RL'), 2)}. Odd seeds (prompt letter A) "
          f"{ci(par.get('odd', {}))} against even seeds (letter B) {ci(par.get('even', {}))}. All descriptive; the "
          f"AUC-gap correlation is largely mechanical.", "",
          "## What this cannot show", "",
          "- Nothing about dependence on the task line, selectivity or any intervention: no such quantity is computed.",
          "- One backbone (OLMo-2 1B), one house, one logging mixture (SI2's). Reliability at another mixture is not "
          "shown.", "- The twice-trained recipe also sees twice the episodes, and twice the episodes under the neutral U "
          "line; training length, data amount and support for the scored line are not separated.",
          "- SI2's template-code check and the existence of dependence are not certified (neither is computed here).",
          "- The diagnostic arms have three or four seeds; their intervals are wide.", ""]
    return "\n".join(L)


def report(root: Path, pdir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    m = clean(AC.analyse(root, pdir))
    chk = Path(pdir) / "probe_check.txt"
    m["probe_check"] = chk.read_text().strip() if chk.exists() else "not recorded"
    (out / "SIcal_metrics.json").write_text(json.dumps(m, indent=1))
    try:
        text = md(m)
    except Exception as e:  # noqa: BLE001  (the metrics are already written; the report says why it is short)
        text = f"# SIcal results (generated)\n\nThe report could not be formatted ({e!r}); see SIcal_metrics.json.\n"
    (out / "SIcal_report.md").write_text(text + f"\nProbe-file check at report time: {m['probe_check']}.\n")
    lines = [f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}" for n in ("SIcal_metrics.json", "SIcal_report.md")]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps({"verdict": m["verdict"]["reading"]}))
    return m


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[0] == "smoke":
        g = smoke(Path(argv[1]), Path(argv[2]))
        Path(argv[3]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[3]).write_text(json.dumps(clean(g), indent=1))
        print(json.dumps(clean(g)))
        sys.exit(0 if g["pass"] else 1)
    if argv[0] == "report":
        report(Path(argv[1]), Path(argv[2]), Path(argv[3]))
        return
    sys.exit("usage: smoke|report ...")


if __name__ == "__main__":
    main()
