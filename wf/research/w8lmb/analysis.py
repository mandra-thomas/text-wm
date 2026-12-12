"""W8LMb analysis and report (notes/research/W8LMb_design.md, sections 4 and 5).

    python -m wf.research.w8lmb.analysis --run RUN_B --ref-run RUN1 --out RUN_B/analysis --probes PROBES

W8LM's frozen analysis (wf.research.w8lm.analysis) on the rules-free run, plus:
  key secondary  the rules-free line cost minus the rules-stated line cost (W8LM run1), paired by episode specification:
                 for episode i, d_i = c_free,i - c_stated,i with c = x_without - x_with; paired t, 90% and 95% intervals,
                 two-sided alpha 0.05 (not multiplicity-corrected: one secondary), margin +-2 points;
  outcome        the pre-specified reading of the whole study (design section 5).
Writes metrics_b.json, report_b.md (with W8LM's report of the rules-free run appended) and SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wf.research.w8.sim import git_head
from wf.research.w8lm import analysis as AN
from wf.research.w8lm import loop as LP
from wf.research.w8lmb import prompts as PB

MODEL = "qwen3-8b"


def secondary_reading(t: dict) -> str:
    if t.get("n", 0) < LP.N_MIN:
        return "not computed"
    if t.get("p") is not None and t["p"] <= AN.ALPHA and t["mean"] > 0:
        return "difference: the line costs more without the stated rules"
    if t.get("p") is not None and t["p"] <= AN.ALPHA and t["mean"] < 0:
        return "difference: the line costs less without the stated rules"
    lo, hi = t["ci90"]
    if -AN.MARGIN <= lo and hi <= AN.MARGIN:
        return "no difference"
    return "not determined"


def outcome(competent: bool, primary: str, secondary: str) -> str:
    """Design section 5, fixed before data."""
    if not competent:
        return "not competent: without stated rules Qwen3-8B is not a competent world model here"
    if primary.startswith("cost"):
        if secondary.startswith("difference: the line costs more"):
            return "cost appears without the rules: the stated rules were protective"
        return "cost appears without the rules, but its difference from the rules-stated cost is " + secondary
    if primary == "no difference":
        return "no cost without the rules either: Qwen's zero line cost was not due to the stated rules"
    if primary.startswith("benefit"):
        return "benefit: without the rules the task line helps Qwen's planner"
    if primary == "not computed":
        return "not computed"
    return "not determined"


def key_secondary(run_b: Path, ref: Path, gate_b: dict, gate_ref: dict) -> dict:
    try:
        bw, bwo = LP.paired_records(run_b / "main" / MODEL, "cal", gate_b.get("commit"))
        aw, awo = LP.paired_records(ref / "main" / MODEL, "cal", gate_ref.get("commit"))
    except ValueError as e:
        return {"error": repr(e)}
    a = {w["spec"]: wo["xsuccess"] - w["xsuccess"] for w, wo in zip(aw, awo)}
    rows = [(w["spec"], wo["xsuccess"] - w["xsuccess"]) for w, wo in zip(bw, bwo) if w["spec"] in a]
    t = AN.paired_test([cb - a[s] for s, cb in rows])
    return {"n_free": len(bw), "n_stated": len(aw), "n_paired": len(rows), "test": t, "reading": secondary_reading(t)}


def analyse(run_b: Path, ref: Path, probes: str | None) -> dict:
    gate_b = LP.read_json(run_b / "gate.json") or {}
    gate_ref = LP.read_json(ref / "gate.json") or {}
    M = AN.analyse(run_b, probes)
    comp = (M["models"][MODEL].get("competence") or {}).get("competent") is True
    run = MODEL in (gate_b.get("run_models") or []) and gate_b.get("pass") is True
    prim = M["primary"]["per_model"].get(MODEL, {}).get("reading", "not computed")
    sec = key_secondary(run_b, ref, gate_b, gate_ref) if run else {"reading": "not computed"}
    if not comp:
        out = outcome(False, prim, "not computed")
    elif not run:
        out = "not run: competent, but the gate did not pass (an infrastructure criterion; see gate.json)"
    else:
        out = outcome(True, prim, sec.get("reading", "not computed"))
    return {"commit": git_head(), "prompt_diff": PB.prompt_diff(), "system_rules_free": PB.SYSTEM_RULES_FREE,
            "w8lm_analysis": M, "competent": comp, "gate_pass": gate_b.get("pass"), "primary_reading": prim,
            "key_secondary": sec, "outcome": out,
            "reference_run": str(ref), "reference_gate_commit": gate_ref.get("commit"),
            "label": "post hoc, exploratory: one model (Qwen3-8B), one format (X2's, thinking off, empty think block)"}


def report(B: dict) -> str:
    M = B["w8lm_analysis"]
    q = M["models"][MODEL]
    w = ["# W8LMb automatic report: Qwen3-8B as the planner's world model without the stated rules\n",
         f"Analysis commit `{B['commit']}`. Label: **{B['label']}**. Design: `notes/research/W8LMb_design.md`. "
         f"Reference (rules stated): W8LM `{B['reference_run']}`, gate commit `{B['reference_gate_commit']}`.\n",
         f"## Outcome (pre-specified)\n\n**{B['outcome']}.**\n",
         "## The only change from W8LM: the system message\n",
         "```diff\n" + B["prompt_diff"] + "\n```\n",
         "## Competence without the stated rules\n"]
    c = q.get("competence") or {}
    d = c.get("discrimination") or {}
    w.append(f"Settled-failure AUC {AN.num(d.get('auc_settled'))}, ranking AUC {AN.num(d.get('auc_ranking'))}, median "
             f"answer mass {AN.num(c.get('median_mass'))}, calibration map fitted: {(c.get('calibration') or {}).get('ok')}; "
             f"competent: {B['competent']} (thresholds as in W8LM: both AUCs at least 0.75, mass at least 0.5).\n")
    if B["competent"] and "test" in (q.get("cal") or {}):
        t = q["cal"]["test"]
        p = M["primary"]["per_model"][MODEL]
        w.append("## Primary: the rules-free line cost\n")
        w.append(f"{t['n']} paired episodes: line cost {AN.pts(t['mean'])} points (95% interval {AN.ci(t.get('ci95'))}; "
                 f"90% interval {AN.ci(t.get('ci90'))}; p = {AN.num(t.get('p'), 4)}). Reading: **{p['reading']}**. "
                 f"Route: {p['route']}. Mediation (requirement 4): {p['mediation']}.\n")
        s = B["key_secondary"]
        if "test" in s:
            st = s["test"]
            w.append("## Key secondary: rules-free minus rules-stated line cost, paired by episode\n")
            w.append(f"{s['n_paired']} episodes in both runs: {AN.pts(st['mean'])} points (95% interval {AN.ci(st.get('ci95'))}; "
                     f"90% interval {AN.ci(st.get('ci90'))}; p = {AN.num(st.get('p'), 4)}). Reading: **{s['reading']}**.\n")
        else:
            w.append(f"## Key secondary\n\nNot computed: {s.get('error') or s.get('reading')}.\n")
    w.append("## W8LM's full automatic report on the rules-free run\n")
    w.append(AN.report(M).replace("# W8LM automatic report", "### W8LM automatic report (rules-free run)", 1))
    return "\n".join(w)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probes", default=None)
    a = ap.parse_args(argv)
    PB.apply()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B = analyse(Path(a.run), Path(a.ref_run), a.probes)
    LP.write_json(out / "metrics_b.json", B)
    (out / "report_b.md").write_text(report(B))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n"
                                            for f in ("metrics_b.json", "report_b.md")))
    print(B["outcome"], flush=True)


if __name__ == "__main__":
    main()
