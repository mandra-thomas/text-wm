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
REF_GATE_COMMIT = "af039407e5b7e0021896b7d673dc5359628d75f9"      # W8LM run1, tag research-W8LM-design-frozen-...-r1
SHIFT_RATIO_MIN = 0.5      # "comparable" probe-level shift: rules-free at least half the rules-stated (design 5)


def prompt_sha(system: str) -> str:
    from wf.research.w8lm import prompts as PR
    return hashlib.sha256((system + "\n" + PR.question()).encode()).hexdigest()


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


def failed_criteria(comp: dict) -> list:
    return [k for k, v in (comp.get("criteria") or {}).items() if not v]


def outcome(st: dict) -> str:
    """Design section 5, fixed before data. st: competence (dict or None), gate_pass, run (the model is in the gate's
    run list), test (the primary test, possibly empty), primary (its reading), secondary (the key secondary's reading),
    shift_free and shift_stated (calibrated log-odds shift with the line on live probes)."""
    comp = st.get("competence")
    if comp is None or "competent" not in comp:
        return "not run: the smoke did not reach the competence judgement (infrastructure; see ERROR.json)"
    if comp["competent"] is not True:
        bad = failed_criteria(comp)
        if bad == ["format"]:
            return (f"not competent by the answer-format criterion only (median p(Yes)+p(No) "
                    f"{comp.get('median_mass', float('nan')):.2f} < 0.5): a readout failure without the stated rules, "
                    f"not evidence about world modelling")
        return f"not competent: without stated rules Qwen3-8B is not a competent world model here (failed: {', '.join(bad)})"
    if not st.get("gate_pass") or not st.get("run"):
        return "not run: competent, but the gate did not pass (infrastructure; see gate.json)"
    t, prim, sec = st.get("test") or {}, st.get("primary", "not computed"), st.get("secondary", "not computed")
    if not t.get("n"):
        return "not run: the main stage produced no primary blocks (infrastructure)"
    if prim.startswith("cost"):
        lo, hi = t["ci90"]
        if hi <= AN.MARGIN:
            return (f"a cost smaller than the 2-point margin appears without the rules ({100 * t['mean']:+.1f} points; "
                    f"key secondary: {sec})")
        if sec.startswith("difference: the line costs more"):
            return ("cost appears without the rules: the rules statement (its content, or its length and position) "
                    "was protective")
        if sec.startswith("difference: the line costs less"):
            return "cost appears without the rules, yet the paired comparison says it is smaller than with them: contradictory, see both runs"
        return f"cost appears without the rules, but its difference from the rules-stated cost is {sec}"
    if prim == "no difference":
        f, s0 = st.get("shift_free"), st.get("shift_stated")
        if f is None or s0 is None:
            return ("no cost without the rules either; the probe-level comparison is unavailable, so whether the "
                    "rules were protective is not tested")
        if f >= SHIFT_RATIO_MIN * s0:
            return ("no cost without the rules either: Qwen's zero line cost was not due to the stated rules "
                    f"(the line still moves the rules-free model: {f:.2f} against {s0:.2f} log-odds on live probes)")
        return (f"no cost, but the task line moves the rules-free model less on the planner's scale ({f:.2f} against "
                f"{s0:.2f} log-odds on live probes): protection not tested")
    if prim.startswith("benefit"):
        return "benefit: without the rules the task line helps Qwen's planner"
    if prim == "not computed":
        return "not computed (fewer than 300 paired episodes)"
    return "not determined"


def key_secondary(run_b: Path, ref: Path, gate_b: dict, gate_ref: dict) -> dict:
    if gate_ref.get("pass") is not True or gate_ref.get("commit") != REF_GATE_COMMIT:
        return {"reading": "not computed", "error": "the reference run's gate is not W8LM run1's passing gate at r1"}
    try:
        bw, bwo = LP.paired_records(run_b / "main" / MODEL, "cal", gate_b.get("commit"))
        aw, awo = LP.paired_records(ref / "main" / MODEL, "cal", REF_GATE_COMMIT)
    except ValueError as e:
        return {"reading": "not computed", "error": repr(e)}
    a = {w["spec"]: wo["xsuccess"] - w["xsuccess"] for w, wo in zip(aw, awo)}
    rows = [(w["spec"], wo["xsuccess"] - w["xsuccess"]) for w, wo in zip(bw, bwo) if w["spec"] in a]
    t = AN.paired_test([cb - a[s] for s, cb in rows])
    return {"n_free": len(bw), "n_stated": len(aw), "n_paired": len(rows), "test": t, "reading": secondary_reading(t)}


def checks(run_b: Path, ref: Path) -> dict:
    """End-to-end checks that the only difference is the system message (review W8LMb, finding 5)."""
    from wf.research.w8lmb import prompts as PB

    def shas(d):
        return sorted({(LP.read_json(p) or {}).get("prompt_sha256") for p in d.glob("job_meta_*.json")})

    def fsha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    free, stated = prompt_sha(PB.SYSTEM_RULES_FREE), prompt_sha(PB.RULES_STATED)
    c = {"rules_free_sha": free, "rules_stated_sha": stated,
         "run_b_smoke": shas(run_b / "smoke"), "run_b_main": shas(run_b / "main"),
         "ref_smoke": shas(ref / "smoke"), "ref_main": shas(ref / "main"),
         "oracle_run_b": fsha(run_b / "prep" / "oracle.jsonl"), "oracle_ref": fsha(ref / "prep" / "oracle.jsonl")}
    c["prompts_ok"] = (c["run_b_smoke"] == [free] and c["run_b_main"] in ([free], [])
                       and c["ref_smoke"] == [stated] and c["ref_main"] == [stated])
    c["oracle_ok"] = c["oracle_run_b"] is not None and c["oracle_run_b"] == c["oracle_ref"]
    return c


def live_shift(M: dict) -> float | None:
    return ((M.get("models", {}).get(MODEL, {}).get("probe_line_effect") or {}).get("live") or {}).get("calibrated_shift")


def analyse(run_b: Path, ref: Path, probes: str | None) -> dict:
    gate_b = LP.read_json(run_b / "gate.json") or {}
    gate_ref = LP.read_json(ref / "gate.json") or {}
    M = AN.analyse(run_b, probes)
    M_ref = LP.read_json(ref / "analysis" / "metrics.json") or {}
    comp = LP.read_json(run_b / "smoke" / MODEL / "competence.json")
    run = MODEL in (gate_b.get("run_models") or []) and gate_b.get("pass") is True
    pm = M["primary"]["per_model"].get(MODEL, {})
    prim = pm.get("reading", "not computed")
    sec = key_secondary(run_b, ref, gate_b, gate_ref) if run else {"reading": "not computed"}
    st = {"competence": comp, "gate_pass": gate_b.get("pass"), "run": run, "test": pm.get("test") or {},
          "primary": prim, "secondary": sec.get("reading", "not computed"),
          "shift_free": live_shift(M), "shift_stated": live_shift(M_ref)}
    return {"commit": git_head(), "prompt_diff": PB.prompt_diff(), "system_rules_free": PB.SYSTEM_RULES_FREE,
            "w8lm_analysis": M, "competent": (comp or {}).get("competent"), "gate_pass": gate_b.get("pass"),
            "primary_reading": prim, "key_secondary": sec, "outcome": outcome(st), "outcome_inputs": {
                k: v for k, v in st.items() if k not in ("competence", "test")},
            "probe_effect_stated": ((M_ref.get("models") or {}).get(MODEL) or {}).get("probe_line_effect"),
            "checks": checks(run_b, ref), "reference_run": str(ref), "reference_gate_commit": gate_ref.get("commit"),
            "smoke_error": (LP.read_json(run_b / "smoke" / MODEL / "ERROR.json") or {}).get("error"),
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
    ck = B["checks"]
    w.insert(4, f"Checks: prompt hashes as expected in both runs: {ck['prompts_ok']}; the same oracle records as W8LM: "
                f"{ck['oracle_ok']}.\n")
    if B.get("smoke_error"):
        w.append(f"Smoke error: {B['smoke_error']}\n")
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
            w.append(f"{s['n_paired']} episodes in both runs ({s['n_free']} rules-free, {s['n_stated']} rules-stated): {AN.pts(st['mean'])} points (95% interval {AN.ci(st.get('ci95'))}; "
                     f"90% interval {AN.ci(st.get('ci90'))}; p = {AN.num(st.get('p'), 4)}). Reading: **{s['reading']}**.\n")
        else:
            w.append(f"## Key secondary\n\nNot computed: {s.get('error') or s.get('reading')}.\n")
    pe, pe0 = (q.get("probe_line_effect") or {}), (B.get("probe_effect_stated") or {})
    rows = []
    for k in ("live", "settled"):
        for name, src in (("rules free", pe), ("rules stated (W8LM)", pe0)):
            v = src.get(k) or {}
            rows.append([k, name, v.get("n", "n/a"), AN.num(v.get("nats")), AN.num(v.get("d_z")),
                         AN.num(v.get("calibrated_shift")), AN.num(v.get("legitimate_shift")), AN.num(v.get("excess_shift"))])
    w.append("## Probe-level line effect, both prompts side by side\n")
    w.append(AN.table(["Probes", "Prompt", "n", "Nats", "d_z", "Calibrated shift", "Legitimate shift", "Excess"], rows))
    w.append("\nShifts on the planner's log-odds scale. \"Legitimate\" means justified by the true generator; the "
             "rules-free prompt does not state it.\n")
    w.append("## W8LM's full automatic report on the rules-free run\n")
    w.append(AN.report(M).replace("# W8LM automatic report", "### W8LM automatic report (rules-free run)", 1)
             .replace("in a chat prompt that states the house's rules", "in a chat prompt WITHOUT the house's rules (W8LMb)"))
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
