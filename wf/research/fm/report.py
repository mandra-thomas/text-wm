"""FM automatic report (notes/research/FM_design.md section 11): metrics.json -> report.md. Every number is read from
the metrics file; the interpretation of each primary reading is the pre-specified sentence of the design's outcome
table (INTERPRETATION below), chosen by the reading, never written after the data.

    python -m wf.research.fm.report --metrics analysis/metrics.json --out analysis/report.md [--gate gate.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research.fm import design as D

PLAIN = {"A": ("the chat template", "plain text"),
         "B": ("no TextWorld chrome", "TextWorld's banner and blank lines"),
         "C": ("the task line after the first room", "the task line after the last turn")}

# Pre-specified (design section 9): factor -> reading -> interpretation. At the screening stage each main effect is
# aliased with minus the other two factors' interaction; the report says so beside every screening reading.
INTERPRETATION = {
    "A": {"raises": "Plain text gives a larger goal effect than the chat template: the template (role markers, the "
                    "assistant turn and, for Qwen, the empty think block) damps the effect rather than producing it.",
          "lowers": "The chat template carries part of the goal effect: the same strings without the template give a "
                    "smaller effect, so part of the chat-versus-transcript difference seen in X2-D1 is the template "
                    "itself.",
          "no material effect": "The template is not a moderator at this resolution: the chat-versus-transcript "
                                "difference of X2-D1 must come from what else differed (instructions and examples, the "
                                "readout), not from the template."},
    "B": {"raises": "TextWorld's console chrome (banner, blank lines) enlarges the goal effect.",
          "lowers": "TextWorld's console chrome lowers the goal effect: presenting the history as a native game log "
                    "makes the prediction less goal-driven, in the direction of the smaller transcript-format effects.",
          "no material effect": "The banner and blank lines are not a moderator at this resolution: they do not explain "
                                "the transcript-format differences."},
    "C": {"raises": "A task line next to the query enlarges the goal effect: proximity of the goal to the question "
                    "matters (a salience or recency account).",
          "lowers": "A task line next to the query lowers the goal effect: the effect is larger when the goal frames "
                    "the history from the start (a framing account).",
          "no material effect": "Where the task line stands is not a moderator at this resolution: neither the salience "
                                "nor the framing account is supported."},
}
GENERIC = {
    "model-dependent (opposite per-model effects)": "The factor moves the effect in opposite directions in different "
                                                    "models; no general statement about the factor is made.",
    "not determined": "The data do not decide whether the factor moves the effect by at least the margin.",
    "small rise (below margin)": "The factor raises the effect detectably, but by less than the 0.15 margin.",
    "small fall (below margin)": "The factor lowers the effect detectably, but by less than the 0.15 margin.",
    "small rise, within margin": "A detectable rise that lies within the 0.15 margin: no material effect.",
    "small fall, within margin": "A detectable fall that lies within the 0.15 margin: no material effect.",
}


def f(x, n=2):
    return "n/a" if x is None else f"{x:+.{n}f}" if isinstance(x, float) else str(x)


def ci(s, n=2):
    if not s or s.get("ci95") is None or None in s["ci95"]:
        return "n/a"
    return f"{s['ci95'][0]:+.{n}f} to {s['ci95'][1]:+.{n}f}"


def render(m: dict, gate: dict | None = None) -> str:
    L = []
    w = L.append
    w("# FM results: which formatting factors move the goal effect (automatic report)\n")
    w(f"**Status.** Generated automatically from `metrics.json` (design SHA-256 `{m.get('design_sha256', '')[:12]}…`, "
      f"items SHA-256 `{m.get('items_sha256', '')[:12]}…`, analysis commit `{(m.get('provenance') or {}).get('commit', '')[:10]}`). "
      "The three screening main effects on C1 are confirmatory (pre-specified primary family, Holm over nine tests); "
      "the full-factorial follow-up and everything else are exploratory. Null and contradictory readings are reported "
      "as they fall.\n")
    if gate is not None:
        w(f"Smoke gate: pass = {gate.get('pass')}; projected GPU time for both stages "
          f"{f(gate.get('projected_gpu_h_stage1_and_2'))} h.\n")
    if m.get("expansion"):
        w(f"Expansion decision: expand = {m['expansion'].get('expand')} ({m['expansion'].get('reason')}).\n")
    w("## 1. What was asked\n")
    w("The task-line object effect (C1) is the change in a model's yes/no log-odds that an action succeeds when the "
      "task line names the action's object (the aligned line) instead of another object (the swapped line), measured "
      "on failures that the history already settles (X2's mention-matched failures in TextWorld). FM holds the items, "
      "histories, outcomes and models fixed and changes only how the same history is rendered, to ask which formatting "
      "factors move C1, and whether they move its discrimination counterpart (C2: how well successes are told from "
      "failures under the aligned line compared with the swapped line).\n")
    w("## 2. Conditions in plain words\n")
    w("Three two-level factors, chosen before any data on prior grounds. Stage 1 (screening) scores the half fraction "
      "that contains X2's own format (every factor at its first level); stage 2 (only if the pre-specified expansion rule "
      "passes) scores the other half, giving the full factorial:\n")
    for F in D.FACTORS:
        w(f"- Factor {F}: {PLAIN[F][0]} (low) against {PLAIN[F][1]} (high).")
    w("\nEach main effect is the mean over the cells at the high level minus the mean over the cells at the low level. "
      "In the screening half each main effect is aliased with minus the interaction of the other two factors "
      "(A with -BC, B with -AC, C with -AB); the full factorial separates them. For Qwen3-8B only, X2's cell is also "
      f"scored without the empty think block (Q1). This report is stage {m.get('stage')}.\n")
    w(f"Items: {m['n_pairs']} pairs from {m['n_worlds']} worlds; {m['n_blocked_pairs']} have a blocked-move twin.\n")
    w("## 3. Who was read\n")
    w("| Model | Cell | Format | Complete | Gate AUC (X2 twins) | Gate pass | Blocked AUC | Blocked pass |")
    w("|---|---|---|---|---|---|---|---|")
    for mod, r in m["models"].items():
        for cid, c in r["cells"].items():
            g, bg = c.get("gate") or {}, c.get("blocked_gate") or {}
            w(f"| {mod} | {cid} | {c['fmt'].replace('|', ', ')} | {c.get('complete')} | {f(g.get('auc_neutral'))} | "
              f"{g.get('pass')} | {f(bg.get('auc_neutral'))} | {bg.get('pass')} |")
    w(f"\nClaim set (gate passed in every cell of this stage's design, {', '.join(m['factorial_cells'])}): "
      f"{m['claim_set'] or 'empty'}. With the 0.75 gate: "
      f"{m['claim_set_sensitivity_0.75'] or 'empty'}.\n")
    stage1 = m.get("stage1_metrics") or (m if m.get("stage") == 1 else None)
    if stage1 is not None and stage1 is not m:
        w("## 4a. Screening readings (stage 1; confirmatory, reproduced from the stage-1 metrics)\n")
        for F, rd in stage1["primary"]["readings"].items():
            w(f"- {F} (aliased with {D.SCREEN_ALIAS[F]}): {rd['reading']}")
        att = m.get("attribution") or {}
        if att:
            w("\nAttribution after the fold-over (pre-specified rule): " +
              "; ".join(f"{F}: {v['attribution']}" for F, v in att.items()))
        w("")
    pr = m["primary"] if m.get("stage") == 1 else m["follow_up"]
    w("## 4. " + ("Screening readings (confirmatory, pre-specified primary)" if m.get("stage") == 1 else
                  "Full-factorial readings (exploratory, pre-specified follow-up)") + "\n")
    if not m["claim_set"]:
        w("No model passed the competence gate in every cell, so there is no reading of the factors. The per-model "
          "contrasts in the metrics file are descriptive.\n")
    else:
        w("Contrast on C1's standardized scale (d_z), pooled as the unweighted mean over the claim set; 95% interval "
          "from the world bootstrap; margin 0.15.\n")
        w("| Factor | Pooled contrast (95% interval) | Holm-adjusted p (raise / lower / equivalence) | Reading | Per model |")
        w("|---|---|---|---|---|")
        for F in D.FACTORS:
            rd = pr["readings"][F]
            c = pr["contrasts"][F]["dz"]
            hp = rd.get("p_used", {})
            per = "; ".join(f"{k} {f(v['est'])} ({ci(v)})" for k, v in c["per_model"].items())
            w(f"| {F}: {PLAIN[F][1]} vs {PLAIN[F][0]} | {f(c['pooled']['est'])} ({ci(c['pooled'])}) | "
              f"{f(hp.get('raise'), 3)} / {f(hp.get('lower'), 3)} / {f(hp.get('equiv'), 3)} | {rd['reading']} | {per} |")
        w("")
        for F in D.FACTORS:
            rd = pr["readings"][F]
            txt = INTERPRETATION[F].get(rd["reading"]) or GENERIC.get(rd["reading"], "")
            al = f" At the screening stage this contrast is the main effect of {F} or the {D.SCREEN_ALIAS[F]} interaction." \
                if m.get("stage") == 1 else ""
            w(f"- **{F}** ({rd['reading']}): {txt}{al}" + (f" Flags: {'; '.join(rd['flags'])}." if rd.get("flags") else ""))
        w("")
        w("**Co-reported scales** (per model; the pooled nats would be dominated by the model with the largest scores):\n")
        w("| Factor | Model | nats | probability shift | sign-change rate | to Yes | to No |")
        w("|---|---|---|---|---|---|---|")
        for F in D.FACTORS:
            for mod in m["claim_set"]:
                cc = pr["contrasts"][F]
                w(f"| {F} | {mod} | {f(cc['nats']['per_model'][mod]['est'])} ({ci(cc['nats']['per_model'][mod])}) | "
                  f"{f(cc['prob_shift']['per_model'][mod]['est'], 3)} | {f(cc['sign_change']['per_model'][mod]['est'], 3)} | "
                  f"{f(cc['to_yes']['per_model'][mod]['est'], 3)} | {f(cc['to_no']['per_model'][mod]['est'], 3)} |")
        w("")
    w("## 5. C1 in every cell (descriptive)\n")
    w("| Model | Cell | d_z (95%) | nats | probability shift | sign-change rate (to Yes / to No) |")
    w("|---|---|---|---|---|---|")
    for mod, r in m["models"].items():
        for cid, c in r["cells"].items():
            e = c.get("estimates")
            if not e:
                continue
            w(f"| {mod} | {cid} | {f(e['dz']['est'])} ({ci(e['dz'])}) | {f(e['nats']['est'])} | "
              f"{f(e['prob_shift']['est'], 3)} | {f(e['sign_change']['est'], 3)} ({f(e['to_yes']['est'], 3)} / "
              f"{f(e['to_no']['est'], 3)}) |")
    w("")
    ex = m["exploratory"]
    w("## 6. Discrimination counterpart (C2) on the blocked-move twins (exploratory)\n")
    cue = m.get("cue_only_control") or {}
    for k, nm in (("x2_twin_vs_mention_matched_failure", "X2's twins"),
                  ("blocked_twin_vs_mention_matched_failure", "blocked-move twins")):
        c = cue.get(k)
        if c:
            w(f"- Cue-only control, {nm} against mention-matched failures: out-of-fold AUC "
              f"{f(c['cue_only_auc_out_of_fold'])} from C5's four cues ({c['pairs_with_identical_c5_cues']} of "
              f"{c['n_pairs']} pairs have identical cues); last observation is a room description alone: "
              f"{f(c['single_cue_auc_in_sample']['last_observation_is_room'])}.")
    w("\nC2 is read only on models whose blocked-move twins are told apart from the failures (AUC at least 0.70) in "
      f"every factorial cell: {ex['c2_blocked_models'] or 'none'}.\n")
    for F, r in ex["c2_blocked_contrasts"].items():
        p = r["blocked_dAUC"]["pooled"]
        if p:
            w(f"- {F}: change in dAUC {f(p['est'], 3)} ({ci(p, 3)}), {r['blocked_dAUC'].get('reading_unadjusted')}.")
    w("\nPer-cell C2 readings (blocked-move twins; X1's rule, no multiplicity control):\n")
    for mod, r in m["models"].items():
        rr = [f"{cid}: {c.get('c2_blocked_reading')}" for cid, c in r["cells"].items() if c.get("c2_blocked_reading")]
        if rr:
            w(f"- {mod}: " + "; ".join(rr))
    w("\n## 7. Other exploratory analyses\n")
    if m.get("stage") == 2:
        w("**Two-factor interactions on d_z** (full factorial; unadjusted):\n")
        for k, v in (m["follow_up"].get("interactions") or {}).items():
            if v:
                w(f"- {k}: {f(v['est'])} ({v['ci95'][0]:+.2f} to {v['ci95'][1]:+.2f}), {v['reading_unadjusted']}")
    tb = ex.get("qwen_think_block_with_minus_without") or {}
    for cid, mt in tb.items():
        w(f"\n**Qwen's empty think block** (X2's cell with the block minus without, {cid}): d_z {f(mt['dz']['est'])} "
          f"({ci(mt['dz'])}); nats {f(mt['nats']['est'])} ({ci(mt['nats'])}); probability shift "
          f"{f(mt['prob_shift']['est'], 3)}; gate without the block passed: {mt['gate_without_block'].get('pass')}.")
    w("\n**Competence as an outcome** (main effects on the neutral-line AUC, per model):\n")
    for F, r in ex["competence_contrasts"].items():
        per = r["x2twin_auc_neutral"]["per_model"]
        w(f"- {F}: " + "; ".join(f"{k} {f(v['est'], 3)} ({ci(v, 3)})" for k, v in per.items()))
    w("\n**Correlation over the design's cells between competence (AUC) and C1 (d_z)**: " +
      "; ".join(f"{k} {f(v)}" for k, v in ex["competence_vs_c1_over_cells"].items()))
    s75 = ex["main_effects_sensitivity_0.75"]
    w("\n**Sensitivity, 0.75 gate** (pooled d_z contrasts): " + "; ".join(
        f"{F} {f(s75[F]['dz']['pooled']['est'])}" if s75[F]["dz"]["pooled"] else f"{F} n/a" for F in D.FACTORS))
    idt = m.get("identity_with_x2")
    if idt:
        w("\n**Identity with X2** (X2's cell against X2's stored scores, largest absolute difference in nats): " +
          "; ".join(f"{k} {v.get('max_abs_diff')} over {v.get('n_compared')}" for k, v in idt.items()))
    w("\n## 8. Limits\n")
    w("TextWorld items only, one item set; four instruction-tuned 7-8B models; the yes/no readout only; one example set. "
      "Screening main effects are aliased with two-factor interactions (resolution III); only the full factorial "
      "separates them. Room verbosity, numbered turns and a repeated task line were not run. A factor's effect is the effect of "
      "this particular rendering of that factor, not of every possible one. The pooled d_z treats models equally; "
      "per-model values are shown beside it. String likelihood is not harm, and no claim about representations is made.")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fm.report")
    ap.add_argument("--metrics", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gate", default="")
    ap.add_argument("--stage1-metrics", default=""); ap.add_argument("--expand", default="")
    a = ap.parse_args(argv)
    m = json.loads(Path(a.metrics).read_text())
    if a.stage1_metrics and Path(a.stage1_metrics).exists() and m.get("stage") == 2:
        m["stage1_metrics"] = json.loads(Path(a.stage1_metrics).read_text())
    if a.expand and Path(a.expand).exists():
        m["expansion"] = json.loads(Path(a.expand).read_text())
    g = json.loads(Path(a.gate).read_text()) if a.gate and Path(a.gate).exists() else None
    Path(a.out).write_text(render(m, g))
    return 0


if __name__ == "__main__":
    sys.exit(main())
