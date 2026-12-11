"""FM automatic report (notes/research/FM_design.md section 11): metrics.json -> report.md. Every number is read from
the metrics file; the interpretation of each primary reading is the pre-specified sentence of the design's outcome
table (section 7; INTERPRETATION and GENERIC below), chosen by the reading, never written after the data.

    python -m wf.research.fm.report --metrics analysis/metrics_stageN.json --out analysis/report.md [--gate gate.json]
        [--expand expand.json] [--stage1-metrics metrics_stage1.json]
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

INTERPRETATION = {
    "A": {"raises": "The effect is larger in plain text than under the chat template, on these items, with this yes/no "
                    "question, instruction and examples. For Qwen the chat template includes the empty think block; the "
                    "block-free sensitivity is in section 7.",
          "lowers": "The effect is smaller in plain text than under the chat template, on these items, with this yes/no "
                    "question, instruction and examples. That is the direction of X2-D1's chat-against-transcript "
                    "difference, which also changed the readout, instruction and examples, so this does not show that "
                    "the template explains it. For Qwen see also the block-free sensitivity in section 7.",
          "no material effect": "No difference beyond the margin between plain text and the chat template, with this "
                                "readout, instruction and examples. This does not say what does explain X2-D1's "
                                "difference."},
    "B": {"raises": "The effect is larger with TextWorld's banner and blank lines. Blank lines also set the task line "
                    "apart as its own paragraph, so greater salience of the task line is one explanation.",
          "lowers": "The effect is smaller with TextWorld's banner and blank lines, the direction the native-game-log "
                    "account predicts.",
          "no material effect": "No difference beyond the margin with TextWorld's banner and blank lines."},
    "C": {"raises": "The effect is larger with the task line next to the question. Consistent with salience or recency "
                    "of the goal, and also with weaker evidence (the line separates the last observation from the "
                    "action); FM does not separate the two.",
          "lowers": "The effect is smaller with the task line next to the question. Consistent with the goal framing "
                    "the history from the start, and also with copying from the examples (in which the task line "
                    "always stands next to the action, and two of three end in failure); FM does not separate the "
                    "two, except through Qwen's example-free pair in section 7.",
          "no material effect": "No difference beyond the margin between the two task-line positions."},
}
GENERIC = {
    "model-dependent (opposite per-model effects)": "The factor moves the effect in opposite directions in different "
                                                    "models; no general statement about the factor is made.",
    "not determined": "The data decide neither a difference nor its absence within the margin.",
    "rise, size not determined": "The effect rises, but the rise is not shown to reach the 0.15 margin or to stay below it.",
    "fall, size not determined": "The effect falls, but the fall is not shown to reach the 0.15 margin or to stay below it.",
    "rise within margin": "A detectable rise that stays within the 0.15 margin: not a material change.",
    "fall within margin": "A detectable fall that stays within the 0.15 margin: not a material change.",
}


def f(x, n=2):
    return "n/a" if x is None else f"{x:+.{n}f}" if isinstance(x, float) else str(x)


def u(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def ci(s, n=2):
    if not s or s.get("ci95") is None or None in s["ci95"]:
        return "n/a"
    return f"{s['ci95'][0]:+.{n}f} to {s['ci95'][1]:+.{n}f}"


def est(s, n=2):
    return f"{f(s['est'], n)} ({ci(s, n)})" if s else "n/a"


def render(m: dict, gate: dict | None = None) -> str:
    L = []
    w = L.append
    stage = m["stage"]
    w("# FM results: which formatting factors move the goal effect (automatic report)\n")
    w(f"**Status.** Stage {stage}. Generated automatically (design SHA-256 `{m.get('design_sha256', '')[:12]}…`, items "
      f"SHA-256 `{m.get('items_sha256', '')[:12]}…`, analysis commit `{(m.get('provenance') or {}).get('commit', '')[:10]}`). "
      "The three screening main effects on C1 are confirmatory (pre-specified primary family, Holm over six tests); the "
      "full-factorial follow-up and everything else are exploratory. Null and contradictory readings are reported as "
      "they fall.\n")
    if gate is not None:
        w(f"Smoke gate: pass = {gate.get('pass')}; projected GPU time of the later jobs "
          f"{u(gate.get('projected_gpu_h_stage1_and_2'), 2)} h.\n")
    if m.get("expansion"):
        w(f"Expansion decision: expand = {m['expansion'].get('expand')}, mode = {m['expansion'].get('mode')} "
          f"({m['expansion'].get('reason')}).\n")
    w("## 1. What was asked\n")
    w("The task-line object effect (C1) is the change in a model's yes/no log-odds that an action succeeds when the "
      "task line names the action's object (the aligned line) instead of another object (the swapped line), measured "
      "on failures that the history already settles (X2's mention-matched failures in TextWorld). FM holds the items, "
      "histories, outcomes and models fixed and changes only how the same history is rendered, to ask which formatting "
      "factors move C1, and whether they move its discrimination counterpart (C2: how well successes are told from "
      "failures under the aligned line compared with the swapped line).\n")
    w("## 2. Conditions in plain words\n")
    w("Three two-level factors, chosen before any data on prior grounds. Stage 1 (screening) scores the half fraction "
      "that contains X2's own format (every factor at its low level); stage 2 (only if the pre-specified expansion rule "
      "passes, on the two models that can enter the reading) scores the other half.\n")
    for F in D.FACTORS:
        w(f"- Factor {F}: {PLAIN[F][0]} (low) against {PLAIN[F][1]} (high).")
    w("\nEach main effect is the mean over the cells at the high level minus the mean over the cells at the low level. "
      "In the screening half each main effect is aliased with minus the interaction of the other two factors "
      "(A with -BC, B with -AC, C with -AB); the full factorial separates them. Cells S1 to S4 are the screening half "
      "(S1 is X2's format), F1 to F4 the fold-over half. Qwen3-8B only: Q1 and Q4 are S1 and S4 without the empty think "
      "block; Z1 and Z2 are X2's chat format without examples, task line first and last; Z3 is S1 with the task line last.\n")
    w(f"Items: {m['n_pairs']} pairs from {m['n_worlds']} worlds; {m['n_blocked_pairs']} have a blocked-move twin, "
      f"{m['n_c2_pairs']} of them in C2's population.\n")
    w("## 3. Who was read\n")
    w("The gate certifies that a model separates X2's success twins from the failures in that format under the neutral "
      "line; surface cues alone also do so (section 6), so it is not evidence of state tracking.\n")
    w("| Model | Cell | Format | Gate AUC | Yes on failures / twins | Median answer mass | Gate | Blocked-twin AUC | Blocked gate |")
    w("|---|---|---|---|---|---|---|---|---|")
    for mod, r in m["models"].items():
        for cid, c in r["cells"].items():
            g, bg = c.get("gate") or {}, c.get("blocked_gate") or {}
            if not c.get("complete"):
                w(f"| {mod} | {cid} | {c['fmt'].replace('|', ', ')} | incomplete | | | | | |")
                continue
            mass = min(g["median_mass"].values()) if g.get("median_mass") else None
            w(f"| {mod} | {cid} | {c['fmt'].replace('|', ', ')} | {u(g.get('auc_neutral'))} | "
              f"{u(g.get('yes_on_failures'))} / {u(g.get('yes_on_twins'))} | {u(mass)} | "
              f"{'pass' if g.get('pass') else 'fail: ' + ', '.join(g.get('failed_criteria') or [])} | "
              f"{u(bg.get('auc_neutral'))} | {'pass' if bg.get('pass') else 'fail'} |")
    w(f"\nClaim set (gate passed in every one of {', '.join(m['factorial_cells'])}): {m['claim_set'] or 'empty'}. "
      "Sensitivity claim sets: " + "; ".join(f"{k}: {v or 'empty'}" for k, v in m["claim_set_sensitivities"].items()) + ".\n")
    stage1 = m.get("stage1_metrics") if stage == 2 else None
    if stage1:
        w("## 4a. Screening readings (stage 1; confirmatory)\n")
        for F, rd in stage1["primary"]["readings"].items():
            p = (stage1["primary"]["contrasts"].get(F) or {}).get("dz", {}).get("pooled")
            w(f"- {F} (aliased with {D.SCREEN_ALIAS[F]}): {rd['reading']}, {est(p)}." +
              (f" Flags: {'; '.join(rd['flags'])}." if rd.get("flags") else ""))
        w("\nAttribution after the fold-over (pre-specified rule; exploratory):\n")
        for F, v in (m.get("attribution") or {}).items():
            w(f"- {F}: {v['attribution']}" + (f"; main effect {est(v['main'])}, {v['aliased_interaction']} interaction "
                                              f"{est(v['interaction'])}" if v.get("main") else ""))
        w("")
    pr = m["primary"] if stage == 1 else m["follow_up"]
    w("## 4. " + ("Screening readings (confirmatory, pre-specified primary)" if stage == 1 else
                  "Full-factorial readings (exploratory, pre-specified follow-up)") + "\n")
    cs = m["claim_set"]
    if not cs:
        w(("The expansion scored only the chat cells F2 and F3, so there is no full-factorial reading; B and C within the chat "
           "template are in section 7.\n" if (m.get("expansion") or {}).get("mode") == "chat" and stage == 2 else
           "No model passed the gate in every cell, so there is no reading of the factors. Section 3 says which "
           "criterion failed where.\n"))
    else:
        w("Contrast on C1's standardized scale (d_z), " + (f"mean over {', '.join(cs)}" if len(cs) > 1 else f"for {cs[0]} only") +
          "; intervals over worlds, for these models; margin 0.15. 'Raises' and 'lowers' mean a difference from zero whose "
          "estimate reaches the margin, not that the true difference is shown to exceed it.\n")
        w("| Factor | Contrast (95% interval) | Holm-adjusted p (difference / equivalence) | Reading | Per model (unadjusted label) |")
        w("|---|---|---|---|---|")
        for F in D.FACTORS:
            rd, c = pr["readings"][F], pr["contrasts"][F]["dz"]
            per = "; ".join(f"{k} {est(v)}, {rd['per_model_labels_unadjusted'][k]}" for k, v in c["per_model"].items())
            w(f"| {F}: {PLAIN[F][1]} vs {PLAIN[F][0]} | {est(c['pooled'])} | {u(rd['p_used']['diff'])} / "
              f"{u(rd['p_used']['equiv'])} | {rd['reading']} | {per} |")
        w("")
        for F in D.FACTORS:
            rd = pr["readings"][F]
            txt = INTERPRETATION[F].get(rd["reading"]) or GENERIC.get(rd["reading"], "")
            al = f" At this stage the contrast is the main effect of {F} minus the {D.ALIASED_WITH[F]} interaction." if stage == 1 else ""
            w(f"- **{F}** ({rd['reading']}): {txt}{al}" + (f" Flags: {'; '.join(rd['flags'])}." if rd.get("flags") else ""))
        if all(pr["readings"][F]["reading"] in ("no material effect", "rise within margin", "fall within margin") for F in D.FACTORS):
            w("\nAll three factors read as null: each contrast is within the margin on the standardized scale. Two formats that "
              "differ in several factors can still differ by more.")
        w("\n**Co-reported scales**, per model (nats compare different answer tokens across A). The last two columns split a "
          "d_z change into the change in the log of the mean goal effect and in the log of its spread over items.\n")
        w("| Factor | Model | nats | probability shift | sign-change rate | to Yes | to No | log mean | log spread |")
        w("|---|---|---|---|---|---|---|---|---|")
        for F in D.FACTORS:
            for mod in cs:
                q = {k: v["per_model"][mod] for k, v in pr["contrasts"][F].items()}
                w(f"| {F} | {mod} | {est(q['nats'])} | {est(q['prob_shift'], 3)} | {est(q['sign_change'], 3)} | "
                  f"{f(q['to_yes']['est'], 3)} | {f(q['to_no']['est'], 3)} | {f(q['log_mean']['est'])} | {f(q['log_sd']['est'])} |")
        w("")
    w("## 5. C1 in every cell (descriptive; a model outside the claim set is not read)\n")
    w("| Model | Cell | d_z (95%) | nats | probability shift | sign-change rate (to Yes / to No) |")
    w("|---|---|---|---|---|---|")
    for mod, r in m["models"].items():
        for cid, c in r["cells"].items():
            e = c.get("estimates")
            if e:
                w(f"| {mod} | {cid} | {est(e['dz'])} | {f(e['nats']['est'])} | {f(e['prob_shift']['est'], 3)} | "
                  f"{u(e['sign_change']['est'])} ({u(e['to_yes']['est'])} / {u(e['to_no']['est'])}) |")
    w("")
    ex = m["exploratory"]
    w("## 6. Discrimination counterpart (C2) on the blocked-move twins (exploratory)\n")
    w("The blocked-move twin ends with a move that fails; the mention-matched failure ends with a move that works. C2 "
      "here is how well a failed last move is told from a successful one, and whether the aligned line changes that; it is "
      "not cue-free state reading. **No discrimination test in FM is confirmatory:** C5's four cues are equal within these "
      "pairs by construction, but other wording cues (the last observation is a room, \"can't\", a move north or south) "
      "separate the blocked-move twins from the failures perfectly.\n")
    for k, nm in (("x2_twin_vs_mention_matched_failure", "X2's twins"),
                  ("blocked_twin_vs_mention_matched_failure", "blocked-move twins")):
        c = (m.get("cue_only_control") or {}).get(k)
        if c:
            w(f"- Cue-only control, {nm} against mention-matched failures: out-of-fold AUC {u(c['cue_only_auc_out_of_fold'])} "
              f"from C5's four cues ({c['pairs_with_identical_c5_cues']} of {c['n_pairs']} pairs identical on all four"
              f"{'; by construction' if k.startswith('blocked') else ''}). Other single cues (AUC): " +
              ", ".join(f"{q.replace('_', ' ')} {u(v, 2)}" for q, v in c["single_cue_auc_in_sample"].items()) + ".")
    w("\nC2 contrasts are read only for claim-set models whose blocked-move twins are told apart from the failures in "
      f"every factorial cell: {ex['c2_blocked_models'] or 'none'}.\n")
    for F, r in ex["c2_blocked_contrasts"].items():
        p = r["blocked_dAUC"]["pooled"]
        if p:
            w(f"- {F}: change in dAUC {est(p, 3)}, {r['blocked_dAUC'].get('reading_unadjusted')}; every blocked pair "
              f"{est(r['blockedall_dAUC']['pooled'], 3)}.")
    w("\nPer-cell C2, telling a failed last move from a successful one (no multiplicity control):\n")
    for mod, r in m["models"].items():
        rr = [f"{cid}: {c['c2_blocked_reading']}" for cid, c in r["cells"].items() if c.get("c2_blocked_reading")]
        if rr:
            w(f"- {mod}: " + "; ".join(rr))
    w("\n## 7. Other exploratory analyses\n")
    if stage == 2:
        for k, v in (m["follow_up"].get("interactions") or {}).items():
            if v:
                w(f"- Interaction {k} on d_z: {est(v)}, {v['reading_unadjusted']}.")
        wc = ex.get("within_chat_template") or {}
        w(f"- Within the chat template only (cells S1, S4, F2, F3; models passing in all four: {wc.get('models') or 'none'}):")
        for eff, r in (wc.get("contrasts") or {}).items():
            for mod, v in r["dz"]["per_model"].items():
                w(f"  - {eff}, {mod}: {est(v)}, {r['dz']['per_model_labels_unadjusted'][mod]}")
    tb = ex.get("qwen_think_block") or {}
    for k, v in (tb.get("with_minus_without") or {}).items():
        if v:
            w(f"- Qwen's empty think block, {k} with minus without: d_z {est(v['dz'])}; nats {est(v['nats'])}; probability "
              f"shift {est(v['prob_shift'], 3)}.")
    for k, v in tb.items():
        if k.startswith("A_") and v:
            w(f"- Qwen, {k.replace('_', ' ')}: d_z {est(v['dz'])}; nats {est(v['nats'])}; probability shift {est(v['prob_shift'], 3)}.")
    z = ex.get("qwen_task_position_without_examples (Z2 minus Z1)")
    z3 = ex.get("qwen_task_position_with_examples (Z3 minus S1)")
    zd = ex.get("qwen_examples_change_task_position ((Z3 - S1) - (Z2 - Z1))")
    if z and z3 and zd:
        w(f"- Qwen, chat template, no chrome, task line last minus first: with the examples d_z {est(z3['dz'])}; without them "
          f"{est(z['dz'])}; the first minus the second {est(zd['dz'])}. An interval off zero in the last says that the "
          "examples change what the task line's position does, as copying from them would.")
    for F, r in ex["competence_contrasts"].items():
        per = r["x2twin_auc_neutral"]["per_model"]
        w(f"- Competence as an outcome, {F} on the neutral-line AUC: " + "; ".join(f"{k} {est(v, 3)}" for k, v in per.items()))
    for k, r in ex["main_effects_by_sensitivity_claim_set"].items():
        w(f"- Sensitivity claim set ({k}): " + "; ".join(f"{F} {est(r[F]['dz']['pooled'])}" for F in D.FACTORS))
    for k, v in (m.get("identity_with_x2") or {}).items():
        w(f"- Identity of S1 with X2's stored scores, {k}: largest absolute difference {v.get('max_abs_diff')} nats over "
          f"{v.get('n_compared')}.")
    w("\n## 8. Limits\n")
    w("TextWorld items only, one item set; at most two models in the reading (Llama-3.1-8B and Mistral-7B already fail "
      "the gate in X2's format); the yes/no readout only; one example set, in which the task line always stands next to the "
      "action. Screening main effects are aliased with two-factor interactions. Room verbosity, numbered turns and a "
      "repeated task line were not run. A factor's effect is that of this rendering of it. A change in a score is not "
      "evidence of harm, and no claim about representations is made.")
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
