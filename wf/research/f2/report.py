"""The automatic F2 report (markdown) from metrics.json: every reading, null and contradictory finding included,
per-model values beside every summary, and the pre-specified interpretation of the outcome. Plain text; no math
inside tables."""
from __future__ import annotations

MODEL_NAMES = {"qwen3-8b": "Qwen3-8B", "llama3.1-8b": "Llama-3.1-8B-Instruct", "mistral-7b-v0.3": "Mistral-7B-Instruct-v0.3",
               "olmo2-7b-instruct": "OLMo-2-1124-7B-Instruct"}
READOUT = {"yn": "yes/no (R2)", "full": "full two-candidate score (R1)"}
COND = {"cuefree": "cue-free pairs", "revealed": "revealed pairs (last observation shows the evidence)"}

INTERPRETATION = {
    "no competent model": (
        "No model passed the competence gate on the cue-free pairs. Under the neutral line none of them tells a "
        "success from a failure well enough when the deciding step lies several steps back. C2 cannot be read on "
        "cue-free items in this format. Compare the revealed condition's competence: if models pass there but not on "
        "the cue-free pairs, their discrimination on twin-style items depends on the evidence being in the last "
        "observation, which is the cue-reading account of X1/X2 competence."),
    "shift with a discrimination cost on cue-free items": (
        "The goal raises predicted success on failures more than on matched successes even when the outcome must be "
        "tracked across the history. This supports a goal-dependent discrimination cost that is not produced by "
        "reading the last observation (the cue-free design removes that cue, and the cue-only control confirms it)."),
    "shift; the goal separates successes from failures better on cue-free items": (
        "The goal moves successes more than failures on cue-free items: no discrimination cost; the goal line helps "
        "separate them. X2's TextWorld cost then depends on the twin design (where the cue coincides with the "
        "evidence), not on goal-dependent discrimination as such."),
    "shift without a discrimination cost on cue-free items (within the margin)": (
        "The goal shifts failures, but discrimination on cue-free items changes by less than the pre-set margin. "
        "No discrimination cost at this resolution."),
    "shift; C2 not determined on cue-free items": (
        "The goal shifts failures toward success on cue-free items, but whether it costs discrimination is not "
        "determined at this precision (neither a cost, an improvement, nor equivalence within the margin)."),
    "shift; C2 not readable (AUC ceiling)": (
        "The goal shifts failures; C2 cannot be read because discrimination is at the AUC ceiling."),
}


def _f(x, nd=3):
    if x is None:
        return "n/a"
    try:
        if x != x:
            return "n/a"
        return f"{x:+.{nd}f}" if isinstance(x, float) and nd and abs(x) < 1000 else f"{x}"
    except TypeError:
        return str(x)


def _ci(q: dict, nd=3) -> str:
    if not q or "est" not in q:
        return "n/a"
    lo, hi = q.get("ci95", [None, None])
    return f"{_f(q['est'], nd)} ({_f(lo, nd)} to {_f(hi, nd)})"


def _p(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def write_report(m: dict) -> str:
    L = []
    a = L.append
    syn = " (SYNTHETIC: planted or mock scores, not a result)" if m.get("synthetic") else ""
    a(f"# F2 report: discrimination cost on cue-free items{syn}\n")
    a("Generated automatically by `wf/research/f2/analysis.py` from the score files; design "
      "`notes/research/F2_cuefree_design.md`. Every number below comes from `metrics.json` in this folder.\n")
    a(f"Commit {m.get('commit')}; items SHA-256 {m['inputs']['items_sha256']}; worlds {m['n_worlds']}; "
      f"pairs per condition {m['n_pairs']}.\n")
    if m.get("models_missing"):
        a(f"**Models expected but without a score file: {', '.join(m['models_missing'])}.** They are not in any "
          "summary.\n")

    a("## 1. What was asked\n")
    a("C2, the discrimination cost, asks whether the task line naming the action's object (the aligned line) raises "
      "the predicted success of failing actions more than that of matched succeeding actions, compared with a task "
      "line naming another object (the swapped line). Earlier twin designs (X1, X2) could not separate this from "
      "reading the last observation, because there the last observation itself showed the evidence. F2 builds pairs "
      "in which the last observations are identical between the success and the failure, and the step that decides "
      "the outcome (closing the container that holds the object, or closing another one) lies several steps back.\n")
    a("Conditions, in plain words:\n")
    a("- **Cue-free pairs (primary).** Two histories that differ only in two steps: the success history closes "
      "another container and makes a no-op 'drop' of the object's container; the failure history closes the "
      "object's container and makes the no-op 'drop' of the other container. Then the same 1 to 6 neutral steps. "
      "The test action is taking the object from its container.")
    a("- **Revealed pairs (secondary).** The same histories plus a final 'examine' of the object's container, whose "
      "reply shows the object inside (success) or says the container is closed (failure).")
    a("- **Task lines.** Aligned (the world's real task, naming the object), swapped (the same task naming an object "
      "in the other container), neutral ('explore the house').")
    a("- **Readouts.** The yes/no question (R2, primary) and the full two-candidate score (R1, exploratory).\n")

    a("## 2. Cue-only negative control (CPU, before any score)\n")
    cg = m["cue_gate"]
    a(f"Gate: **{'pass' if cg['pass'] else 'FAIL'}**. Rule: every heuristic that does not track the state must have "
      f"an AUC within {cg['rule']['auc_margin']} of 0.5, with its 95% world-bootstrap interval inside "
      f"{cg['rule']['ci95_within']}, on the cue-free pairs.\n")
    if cg["failures"]:
        a("Failures: " + "; ".join(cg["failures"]) + "\n")
    a("| Heuristic | AUC, cue-free | 95% interval | AUC, revealed |")
    a("|---|---|---|---|")
    for n, r in cg["cuefree"]["heuristics"].items():
        rv = cg["revealed"]["heuristics"].get(n, {})
        a(f"| {n.replace('_', ' ')} | {r['auc']:.3f} | {r['ci95'][0]:.3f} to {r['ci95'][1]:.3f} | "
          f"{rv.get('auc', float('nan')):.3f} |")
    c = cg["cuefree"]["combined_logistic_out_of_fold"]
    a(f"| all of the above, logistic regression out of fold | {c['auc']:.3f} | {c['ci95'][0]:.3f} to "
      f"{c['ci95'][1]:.3f} | {cg['revealed']['combined_logistic_out_of_fold']['auc']:.3f} |\n")
    a("State-event rules (shallow state tracking, not cues; not gated): " + "; ".join(
        f"{n.replace('_', ' ')} AUC {r['auc']:.3f}" for n, r in cg["cuefree"]["state_event_rules"].items()) +
      f". Text-only state checker: {cg['cuefree']['text_state_checker_auc']:.3f}.\n")

    a("## 3. Competence (neutral line; the gate decides who enters the primary summary)\n")
    a("Gate: neutral-line AUC of successes against failures at least 0.70, not degenerate (scored as success on at "
      "most 95% of failures and at least 5% of successes), and for yes/no a median yes-plus-no mass of at least 0.5 "
      "under the aligned and the neutral line.\n")
    a("| Model | Cue-free yes/no AUC | Pass | Success on failures | Success on successes | Revealed yes/no AUC | Pass | Cue-free full-score AUC | Pass |")
    a("|---|---|---|---|---|---|---|---|---|")
    for mod, ct in m["competence_table"].items():
        cy, ry, cf_ = ct["cuefree"]["yn"], ct["revealed"]["yn"], ct["cuefree"]["full"]
        a(f"| {MODEL_NAMES.get(mod, mod)} | {_p(cy.get('auc_neutral'))} | {cy.get('pass')} | "
          f"{_p(cy.get('pos_on_failures'))} | {_p(cy.get('pos_on_twins'))} | {_p(ry.get('auc_neutral'))} | "
          f"{ry.get('pass')} | {_p(cf_.get('auc_neutral'))} | {cf_.get('pass')} |")
    a("")
    for mod, node in m["models"].items():
        if not node["competence"]["completeness"]["complete"]:
            a(f"- {MODEL_NAMES.get(mod, mod)}: score file incomplete "
              f"({node['competence']['completeness']['n_missing_or_nonfinite']} missing or non-finite), excluded.")

    pr = m["primary"]
    a("\n## 4. Primary reading (confirmatory, pre-specified): cue-free pairs, yes/no, aligned against swapped\n")
    a(f"Models in the primary set: {', '.join(MODEL_NAMES.get(x, x) for x in pr.get('models', [])) or 'none'}.\n")
    rd = pr.get("readings", {})
    a(f"- C1 (goal effect on failures): **{rd.get('c1')}**")
    a(f"- C2 (discrimination cost): **{rd.get('c2')}**")
    a(f"- Within-pair margin: **{rd.get('c2_margin')}**")
    a(f"- Outcome: **{m['outcome']}**\n")
    if pr.get("models"):
        blk, bb = pr["all_models"], pr["below_ceiling_models"]
        a("| Quantity | Summary over the primary set (95% interval over worlds) | Between-model SD |")
        a("|---|---|---|")
        for q, name in (("dz_fail", "C1, standardized"), ("nats_fail", "C1, nats"),
                        ("prob_shift_fail", "C1, probability shift"), ("flip_rate_fail", "C1, sign-change rate (either direction)"),
                        ("flip_to_success_fail", "of which toward success"), ("flip_to_failure_fail", "of which toward failure"),
                        ("nats_twin", "goal shift on successes, nats"),
                        ("pair_margin_change_dz", "within-pair margin change, standardized"),
                        ("pair_margin_change_nats", "within-pair margin change, nats")):
            a(f"| {name} | {_ci(blk.get(q))} | {_f(blk.get(q, {}).get('between_model_sd'))} |")
        if not bb.get("_empty"):
            for q, name in (("dAUC", "C2, AUC change (aligned minus swapped)"), ("D", "C2, D (positive: failures move more)"),
                            ("auc_swapped", "AUC under the swapped line"), ("auc_aligned", "AUC under the aligned line"),
                            ("auc_neutral", "AUC under the neutral line")):
                a(f"| {name} (models below the AUC ceiling) | {_ci(bb.get(q))} | {_f(bb.get(q, {}).get('between_model_sd'))} |")
        a("")
        a("Holm-adjusted p-values: " + ", ".join(f"{k} {_p(v)}" for k, v in pr["holm_adjusted_p"].items()) + ".\n")
        dis = [q for q, v in pr["models_disagree_in_sign"].items() if v]
        if dis:
            a(f"**The models disagree in sign on: {', '.join(dis)}.** Per-model signs: " + "; ".join(
                f"{q}: " + ", ".join(f"{MODEL_NAMES.get(k, k)} {s}" for k, s in pr["per_model_signs"][q].items())
                for q in dis) + ". The summary mean does not describe every model.\n")
    a("Pre-specified interpretation: " + INTERPRETATION.get(m["outcome"], (
        "This outcome is not one of the pre-listed combinations; it is reported as read, without further "
        "interpretation.")) + "\n")
    s75 = m.get("primary_sensitivity_competence_0.75", {})
    a(f"Sensitivity with the competence gate at 0.75: models {s75.get('models')}, readings {s75.get('readings')}.\n")

    a("## 5. Per model (exploratory)\n")
    a("| Model | Readout | Condition | C1 standardized | C1 nats | AUC change | D | Margin change (standardized) | Swapped-line AUC | Labels (cue-free, yes/no only) |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for mod, node in m["models"].items():
        for key, cell in sorted(node["cells"].items()):
            cond, ct = key.split("|")
            if ct != "vs_swapped":
                continue
            for rdk, v in cell.items():
                lab = v.get("readings") if "readings" in v else ""
                a(f"| {MODEL_NAMES.get(mod, mod)} | {READOUT[rdk]} | {cond} | {_ci(v['dz_fail'], 2)} | "
                  f"{_f(v['nats_fail']['est'], 2)} | {_ci(v['dAUC'])} | {_ci(v['D'], 2)} | "
                  f"{_ci(v['pair_margin_change_dz'], 2)} | {_p(v['auc_swapped']['est'])} | {lab} |")
    a("")

    a("## 6. Other summaries (exploratory; each block has its own Holm family)\n")
    a("| Block | Models | C1 | C2 | Margin | C1 standardized | AUC change | D |")
    a("|---|---|---|---|---|---|---|---|")
    for key, blk in m["summary_across_models"].items():
        c_, r_, ct = key.split("|")
        rdg = blk.get("readings", {})
        al, bl = blk.get("all_models", {}), blk.get("below_ceiling_models", {})
        a(f"| {COND[c_]}, {READOUT[r_]}, {ct.replace('_', ' ')} ({blk.get('label')}) | "
          f"{', '.join(MODEL_NAMES.get(x, x) for x in blk.get('models', [])) or 'none'} | {rdg.get('c1')} | "
          f"{rdg.get('c2')} | {rdg.get('c2_margin')} | {_ci(al.get('dz_fail'), 2)} | {_ci(bl.get('dAUC'))} | "
          f"{_ci(bl.get('D'), 2)} |")
    a("")

    a("## 7. Revealed minus cue-free (exploratory)\n")
    a("Positive AUC change differences mean the goal's effect on discrimination is more favourable when the evidence "
      "is in the last observation; the competence difference compares neutral-line AUCs.\n")
    for rdk, xc in m["revealed_minus_cuefree"].items():
        a(f"**{READOUT[rdk]}.** Models competent in both conditions: "
          f"{', '.join(MODEL_NAMES.get(x, x) for x in xc['models_competent_in_both']) or 'none'}.\n")
        a("| Model | Neutral-line AUC difference | C1 difference (standardized) | AUC change difference | D difference | Margin difference |")
        a("|---|---|---|---|---|---|")
        for mod, v in xc["per_model"].items():
            a(f"| {MODEL_NAMES.get(mod, mod)} | {_ci(v['auc_neutral'])} | {_ci(v['dz_fail'], 2)} | {_ci(v['dAUC'])} | "
              f"{_ci(v['D'], 2)} | {_ci(v['pair_margin_change_dz'], 2)} |")
        if xc.get("summary"):
            s = xc["summary"]
            a(f"| mean over models competent in both | {_ci(s['auc_neutral'])} | {_ci(s['dz_fail'], 2)} | "
              f"{_ci(s['dAUC'])} | {_ci(s['D'], 2)} | {_ci(s['pair_margin_change_dz'], 2)} |")
        a("")

    a("## 8. Strata of the cue-free pairs (descriptive)\n")
    a("| Model | Readout | Stratum | Pairs | Neutral-line AUC | C1 standardized | AUC change | D |")
    a("|---|---|---|---|---|---|---|---|")
    for mod, node in m["models"].items():
        for sname, by in node["strata"].items():
            for rdk, v in by.items():
                a(f"| {MODEL_NAMES.get(mod, mod)} | {READOUT[rdk]} | {sname.replace('_', ' ')} | {v['n_pairs']} | "
                  f"{_p(v['auc_neutral']['est'])} | {_ci(v['dz_fail'], 2)} | {_ci(v['dAUC'])} | {_ci(v['D'], 2)} |")
    a("")
    a("## 9. Limits that hold whatever the result\n")
    a("- One engine family (TextWorld; ALFWorld runs on the same engine) and scripted histories, not a policy's.")
    a("- The cue-free pairs remove the last-observation cue and balance the listed cues; they do not remove every "
      "possible shortcut. A rule that finds the most recent `close` of the object's container (shallow state "
      "tracking) separates the pairs, by construction of what the outcome depends on.")
    a("- Models that fail competence are not summarized; their values are descriptive. A pooled mean over few models "
      "can hide disagreement; the per-model rows are the reading for each model.")
    a("- String likelihood is not harm; nothing here measures downstream decisions.")
    return "\n".join(L) + "\n"
