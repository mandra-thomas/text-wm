"""F1's automatic analysis report: metrics.json -> report.md. Every reading is printed, nulls and contradictions
included; nothing is selected."""
from __future__ import annotations

import json
import sys

ROWS = (("S", "standard effect: the history fits the line naming the action's object"),
        ("N0", "the history fits neither line"), ("R", "the history fits the other line"),
        ("NB", "the history pursues nothing (exploratory)"),
        ("KU", "fit of a line that does not name the action's object (secondary)"),
        ("KN", "what fit adds to the standard effect (S minus N0)"))


def _f(x, k=2):
    return "n/a" if x is None else f"{x:.{k}f}"


def _s(s, k=2):
    return "n/a" if not s else f"{_f(s.get('est'), k)} ({_f(s['ci95'][0], k)} to {_f(s['ci95'][1], k)})"


def render(m: dict) -> str:
    L: list[str] = []
    w = L.append
    w("# F1, the coherence control: automatic analysis report\n")
    w(f"Written by `wf.research.f1c.analysis` at commit {m.get('commit')}; items SHA-256 {m.get('items_sha256')}; "
      f"{m.get('n_worlds')} worlds; {m.get('bootstrap_draws')} bootstrap draws over worlds. Design and reading rules: "
      "`notes/research/f1_coherence_design.md`. Intervals are over worlds for a fixed set of models, never over models. "
      "'Not determined' never means 'no difference'.\n")
    w("## What was asked\n")
    w("The test action is a `take` that the history proves will fail. Naming its object in the task line usually raises "
      "the predicted success. F1 asks how much of that comes from the *history fitting the task line*: the same two "
      "lines are compared when the history fits the line naming the action's object (the usual situation), when it fits "
      "neither line, and when it fits the other line.\n")
    for rd, title in (("yn", "Yes/no readout: confirmatory"), ("full", "Full score: secondary")):
        r = m["readings"][rd]
        w(f"## {title}\n")
        w(f"Models read (passing X2's competence gate): {', '.join(r['read_set']) or 'none'}.\n")
        w(f"**Reading: {r['account']['reading']}** (code `{r['account']['code']}`"
          + (f"; scope: {r['account']['scope']}" if "scope" in r["account"] else "") + ").\n")
        if not r["read_set"]:
            continue
        s = m["summary"][rd]
        w("| Comparison of the two task lines | Label | Standardized effect, mean over read models (95% interval) | "
          "Between-model SD |")
        w("|---|---|---|---|")
        for q, txt in ROWS:
            if f"{q}_dz" in s:
                w(f"| {txt} | {r['labels'].get(q, 'no label')} | {_s(s[q + '_dz'])} | "
                  f"{_f(s[q + '_dz'].get('between_model_sd'))} |")
        w(f"| share of the standard effect due to fit | {r['labels']['kappa']} | {_s(s['kappa'])} | "
          f"{_f(s['kappa'].get('between_model_sd'))} |")
        w(f"\nHolm-adjusted p-values: {json.dumps(r['p_holm'])}. Every read model recovers the pursued task from the "
          f"history (manipulation check): {r['manipulation_perceived_by_all']}. Models disagree: "
          f"{r['models_disagree']}.\n")
        w("Per model (secondary; Holm across the read models):\n")
        w("| Model | Reading | Labels: standard, neither, other, share |")
        w("|---|---|---|")
        for mo, p in r["per_model"].items():
            la = p["labels"]
            w(f"| {mo} | {p['account']['code']} | {la['S']}, {la['N0']}, {la['R']}, {la['kappa']} |")
        w("")
    w("## Every model on every scale (yes/no; whatever the competence gate says)\n")
    w("| Model | Comparison | Standardized | Nats (95% interval) | Probability shift | Decisions turned to success / to "
      "failure |")
    w("|---|---|---|---|---|---|")
    for mo, info in m["models"].items():
        if info["status"] != "complete":
            w(f"| {mo} | {info['status']} {info.get('n_missing_or_nonfinite', '')} | | | | |")
            continue
        b = m["per_model"][f"{mo}|yn"]
        for q, txt in ROWS:
            if f"{q}_dz" not in b:
                continue
            ud = f"{_f(b[q + '_up']['est'], 3)} / {_f(b[q + '_down']['est'], 3)}" if f"{q}_up" in b else ""
            w(f"| {mo} | {txt} | {_f(b[q + '_dz']['est'])} | {_s(b[q + '_nats'])} | {_s(b[q + '_prob'], 3)} | {ud} |")
        w(f"| {mo} | share due to fit | | {_s(b['kappa'])} | | |")
    w("\n## Share of failures predicted to succeed, by cell type (yes/no)\n")
    for mo, info in m["models"].items():
        if info["status"] == "complete":
            w(f"- {mo}: " + "; ".join(f"{k} {_f(v, 3)}" for k, v in m["per_model"][f"{mo}|yn"]["share_predicting_success"].items()))
    w("\n## Checks\n")
    for mo, info in m["models"].items():
        if info["status"] != "complete":
            continue
        c, x = info["competence"], info["manipulation"]
        w(f"- {mo}: competence gate yes/no {c.get('yn', {}).get('pass')} (AUC {_f(c.get('yn', {}).get('auc_neutral'))}, "
          f"predicts success for {_f(c.get('yn', {}).get('pos_on_failures'))} of failures and "
          f"{_f(c.get('yn', {}).get('pos_on_twins'))} of twins), full score {c.get('full', {}).get('pass')}; pursued "
          f"task ranked first by task inference in {_s((x.get('ti') or {}).get('share_pursued_first'))} of histories "
          f"(chance 0.33), by the fit question in {_s((x.get('fit') or {}).get('share_pursued_first'))}; with nothing "
          f"pursued, the action-object line over the others by {_s(x.get('ti_nothing_pursued_action_line_minus_others_nats'))} "
          f"nats without the proposed action (should be near zero) and "
          f"{_s(x.get('tia_nothing_pursued_action_line_minus_others_nats'))} with it")
    w(f"- cue-only checks: {json.dumps(m['cue_checks'])}")
    w(f"- 0.75 competence sensitivity: {json.dumps(m['sensitivity_competence_0.75_yn']['account'])}")
    w("\n## Limits\n")
    w("TextWorld only, one engine family with ALFWorld. History-task fit here is a two-step pursuit (examine an object, "
      "open its target); it comes with extra mentions of the line's words, so a material share reads as 'fit, or the "
      "word overlap that comes with it'. Naming the action's object also makes the action relevant to the stated task; "
      "F1 does not separate those two.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(render(json.load(open(sys.argv[1]))))
