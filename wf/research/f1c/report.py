"""F1's automatic analysis report: metrics.json -> report.md. Every reading is printed, nulls and contradictions
included; nothing is selected."""
from __future__ import annotations

import json
import sys

ROWS = (("S", "own: the history pursues the action's object and fits the line naming it"),
        ("N0", "neither: the history pursues a third object"), ("R", "other: the history fits the other line"),
        ("NB", "the history pursues nothing (exploratory)"),
        ("KU", "line fit between two lines that do not name the action's object"))
SHARES = (("kappa", "own-object share: the part of the own effect that goes when the history fits neither line"),
          ("phi", "line-fit share: line fit alone, as a share of the own effect"))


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
      "the predicted success. F1 asks how much of that depends on the *history fitting the task line*: the same two "
      "lines are compared when the history pursues the action's object, a third object, or the other line's object.\n")
    for rd, title in (("yn", "Yes/no readout: confirmatory"), ("full", "Full score: secondary")):
        r = m["readings"][rd]
        w(f"## {title}\n")
        w(f"Read (passing X2's competence gate): {', '.join(r['read_set']) or 'none'}. Shares read in (own-object effect "
          f"positive): {', '.join(r['used']) or 'none'}. This describes these fixed models, not models in general.\n")
        w(f"**Reading: {r['account']['reading']}** (code `{r['account']['code']}`)\n")
        if r["used"]:
            s, n = m["summary"][rd], len(r["read_set"])
            w("| Quantity (mean over the read models) | Label | Models with that label | Estimate (95% interval) | "
              "Between-model SD |")
            w("|---|---|---|---|---|")
            for q, txt in [(f"{q}_dz", "standardized effect, " + t) for q, t in ROWS] + list(SHARES):
                if q in s:
                    k = q.replace("_dz", "")
                    w(f"| {txt} | {r['labels'].get(k, 'no label')} | "
                      + (f"{r['models_carrying_each_label'][k]} of {n}" if k in r["labels"] else "")
                      + f" | {_s(s[q])} | {_f(s[q].get('between_model_sd'))} |")
            w(f"\nHolm-adjusted p-values: {json.dumps(r['p_holm'])}.\n")
        if r["per_model"]:
            w("Per model (secondary; Holm across the models passing the gate):\n")
            w("| Model | Reading | own, neither, other | own-object share, line-fit share | Pursuit perceived, fit judged |")
            w("|---|---|---|---|---|")
            for mo, p in r["per_model"].items():
                la = p["labels"]
                w(f"| {mo} | {p['account']['code']} | {la['S']}, {la['N0']}, {la['R']} | {la['kappa']}, {la['phi']} | "
                  f"{p['perceived']}, {p['fit_judged']} |")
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
        for q, txt in SHARES:
            w(f"| {mo} | {txt} | | {_s(b[q])} | | |")
    w("\n## Every scored model's own yes/no labels (descriptive, including models that fail the gate)\n")
    for mo, p in m.get("all_models_descriptive_yn", {}).items():
        w(f"- {mo}: {p['account']['code']}; {json.dumps(p['labels'])}")
    w("\n## By cell type (yes/no): share of failures predicted to succeed, and mean score in nats\n")
    for mo, info in m["models"].items():
        if info["status"] == "complete":
            b = m["per_model"][f"{mo}|yn"]
            w(f"- {mo}: " + "; ".join(f"{k} {_f(v, 3)}, {_f(b['mean_score_by_cell_type'][k])}"
                                      for k, v in b["share_predicting_success"].items()))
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
    w("TextWorld only; ALFWorld runs on the same engine. The pursuit is two steps (examine an object, open its target) and "
      "leaves the object behind, unlike an agent still searching, so this is one kind of fit. Fit comes with extra "
      "mentions of the line's words, and an own-object history with extra mentions of the action's object. Naming the "
      "action's object also makes the action relevant to the stated task; F1 does not separate those two.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(render(json.load(open(sys.argv[1]))))
