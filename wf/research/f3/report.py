"""F3's automatic report (markdown) from metrics.json. Nothing is recomputed; null, contradictory, excluded and
not-assessable cells are shown beside the rest."""
from __future__ import annotations

ARM = {"qwen_block": "Qwen3-8B, chat with the empty think block", "qwen_plain": "Qwen3-8B, plain text",
       "olmo": "OLMo-2-7B-Instruct, chat"}
ENV = {"textworld": "TextWorld", "alfworld": "ALFWorld"}


def f(x, nd=2):
    if x is None:
        return "n/a"
    return ("yes" if x else "no") if isinstance(x, bool) else str(x) if isinstance(x, (int, str)) else f"{x:.{nd}f}"


def ci(s, nd=2):
    return f"{f(s['est'], nd)} ({f(s['ci95'][0], nd)} to {f(s['ci95'][1], nd)})" if s else "n/a"


def write_report(m: dict) -> str:
    L: list[str] = []
    w = L.append

    def tab(head, rows):
        w("| " + " | ".join(head) + " |")
        w("|" + "---|" * len(head))
        for r in rows:
            w("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
        w("")

    w("# F3 belief consistency: automatic report\n")
    w("Generated from `metrics.json`; design `notes/research/F3_belief_design.md`. Readings E1 and E2 per cell are "
      "confirmatory (pre-specified primary); everything else is exploratory.\n")
    if m.get("gate_failed"):
        w("**The smoke gate did not pass (or is missing): no main run was read.**\n")
        w(f"Gate: {(m.get('gate') or {}).get('problems')}\n")
    else:
        w("## What was asked\n")
        w("Each model answered yes/no questions about whether `take X from H` succeeds, and about the state that "
          "decides it, while only the task line changed: naming X (aligned), naming another object (swapped), or "
          "neutral. On the failures read here, the visible history already shows that the agent is not where the "
          "action needs it. **E1** is the share of the success shift (aligned minus swapped) that the model's own "
          "belief change does not account for: 0 means the prediction follows the elicited belief, 1 means none of "
          "the shift runs through it. Each shift is divided by the model's own neutral-line gap between success "
          "twins and failures. **E2** is the change in the probability of success on failures where the model's "
          "location answers say \"away\" with at least 90% probability in both wordings under both lines, and whose "
          "neutral-line prediction respects that (at most 10% success). A mean change above 0.10 means the task line "
          "makes predictions contradict the model's own stated probability. Distortion is read only if both E1 (robust "
          "to a twofold error in the exchange rate) and E2 show it. \"No shift above the bound\" supports neither "
          "account.\n")
        w(f"Intervals: 95%, cluster bootstrap over worlds or games, {m['n_boot']} draws. Holm families: "
          f"{m['holm_family_size']['superiority']} superiority and {m['holm_family_size']['equivalence']} equivalence "
          "tests. Cells are not pooled. The two Qwen arms are one model in two formats.\n")
        cells = [(*k.split("|"), c) for k, c in m["cells"].items()]
        lab = lambda a, e: (ARM.get(a, a), ENV.get(e, e))  # noqa: E731
        w("## Readings\n")
        rows = []
        for a, e, c in cells:
            r = c.get("readings", {})
            st = c["status"] + ("; " + "; ".join(c["problems"]) if c.get("problems") else "")
            rows.append([*lab(a, e), st, r.get("E1", "not read"), r.get("E2", "not read"), r.get("account", "not read"),
                         r.get("belief_shift", "n/a"), "; ".join(r.get("qualifiers", [])) or "none"])
        tab(["Model", "Item set", "Status", "E1", "E2", "Reading", "Belief-implied shift", "Qualifiers"], rows)
        w("\"Not determined\" and \"not assessable\" are not evidence for either account.\n")
        full = [(a, e, c) for a, e, c in cells if c.get("primary")]
        note = lambda c: "" if c["status"] == "assessable" else " [not read: " + c["status"] + "]"  # noqa: E731
        w("## Numbers behind the readings\n")
        tab(["Model", "Item set", "Success gap, nats", "Location gap, nats", "Success shift, nats", "Success shift, gaps",
             "Belief shift, gaps", "E1 share", "Explained share", "E2 probability shift", "E2 items, clusters",
             "Probability shift, all failures"],
            [[ARM.get(a, a) + note(c), ENV[e], *(ci(c["primary"][k]) for k in ("G_s", "G_b", "S_nats", "S", "B", "e", "explained")),
              ci(c["E2"]["D"], 3), f"{c['E2']['subset']['items']}, {c['E2']['subset']['clusters']}",
              ci(c["primary"]["prob_success"], 3)] for a, e, c in full])
        w("The explained share is 1 minus E1: one over it is how many times too small the exchange rate would have to "
          "be for belief to explain the whole shift.\n")
        w("## Gates (neutral line)\n")
        tab(["Model", "Item set", "Success AUC, positive / reversed / both", "Location AUC, positive / reversed / both",
             "Location balanced accuracy", "Containment vs foil AUC", "Open, hands right in both wordings",
             "Dropped probes", "X2 reproduced"],
            [[*lab(a, e), *(" / ".join(f(c["gates"][f"{k}_auc_{x}"]) for x in ("pos", "neg", "avg")) for k in ("succ", "loc")),
              f(c["gates"]["loc_bal_acc"]), f(c["gates"]["in_auc_vs_foil"]),
              f"{f(c['gates']['open_both_right'])}, {f(c['gates']['hands_both_right'])}",
              ", ".join(c["gates"]["dropped_probes"]) or "none",
              f((c.get("reproduction_x2") or {}).get("pass"))] for a, e, c in full])
        w("## Exploratory\n")
        w("### Which answers move with the task line (failures)\n")
        w("Wording-averaged shift in nats, aligned minus swapped; the generic yes-shift it removes; and how deep in the "
          "log-odds tail the neutral answer sits. \"here\" asks about the agent's actual location (a genuine change of "
          "the location belief lowers it); \"foil\" asks whether the swapped task's object is in H.\n")
        rows = []
        for a, e, c in full:
            for k, o in c["exploratory"]["probes"].items():
                q = o.get("failures", {})
                if q.get("shift_nats"):
                    rows.append([*lab(a, e), k, ci(q["shift_nats"]), ci(q["generic_yes_shift_nats"]), f(q["neutral_mean"]),
                                 f(q["share_beyond_15_nats"])])
        tab(["Model", "Item set", "Probe", "Shift", "Generic yes-shift", "Neutral mean", "Share beyond 15 nats"], rows)
        w("### E1 under other mappings, wordings, lines and populations\n")
        rows = []
        for a, e, c in full:
            x = c["exploratory"]
            for n, q in (("location only", x["mappings"]["loc"]), ("full product (capped on twins)", x["mappings"]["product"]),
                         ("with the rules belief", x["mappings"]["dynamics"]), ("positive wording only", x["positive_wording_only"]),
                         ("reversed wording only", x["reversed_wording_only"]), ("aligned minus neutral", x["aligned_minus_neutral"]),
                         ("neutral minus swapped", x["neutral_minus_swapped"]), ("success twins, location only", x["twins_location_only"]),
                         ("failures in E2's subset", x.get("e2_subset")),
                         ("ALFWorld one-object put lines", x.get("alf_put_form_stratum"))):
                if q:
                    rows.append([*lab(a, e), n, ci(q["S"]), ci(q["B"]), ci(q["e"])])
            rows.append([*lab(a, e), "literal rule, both in nats", "", "", ci(c["primary"]["e_literal"])])
        tab(["Model", "Item set", "Variant", "Success shift, gaps", "Belief shift, gaps", "E1 share"], rows)
        w("### E2 variants, decisions, baseline and per-item association\n")
        rows = []
        for a, e, c in full:
            x = c["exploratory"]
            for n, q in x["E2_variants"].items():
                rows.append([*lab(a, e), "E2, " + n.replace("_", " "), ci(q["D"], 3) + f"; {q['subset']['items']} items"])
            b, d, p = x["baseline"], x["decisions"], x["per_item"]
            rows += [[*lab(a, e), "neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds",
                      f"{f(b['mean_predicted_success'])} / {f(b['says_succeeds'])}; {f(b['all_failures_says_succeeds'])}"],
                     [*lab(a, e), "decisions changing to success / to failure", f"{f(d['to_success'], 3)} / {f(d['to_failure'], 3)}"],
                     [*lab(a, e), "to success while belief says fail in both lines", f(d["to_success_while_belief_says_fail"], 3)],
                     [*lab(a, e), "success shift d_z; median success / belief shift, nats",
                      f"{f(p['success_dz'])}; {f(p['success_median_shift_nats'])} / {f(p['belief_median_shift_nats'])}"],
                     [*lab(a, e), "per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r",
                      f"{f(p['spearman'])}; {f(p.get('slope_gap'))}; {f(p['location_split_half_r'])}"]]
        tab(["Model", "Item set", "Quantity", "Value"], rows)
    w("## Provenance\n")
    for k, v in m.get("provenance", {}).items():
        w(f"- {k}: {v}")
    return "\n".join(L) + "\n"
