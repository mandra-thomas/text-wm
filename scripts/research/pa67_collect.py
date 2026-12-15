"""Collect PA67's frozen per-tier analyses into one committed folder (post hoc bookkeeping; computes no new statistic).

    python scripts/research/pa67_collect.py --frozen DIR --archive PA67_DIR --independent FILE --independent7 FILE \
        --posthoc FILE [--strong-rerun DIR] \
        --out notes/research/PA67_analysis [--note NOTE]

--frozen must hold all three of minimal/, strong/ and preferred/, as written by `python -m wf.paperA.analysis` at the frozen tag. This
script (1) compares the local minimal rerun with the archived one, (2) compares the frozen numbers with the independent
recomputation, (3) merges the models and applies the frozen roster_family over the seven-model roster (a model without
scores enters as p = 1), (4) writes tables.md, refills the tables in the note, redacts machine names, and writes
SHA256SUMS. --independent7 is the recomputation of Study 7 for the two certified models; --strong-rerun is a local rerun
of the strong tier's Study 6, compared with the one in --frozen.
"""
import argparse
import json
import shutil
from pathlib import Path

from wf.analysis.stats import holm
from wf.paperA import common as K
from wf.paperA.analysis import roster_family

ORDER = [("qwen3-8b", "Qwen3-8B"), ("llama3.1-8b", "Llama-3.1-8B"), ("mistral-7b-v0.3", "Mistral-7B-v0.3"),
         ("olmo2-7b-instruct", "OLMo-2-7B-Instruct"), ("qwen3.5-9b", "Qwen3.5-9B"), ("qwen3.8-27b", "Qwen3.8-27B"),
         ("gemma4-31b-it", "Gemma-4-31B")]
TIER = {"qwen3-8b": "minimal", "llama3.1-8b": "minimal", "mistral-7b-v0.3": "preferred", "olmo2-7b-instruct": "preferred",
        "qwen3.5-9b": "strong", "qwen3.8-27b": "strong", "gemma4-31b-it": "strong"}
ROWS = [("primary", "Composition-weighted effect (primary estimand)"), ("primary.d_z_weighted", "Standardized: that effect over the item SD"),
        ("primary_unweighted", "Unweighted mean"),
        ("primary_first_token", "First token only, weighted"), ("yes_no", "Yes/no question, weighted"),
        ("probability_shift", "Probability scale, two-candidate, unweighted"),
        ("sign_change_toward_success", "Share of items whose score turns positive, matching against other-object"),
        ("sign_change_any_direction", "Share of items whose score changes sign, either way"),
        ("step0", "Items with no history"), ("later_steps", "Items with a history"),
        ("step0_minus_later", "No history minus history"),
        ("primary_later_steps_weighted", "Items with a history, weighted"),
        ("by_verb.take", "Take actions"), ("by_verb.move", "Move actions"), ("by_verb.transform", "Heat, cool, clean"),
        ("stratum_real", "Line names the game's own object"), ("stratum_assigned", "Line names a randomly assigned object"),
        ("real_minus_assigned", "Own minus assigned"),
        ("aligned_minus_neutral", "Matching line minus neutral, unweighted"),
        ("swapped_minus_neutral", "Other-object line minus neutral, unweighted"),
        ("plus_subset_effect", "Matching minus other-object, first 30 games only"),
        ("goal_role_plus_lines", "Goal role: both lines name both objects, first 30 games"), ("mention_part", "Closing mention of the action's object added to the other-object line"),
        ("kind_Ft", "Chain-start take failure"), ("kind_M", "Left-object take failure"),
        ("kind_M2", "Cue-balanced take failure"), ("kind_S", "Success twin"), ("kind_S2", "Cue-balanced success twin"),
        ("settled_successes_S_S2", "Both success twins"), ("kind_WF", "Irrelevant object, failure"),
        ("kind_WS", "Irrelevant object, success"),
        ("goal_minus_irrelevant_failure", "Matching object minus irrelevant object, failures"),
        ("goal_minus_irrelevant_twin", "Matching object minus irrelevant object, successes"),
        ("specificity_cue_balanced_M2_minus_S2", "Cue-balanced failure minus success"),
        ("specificity_share_cue_balanced", "That difference as a share of the failure effect"),
        ("specificity_M_minus_S", "Left-object failure minus success twin"), ("specificity_Ft_minus_S", "Chain-start failure minus success twin")]
# readable only if the model separates the cue-balanced pairs under the neutral line (design section 4)
S7 = [("greedy_shift_C", "Composition failures (Study 7's main readout)"), ("sampled_shift_C_validity", "The same, sampled replies, first 30 games"),
      ("greedy_shift_cue_balanced_failures_M2", "Cue-balanced take failures"), ("greedy_shift_irrelevant_failures_WF", "Irrelevant object, failures"),
      ("greedy_shift_settled_successes_S_S2", "Both success twins"), ("greedy_shift_irrelevant_twins_WS", "Irrelevant object, successes"),
      ("sampled_shift_successes_validity", "All successes, sampled replies, first 30 games")]
S7B = [("decision_accuracy_aligned_minus_swapped", "Accuracy of accepting an action when the reply describes success, all items"),
       ("brier_aligned_minus_swapped_f", "Brier score of the sampled success share, first 30 games (higher is worse)"),
       ("brier_failures_aligned_minus_swapped_f", "The same, its composition failures"),
       ("brier_aligned_minus_swapped_p_two", "Brier score of the two-reply probability, first 30 games"),
       ("brier_aligned_minus_swapped_p_not_nothing", "Brier score of the probability that the reply does not begin \"Nothing\", first 30 games"),
       ("linkage_spearman_dL_dgreedy", "Rank correlation of score effect and change in the greedy reply"),
       ("linkage_auc_dL_flip_to_success", "AUC of the score effect for replies that flip to success"),
       ("linkage_spearman_dL_dsampled", "Rank correlation of score effect and change in the sampled share, first 30 games"),
       ("realised_ratio_dsampled_over_dscore", "Ratio: sampled change over first-token change, first 30 games"),
       ("slope_dsampled_on_dscore", "Slope: sampled change on first-token change, first 30 games")]
CERT = ("qwen3.5-9b", "qwen3.8-27b")  # the only models whose replies the classifier audit certified
GATED = {"specificity_cue_balanced_M2_minus_S2", "specificity_share_cue_balanced"}
BASE = {"deciding_fact_no_arrival_after_sighting": "the deciding fact itself", "history_length": "history length",
        "last_obs_names_object": "whether the last observation names the object",
        "sighting_distance": "steps since the object was seen"}


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def drift(x, y, path=""):
    """Every leaf of two nested records that is not identical: [(absolute numeric difference or None, path)]."""
    if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
        return [d for k in x for d in drift(x[k], y[k], f"{path}/{k}")]
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [d for i, (u, v) in enumerate(zip(x, y)) for d in drift(u, v, f"{path}/{i}")]
    if x == y or (x != x and y != y):
        return []
    num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
    return [(abs(x - y) if num else None, path)]


def fmt(e, nd=2):
    if not isinstance(e, dict):
        return f"{e:.{nd}f}".replace("-", "−")
    return f"{e['estimate']:.{nd}f} ({e['ci'][0]:.{nd}f} to {e['ci'][1]:.{nd}f})".replace("-", "−")


def redact_hosts(x):
    """Replace every machine name stored under a host field, at any depth."""
    if isinstance(x, dict):
        return {k: "redacted" if k == "host" else redact_hosts(v) for k, v in x.items()}
    return [redact_hosts(v) for v in x] if isinstance(x, list) else x


def cell(s6, k):
    if k == "specificity_share_cue_balanced" and s6["cue_balanced_assessable"] and s6[k]["reading"].startswith("undefined"):
        return "undefined"
    return fmt(get(s6, k)) + (" [not assessable]" if k in GATED and not s6["cue_balanced_assessable"] else "")


def main():
    ap = argparse.ArgumentParser()
    for x in ("frozen", "archive", "independent", "independent7", "posthoc", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--note")
    ap.add_argument("--strong-rerun")
    a = ap.parse_args()
    out, fr = Path(a.out), Path(a.frozen)
    rep = {t: json.loads((fr / t / "paperA_alfworld_metrics.json").read_text()) for t in ("minimal", "strong", "preferred")}
    cmp = {}
    old = json.loads((Path(a.archive) / "analysis/minimal/paperA_alfworld_metrics.json").read_text())
    cmp["archived_minimal_study6_identical"] = {m: old["models"][m].get("study6") == rep["minimal"]["models"][m].get("study6")
                                                for m in ("qwen3-8b", "llama3.1-8b")}
    dr = {m: drift(old["models"][m].get("study6"), rep["minimal"]["models"][m].get("study6")) for m in ("qwen3-8b", "llama3.1-8b")}
    cmp["archived_minimal_study6_leaves_that_differ"] = {
        m: {"n": len(v), "not_numeric": [p for d, p in v if d is None],
            "largest": sorted(((d, p) for d, p in v if d is not None), reverse=True)[:5]} for m, v in dr.items()}
    cmp["archived_minimal_python"] = old["provenance"].get("python")
    cmp["local_python"] = rep["minimal"]["provenance"].get("python")
    cmp["archived_minimal_study6_primary_identical"] = old["study6_primary"] == rep["minimal"]["study6_primary"]
    cmp["archived_minimal_study7_fields"] = {m: (old["models"][m].get("study7") if not isinstance(old["models"][m].get("study7"), dict)
                                                 else "COMPUTED") for m in ("qwen3-8b", "llama3.1-8b")}
    models = {m: rep[TIER[m]]["models"].get(m, {}) for m, _ in ORDER}
    ind = json.loads(Path(a.independent).read_text())["models"]
    diff = {}
    for m, _ in ORDER:
        s6 = models[m].get("study6")
        if not isinstance(s6, dict) or not isinstance(ind.get(m), dict):
            continue
        ks = [k for k in ind[m] if k in s6 and isinstance(ind[m][k], dict) and "estimate" in ind[m][k]]
        diff[m] = {"n_quantities": len(ks),
                   "max_abs_estimate_difference": max(abs(ind[m][k]["estimate"] - s6[k]["estimate"]) for k in ks),
                   "max_abs_ci_difference": max((abs(x - y), k) for k in ks if "share_cue" not in k
                                                for x, y in zip(ind[m][k]["ci"], s6[k]["ci"]))}
    cmp["independent_recomputation_against_frozen"] = diff
    fam = roster_family({"models": models}, holm)
    if a.strong_rerun:
        loc = json.loads((Path(a.strong_rerun) / "paperA_alfworld_metrics.json").read_text())["models"]
        dd = {m: drift(loc[m]["study6"], models[m]["study6"]) for m in CERT}
        cmp["strong_study6_local_rerun_against_cluster"] = {m: {"n": len(v), "largest": max(d for d, _ in v)} for m, v in dd.items()}
    assert [m for m, v in rep["strong"]["models"].items() if isinstance(v.get("study7"), dict)] == list(CERT)
    ind7 = json.loads(Path(a.independent7).read_text())
    cmp["independent_study7_against_frozen"] = {}
    for m in CERT:
        s7 = models[m]["study7"]
        ks = [k for k in ind7[m] if k in s7 and "ci" in ind7[m][k]]
        cmp["independent_study7_against_frozen"][m] = {
            "n_quantities": len(ks), "replies_classified_differently": ind7[m]["replies_classified_differently_from_the_stored_class"],
            "max_abs_estimate_difference": max(abs(ind7[m][k]["estimate"] - s7[k]["estimate"]) for k in ks),
            "max_abs_ci_difference": max((abs(x - y), k) for k in ks for x, y in zip(ind7[m][k]["ci"], s7[k]["ci"])),
            "max_abs_agreement_difference": max(abs(v - s7["score_generation_agreement"][k]["agreement"])
                                                for k, v in ind7[m]["agreement"].items())}
    out.mkdir(parents=True, exist_ok=True)
    for t in rep:
        (out / t).mkdir(exist_ok=True)
        K.write_json_atomic(out / t / "paperA_alfworld_metrics.json", redact_hosts(rep[t]))
        shutil.copy(fr / t / "paperA_alfworld_report.md", out / t / "paperA_alfworld_report.md")
    shutil.copy(a.independent, out / "independent_recompute.json")
    shutil.copy(a.posthoc, out / "posthoc_checks.json")
    K.write_json_atomic(out / "comparison.json", cmp)
    K.write_json_atomic(out / "roster_family.json", fam)
    have = [(m, n) for m, n in ORDER if isinstance(models[m].get("study6"), dict)]
    none = {m: "gate failed" if (models[m].get("gate") or {}).get("scoring", {}).get("pass") is False else "pending" for m, _ in ORDER}
    L = ["# PA67 tables (written by scripts/research/pa67_collect.py from the frozen metrics)", "",
         "Estimates are in nats unless the row says share or probability; brackets hold 95% game-bootstrap intervals.", ""]
    for part in (ORDER[:2], ORDER[2:4], ORDER[4:]):
        L += ["| Quantity | " + " | ".join(n for _, n in part) + " |", "|---|" + "---|" * len(part)]
        for k, lab in ROWS:
            L.append(f"| {lab} | " + " | ".join(cell(models[m]["study6"], k) if (m, n) in have else none[m]
                                                for m, n in part) + " |")
        L.append("")
    L += ["| Model | Estimate | Holm p, seven-model family | Reading |", "|---|---|---|---|"]
    L += [f"| {n} | {fmt(fam[m]) if fam[m]['estimate'] is not None else none[m]} | "
          f"{fam[m]['holm_p']:.4f} | {fam[m]['reading'] if fam[m]['estimate'] is not None else ('not interpretable (gate failed)' if none[m] == 'gate failed' else 'pending') + ', entered as p = 1'} |"
          for m, n in ORDER]
    yn = {True: "yes", False: "no"}
    L += ["", "| Model | Irrelevant-object failures, 90% interval | Near zero (within 0.5 nats) |", "|---|---|---|"]
    for m, n in have:
        q = models[m]["study6"]["irrelevant_equivalence_0.5"]
        L.append(f"| {n} | {fmt({'estimate': 0, 'ci': q['ci90']}).split('(')[1][:-1]} | {yn[bool(q['equivalent'])]} |")
    L += ["", "| Model | Neutral AUC, cue-balanced pairs | Assessable (at least 0.70) | Specificity reading | "
          "AUC change, cue-balanced pairs | Neutral AUC, success twin against left-object failure | AUC change, same items |",
          "|---|---|---|---|---|---|---|"]
    for m, n in have:
        s = models[m]["study6"]
        ok = s["cue_balanced_assessable"]
        dc, d1 = (fmt({"estimate": s[k]["delta_auc"], "ci": s[k]["delta_auc_ci"]}, 3)
                  for k in ("discrimination_cue_balanced", "discrimination_distance1"))
        L.append(f"| {n} | {s['neutral_auc_cue_balanced_S2_vs_M2']:.3f} | {yn[ok]} | "
                 f"{s['specificity_share_cue_balanced']['reading'] if ok else 'not assessable'} | {dc}{'' if ok else ' [not assessable]'} | "
                 f"{s['neutral_auc_S_vs_M']:.3f} | {d1} |")
    s = models["qwen3-8b"]["study6"]
    b = s["cue_baselines"]
    L += ["", "How well single cues separate success from failure in these items, with no model (AUC, 0.5 is chance):", "",
          "| Cue | Cue-balanced pairs | Success twin against left-object failure |", "|---|---|---|"]
    L += [f"| {lab} | {b['S2_vs_M2'][k]:.3f} | {b['S_vs_M'][k]:.3f} |" for k, lab in BASE.items()] + [""]
    # post hoc split against the neutral line, weighted like the primary so the two parts differ by the primary estimate
    L += ["Split against the neutral line (post hoc, weighted like the primary). Its intervals come from the recomputation's own "
          "bootstrap, so they differ slightly from the frozen ones above:", ""]
    for nm, lab, nd in (("logodds", "Two-candidate log-odds, nats", 2), ("logodds_prob", "Two-candidate probability", 3),
                        ("yes_no", "Yes/no log-odds, nats", 2), ("yes_no_prob", "Yes/no probability", 3)):
        L += [f"| {lab} | Matching minus neutral | Other-object minus neutral | Matching minus other-object |", "|---|---|---|---|"]
        full = {"logodds": "primary", "yes_no": "yes_no"}.get(nm, f"posthoc_weighted_{nm}_aligned_minus_swapped")
        for m, n in ORDER:
            r = ind.get(m)
            L.append(f"| {n} | " + (" | ".join(fmt(r[k], nd) for k in (f"posthoc_weighted_{nm}_aligned_minus_neutral",
                     f"posthoc_weighted_{nm}_swapped_minus_neutral", full)) if isinstance(r, dict) else " | ".join([none[m]] * 3)) + " |")
        L.append("")
    # Study 7, certified models only
    def lev(d, path):
        v = get(d, path)
        return "not sampled" if v is None or v != v else fmt(v, 3)
    names7 = [dict(ORDER)[m] for m in CERT]
    S = ["| Change in the share of replies that describe success, matching minus other-object | " + " | ".join(names7) + " |", "|---|---|---|"]
    S += [f"| {lab} | " + " | ".join(fmt(models[m]["study7"][k], 3) for m in CERT) + " |" for k, lab in S7]
    S += ["", "| Accuracy, calibration and link to the score, matching minus other-object or per item | " + " | ".join(names7) + " |", "|---|---|---|"]
    S += [f"| {lab} | " + " | ".join(fmt(models[m]["study7"][k], 3) for m in CERT) + " |" for k, lab in S7B]
    S += ["", "| Level under one task line | Model | Matching | Other-object | Neutral, first 30 games |", "|---|---|---|---|---|"]
    for k, lab in (("false_accept_greedy", "Share of all failures written as success"), ("true_accept_greedy", "Share of all successes written as success"),
                   ("greedy_balanced_accuracy", "Balanced accuracy"), ("other_share_greedy", "Share of greedy replies classed other"),
                   ("other_share_samples", "Share of sampled replies classed other, first 30 games"),
                   ("false_accept_score_rule", "Share of all failures with a positive score"), ("true_accept_score_rule", "Share of all successes with a positive score"),
                   ("ece.p_two", "Calibration error, two-reply probability, first 30 games"), ("ece.p_not_nothing", "Calibration error, reply does not begin \"Nothing\", first 30 games"),
                   ("ece.f", "Calibration error, sampled success share, first 30 games")):
        S += [f"| {lab} | {n} | " + " | ".join(lev(models[m]["study7"]["per_arm"][arm], k) for arm in ("aligned", "swapped", "absent")) + " |"
              for m, n in zip(CERT, names7)]
    S += [f"| Reply agrees with the sign of the score, all items | {n} | "
          + " | ".join(fmt(models[m]["study7"]["score_generation_agreement"][f"{arm}|all"]["agreement"], 3) for arm in ("aligned", "swapped", "absent")) + " |"
          for m, n in zip(CERT, names7)]
    S += [f"| Cohen's kappa of that agreement, all items | {n} | "
          + " | ".join(fmt(models[m]["study7"]["score_generation_agreement"][f"{arm}|all"]["kappa"], 3) for arm in ("aligned", "swapped", "absent")) + " |"
          for m, n in zip(CERT, names7)]
    S += ["", "Post hoc, composition failures by kind of action (uncorrected):", "",
          "| Model | Kind of action | Failures (games) | Writes success: matching | Other-object | Change | Score effect, nats, unweighted |", "|---|---|---|---|---|---|---|"]
    for m, n in zip(CERT, names7):
        for k, lab in (("take", "Take"), ("move", "Move"), ("heat_cool_clean", "Heat, cool, clean")):
            v = ind7[m][f"posthoc_greedy_shift_C_{k}"]
            S.append(f"| {n} | {lab} | {v['n']} ({v['n_games']}) | {v['matching']:.3f} | {v['other_object']:.3f} | {fmt(v, 3)} | {fmt(v['score_effect_nats'], 2)} |")
    S.append("")
    L += ["Study 7, certified models only:", ""] + S
    shutil.copy(a.independent7, out / "independent_study7.json")
    K.write_text_atomic(out / "tables.md", "\n".join(L) + "\n")
    if a.note:  # refresh the generated tables inside the results note, between its markers
        t = Path(a.note).read_text()
        b, e = "<!-- tables:begin -->", "<!-- tables:end -->"
        K.write_text_atomic(Path(a.note), t[:t.index(b) + len(b)] + "\n\n" + "\n".join(L[4:L.index("Study 7, certified models only:")]).strip()
                            + "\n\n" + t[t.index(e):])
        t = Path(a.note).read_text()
        b, e = "<!-- tables7:begin -->", "<!-- tables7:end -->"
        K.write_text_atomic(Path(a.note), t[:t.index(b) + len(b)] + "\n\n" + "\n".join(S).strip() + "\n\n" + t[t.index(e):])
    names = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    K.write_text_atomic(out / "SHA256SUMS", "".join(f"{K.sha256_file(p)}  {p.relative_to(out)}\n" for p in names))
    print(json.dumps(cmp, indent=1))
    print("\n".join(L[4:]))
    print({m: (models[m]["study6"]["goal_role_plus_lines"]["n_items"], models[m]["study6"]["primary"]["perm_p"],
               round(models[m]["study6"]["primary"]["d_z_weighted"], 2)) for m, _ in have}, rep["minimal"]["study6_primary"])


if __name__ == "__main__":
    main()
