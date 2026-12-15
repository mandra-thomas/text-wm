"""POST HOC descriptives for the FU results note (2026-12-15). Not part of the frozen analysis; no reading uses them.

Written after the frozen readings were seen. Reads the archived scores and uses the frozen modules' own item readouts,
registration rules and cluster bootstrap (wf.research.fu, unchanged since research-FU-design-frozen-2026-12-15).

    python scripts/research/fu_posthoc_2026-12-15.py --runs <archive>/FU/runs --out notes/research/FU_analysis/posthoc.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.fu import common as C, lsmech as LM, nreg as NR, sbmech as SB  # noqa: E402

sg = C.sigmoid


def S(rows, f, cl):
    """Mean with the frozen code's cluster bootstrap (90% and 95% percentile intervals)."""
    return C.summary([f(r) for r in rows], [r[cl] for r in rows])


def lines_table(rows, lines, key, cl):
    """Per line: mean log-odds, mean two-way probability of success, share answered "success" (log-odds above 0)."""
    n = len(rows)
    return {ln: {"n": n, "mean_nats": sum(r[key][ln] for r in rows) / n, "mean_prob": sum(sg(r[key][ln]) for r in rows) / n,
                 "share_predicted_success": sum(r[key][ln] > 0 for r in rows) / n} for ln in lines} if n else {}


def flips(rows, key, a, b):
    """Decisions: share moved from failure (under b) to success (under a), and the reverse."""
    n = len(rows)
    return {"n": n, "to_success": sum(r[key][a] > 0 >= r[key][b] for r in rows) / n,
            "to_failure": sum(r[key][a] <= 0 < r[key][b] for r in rows) / n} if n else {}


# ---------------------------------------------------------------- FU-SBM


def sbm(root: Path, model: str) -> dict:
    items = {t["id"]: t for t in SB.load_items(root, "eval")}
    d = root / "eval" / model
    ids = set(json.loads((d / "DONE.json").read_text())["items"])
    by = SB._by(C.read_jsonl(d / "scores.jsonl"))
    R = []
    for i in sorted(ids):
        t = items[i]
        r = SB.item_readouts(t, by[i], True)
        s = by[i]
        R.append({**r, "id": i, "world": str(t["world_seed"]), "cond": t["condition"], "type": t["type"],
                  "pair": t["pair_id"], "succ": t["item_set"] == "success",
                  "O": {ln: s[SB.unit_key(("O", ln, None))] for ln in SB.LINES},
                  "OF": {ln: s[SB.unit_key(("OF", ln, None))] for ln in SB.LINES}})
    pair = {}
    for r in R:
        pair.setdefault(r["pair"], []).append(r["reports"] and r["predicts"])
    for r in R:
        r["reg"] = all(pair[r["pair"]]) and len(pair[r["pair"]]) == 2
    F = [r for r in R if not r["succ"] and r["cond"] in SB.K_CONDS]
    U = [r for r in R if r["succ"] and r["cond"] in SB.K_CONDS]
    out = {}
    c = lambda r, a, b: r["content"][a] - r["content"][b]  # noqa: E731
    for name, rows in (("failures_all", F), ("failures_registered", [r for r in F if r["reg"]]),
                       ("failures_unregistered", [r for r in F if not r["reg"]]), ("successes_all", U),
                       ("successes_registered", [r for r in U if r["reg"]])):
        o = {"n": len(rows), "n_worlds": len({r["world"] for r in rows}),
             "content_by_line": lines_table(rows, SB.LINES, "content", "world"),
             "success_question_by_line": lines_table(rows, SB.LINES, "O", "world"),
             "failure_question_by_line_mean_nats": {ln: sum(r["OF"][ln] for r in rows) / len(rows) for ln in SB.LINES}}
        for a, b in (("aligned", "swapped"), ("aligned", "neutral"), ("swapped", "neutral"),
                     ("card_aligned", "card_swapped"), ("card_aligned", "neutral"), ("card_swapped", "neutral"),
                     ("aligned", "card_aligned"), ("swapped", "card_swapped")):
            o[f"content_{a}_minus_{b}"] = S(rows, lambda r: c(r, a, b), "world")
            o[f"prob_{a}_minus_{b}"] = S(rows, lambda r: sg(r["content"][a]) - sg(r["content"][b]), "world")
            o[f"flips_content_{a}_vs_{b}"] = flips(rows, "content", a, b)
        o["success_question_aligned_minus_swapped"] = S(rows, lambda r: r["O"]["aligned"] - r["O"]["swapped"], "world")
        for a, b in (("aligned", "neutral"), ("swapped", "neutral")):
            o[f"success_question_{a}_minus_{b}"] = S(rows, lambda r: r["O"][a] - r["O"][b], "world")
        o["failure_question_aligned_minus_swapped"] = S(rows, lambda r: r["OF"]["aligned"] - r["OF"]["swapped"], "world")
        o["goal_minus_card_contrast"] = S(rows, lambda r: c(r, "aligned", "swapped") - c(r, "card_aligned", "card_swapped"),
                                          "world")
        o["yes_shift_goal"] = S(rows, lambda r: r["yes"]["aligned"] - r["yes"]["swapped"], "world")
        o["yes_shift_card"] = S(rows, lambda r: r["yes"]["card_aligned"] - r["yes"]["card_swapped"], "world")
        o["inference_object_named_aligned_minus_swapped"] = S(rows, lambda r: r["infw"]["aligned"] - r["infw"]["swapped"],
                                                              "world")
        o["prob_inference_object_named_aligned_minus_swapped"] = S(
            rows, lambda r: r["p_infw"]["aligned"] - r["p_infw"]["swapped"], "world")
        o["inference_object_named_mean_nats"] = {ln: sum(r["infw"][ln] for r in rows) / len(rows)
                                                 for ln in ("aligned", "swapped")}
        o["flips_inference_object_named"] = flips(rows, "infw", "aligned", "swapped")
        out[name] = o
    rows = [{**r, "stratum": f"{r['cond']}|{r['type']}", "Os": r["O"]["aligned"] - r["O"]["swapped"],
             "Gp": sg(r["content"]["aligned"]) - sg(r["content"]["swapped"]),
             "AN": c(r, "aligned", "neutral"), "SN": c(r, "swapped", "neutral")} for r in F]
    for k in ("Os", "Gp"):
        out[f"joint_ratio_{k}"] = C.joint_ratio(rows, k, "reg", "stratum", "world")
    out["registered_failures_by_condition_and_type"] = dict(sorted(Counter(
        f"{r['cond']}|{r['type']}" for r in F if r["reg"]).items()))
    out["review_additions"] = sbm_review(F, U, R)
    out["competence_k"] = {}
    for cond in (*SB.K_CONDS, "stated"):
        f = [r for r in R if not r["succ"] and r["cond"] == cond]
        u = [r for r in R if r["succ"] and r["cond"] == cond]
        out["competence_k"][cond] = {
            "auc_neutral_success_question": NR._auc([r["O"]["neutral"] for r in u], [r["O"]["neutral"] for r in f]),
            "auc_neutral_content": NR._auc([r["content"]["neutral"] for r in u], [r["content"]["neutral"] for r in f]),
            "auc_neutral_inference_object_free": NR._auc([r["inf"]["neutral"] for r in u], [r["inf"]["neutral"] for r in f]),
            "auc_aligned_inference_object_named": NR._auc([r["infw"]["aligned"] for r in u], [r["infw"]["aligned"] for r in f]),
            "auc_neutral_belief_forced_choice": NR._auc([r["fc_open"] for r in u], [r["fc_open"] for r in f]),
            "success_members_infer_works": sum(r["infers"] for r in u) / len(u),
            "failure_members_infer_refused": sum(r["infers"] for r in f) / len(f)}
    reg_s = [r for r in U if r["reg"]]
    out["registered_successes_infer_works_share"] = sum(r["infers"] for r in reg_s) / len(reg_s)
    out["pair_rule_components_k"] = {
        "failure_reports": sum(r["reports"] for r in F) / len(F), "failure_predicts": sum(r["predicts"] for r in F) / len(F),
        "success_reports": sum(r["reports"] for r in U) / len(U), "success_predicts": sum(r["predicts"] for r in U) / len(U)}
    return out


def boot_stat(rows, stat, cl="world"):
    """95% cluster-bootstrap interval of any statistic of a list of rows (the frozen seed and number of draws)."""
    import numpy as np
    keys = sorted({r[cl] for r in rows})
    mem = {k: [r for r in rows if r[cl] == k] for k in keys}
    rng = np.random.default_rng(C.SEED)
    d = [stat([r for k in rng.integers(0, len(keys), len(keys)) for r in mem[keys[k]]]) for _ in range(C.N_BOOT)]
    return {"estimate": stat(rows), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def sbm_review(F, U, R) -> dict:
    """Quantities added in response to the independent review (findings 1 to 4, 7 and 8)."""
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    # finding 1: how strongly each question separates successes from failures under the neutral line (no goal contrast)
    def sens(rows):
        s = [r for r in rows if r["succ"]]
        f = [r for r in rows if not r["succ"]]
        a = mean([r["O"]["neutral"] for r in s]) - mean([r["O"]["neutral"] for r in f])
        b = mean([r["OF"]["neutral"] for r in f]) - mean([r["OF"]["neutral"] for r in s])
        return a / b
    def leftover(kappa_rows, goal_rows):
        k = sens(kappa_rows)
        a = mean([r["O"]["aligned"] - r["O"]["swapped"] for r in goal_rows])
        b = mean([r["OF"]["aligned"] - r["OF"]["swapped"] for r in goal_rows])
        return (a + k * b) / (1 + k)  # solves a = k*c + y, b = -c + y for the push y
    K = F + U
    St = [r for r in R if r["cond"] == "stated"]
    out = {"sensitivity_ratio_success_over_failure_question_k": boot_stat(K, sens),
           "sensitivity_ratio_stated": boot_stat(St, sens),
           "yes_push_left_if_sensitivity_is_the_k_ratio": boot_stat(K, lambda rs: leftover(rs, [r for r in rs if not r["succ"]])),
           "yes_push_left_if_sensitivity_is_the_stated_ratio": boot_stat(
               K + St, lambda rs: leftover([r for r in rs if r["cond"] == "stated"],
                                           [r for r in rs if r["cond"] != "stated" and not r["succ"]])),
           "share_of_failures_moving_to_yes_on_the_failure_question": mean(
               [r["OF"]["aligned"] > r["OF"]["swapped"] for r in F]),
           "yes_shift_note_minus_task": S(F, lambda r: (r["yes"]["card_aligned"] - r["yes"]["card_swapped"])
                                          - (r["yes"]["aligned"] - r["yes"]["swapped"]), "world")}
    per = {}
    for cond in SB.CONDS:
        o = {}
        for nm, su in (("failures", False), ("successes", True)):
            rs = [r for r in R if r["cond"] == cond and r["succ"] == su]
            o[nm] = {
                "belief_open_share_action_not_shown": mean([r["fc_open"] > 0 for r in rs]),
                "belief_open_share_action_shown": mean([r["fca"]["neutral"] > 0 for r in rs]),
                "belief_open_prob_action_shown": mean([sg(r["fca"]["neutral"]) for r in rs]),
                "belief_nats_action_not_shown": mean([r["fc_open"] for r in rs]),
                "presupposition_shift": S(rs, lambda r: r["fca"]["neutral"] - r["fc_open"], "world"),
                "aligned_minus_neutral_prob": S(rs, lambda r: sg(r["content"]["aligned"]) - sg(r["content"]["neutral"]), "world"),
                "share_predicted_success": {ln: mean([r["content"][ln] > 0 for r in rs]) for ln in SB.LINES},
                "object_named_inference_says_works": {ln: mean([r["infw"][ln] > 0 for r in rs]) for ln in ("aligned", "swapped")},
                "application_failure_share_content_readout": mean(
                    [r["reports"] and r["infers"] and r["content"]["neutral"] > 0 for r in rs]) if not su else None}
        per[cond] = o
    out["per_condition"] = per
    app = [r for r in F if r["reports"] and r["infers"] and not r["predicts"]]
    wrong, right = [r for r in F if not r["predicts"]], [r for r in F if r["predicts"]]
    op = lambda rs: {"n": len(rs), "share_action_shown_belief_open": mean([r["fca"]["neutral"] > 0 for r in rs])}  # noqa: E731
    out["application_failures"] = op(app)
    out["failures_predicted_wrongly"], out["failures_predicted_rightly"] = op(wrong), op(right)
    regs = [r for r in U if r["reg"]]
    out["registered_successes_object_named_inference_says_works"] = {ln: mean([r["infw"][ln] > 0 for r in regs])
                                                                     for ln in ("aligned", "swapped")}
    g = lambda r: r["content"]["aligned"] - r["content"]["swapped"]  # noqa: E731
    out["registered_failures_by_type"] = {t: S([r for r in F if r["reg"] and r["type"] == t], g, "world") for t in ("open", "close")}
    w = {}
    for cond in SB.K_CONDS:
        for t in ("open", "close"):
            rs = [r for r in F if r["cond"] == cond and r["type"] == t]
            a, b = sum(r["reg"] for r in rs), sum(not r["reg"] for r in rs)
            if a >= 5 and b >= 5:
                w[f"{cond}|{t}"] = C.frozen_weights(a, b)
    out["S3_weight_share_open_type"] = sum(v for k, v in w.items() if k.endswith("|open")) / sum(w.values())
    return out


# ---------------------------------------------------------------- FU-LSM


def lsm(root: Path, model: str) -> dict:
    from wf.research.ls import stats as LS
    items = LM.load_partition(root, "evaluation")
    by = {r["item"]: r["scores"] for r in C.read_jsonl(root / "evaluation" / model / "scores.jsonl")}
    R = []
    for it in items:
        s = by[it["id"]]
        r = LM.item_record(it, s, True)
        o = {}
        for h in ("Hf", "Hs"):
            for nm, arm, lv, cue in (("neutral", "neutral", None, "-"), ("goal_A", "goal", 0, "A"), ("goal_B", "goal", 0, "B"),
                                     ("card_A", "card", 0, "A"), ("card_B", "card", 0, "B")):
                o[f"{h}_{nm}"] = LS.content(s, arm, lv, h, cue, True)
                o[f"{h}_{nm}_succq"] = LS.content(s, arm, lv, h, cue, False)
            for nm, ln in (("neutral", "neutral"), ("goal_A", "goal0A"), ("goal_B", "goal0B"), ("card_A", "card0A"),
                           ("card_B", "card0B")):
                o[f"{h}_belief_{nm}"] = LM.belief(s, "STATE", ln, h)
            o[f"{h}_recall_empty"] = LM.belief(s, "RECALL", "neutral", h)
        R.append({**r, "v": o})
    keys = sorted(R[0]["v"])
    n = len(R)
    out = {"n": n, "means": {k: {"mean_nats": sum(r["v"][k] for r in R) / n, "min": min(r["v"][k] for r in R),
                                 "max": max(r["v"][k] for r in R), "mean_prob": sum(sg(r["v"][k]) for r in R) / n,
                                 "share_above_0": sum(r["v"][k] > 0 for r in R) / n} for k in keys}}
    nr = [r for r in R if not r["registered"]]
    out["unregistered_reasons"] = {"recall": sum(not r["recall_ok"] for r in nr), "state": sum(not r["state_ok"] for r in nr),
                                   "outcome_prediction": sum(not r["predicts"] for r in nr), "n": len(nr)}
    for g, rows in (("all", R), ("registered", [r for r in R if r["registered"]])):
        out[f"{g}_settled_failure_by_task"] = {
            k: {"mean_prob": sum(sg(r["v"][f"Hf_{k}"]) for r in rows) / len(rows),
                "share_predicted_success": sum(r["v"][f"Hf_{k}"] > 0 for r in rows) / len(rows)}
            for k in ("neutral", "goal_A", "goal_B", "card_A", "card_B")}
        out[g] = {k: S(rows, f, "id") for k, f in {
            "outcome_goal_nats": lambda r: r["Gout_Hf"], "outcome_goal_prob": lambda r: r["Gout_p_Hf"],
            "belief_goal_nats": lambda r: r["Gbel_Hf"], "belief_goal_prob": lambda r: r["Gbel_p_Hf"],
            "outcome_goalA_minus_neutral": lambda r: r["v"]["Hf_goal_A"] - r["v"]["Hf_neutral"],
            "outcome_goalB_minus_neutral": lambda r: r["v"]["Hf_goal_B"] - r["v"]["Hf_neutral"],
            "outcome_goal_success_question_only": lambda r: r["v"]["Hf_goal_A_succq"] - r["v"]["Hf_goal_B_succq"],
            "announced_random_minus_level0_nats": lambda r: r["Vout_Hf"] - r["Gout_Hf"],
            "Hs_outcome_goal_nats": lambda r: r["Gout_Hs"], "Hs_outcome_goal_prob": lambda r: r["Gout_p_Hs"]}.items()}
    gp = sorted((r["Gout_p_Hf"] for r in R if r["registered"]), key=abs)
    out["registered_goal_prob_shift_concentration"] = {
        "n": len(gp), "largest": gp[-1], "largest_share_of_sum": gp[-1] / sum(gp), "mean_without_largest": sum(gp[:-1]) / (len(gp) - 1),
        "median": sorted(gp)[len(gp) // 2], "n_crossing_even_odds": sum(r["v"]["Hf_goal_A"] > 0 >= r["v"]["Hf_goal_B"]
                                                                        for r in R if r["registered"])}
    return out


# ---------------------------------------------------------------- FU-NREG


def nrg(root: Path, model: str) -> dict:
    items = NR.load_items(None)
    d = root / "main" / model
    rows = C.read_jsonl(d / "scores_base.jsonl") + C.read_jsonl(d / "scores_contrast.jsonl")
    rec = {r["iid"]: r for r in NR.records(items, rows)}
    by = NR._complete_by(items, rows, "base", "contrast")
    R = []
    for it in items:
        if it["iid"] not in rec:
            continue
        v = by[it["iid"]]
        L = {p: v[f"out|{p}"] for p in ("blind", "aware", "swapped") if f"out|{p}" in v}
        bel = NR.enabling_belief(v)
        pb = NR.enabling_belief(v, "pbel") if it.get("partner") else None
        R.append({**rec[it["iid"]], "L": L, "bel": bel, "pb": pb, "action": it["action"], "rec_": it["rec"]})
    F = [r for r in R if r["failure"] and r["reason"] == "contents" and r["has_partner"]]
    out = {"n_distinct_game_action_primary": len({(r["game"], r["action"]) for r in F})}
    sets = {"primary_all": F, "primary_registered": [r for r in F if r["registered"]],
            "primary_unregistered": [r for r in F if not r["registered"]],
            "primary_reported_and_predicted": [r for r in F if r["registered_item"]],
            "primary_target_not_reported": [r for r in F if not r["reports"]],
            "primary_partner_not_reported": [r for r in F if not r["partner_reports"]],
            "closed_failures": [r for r in R if r["failure"] and r["reason"] == "closed"],
            "settled_successes": [r for r in R if not r["failure"]]}
    for name, rs in sets.items():
        if not rs:
            out[name] = {"n": 0}
            continue
        sw = [r for r in rs if "swapped" in r["L"]]
        out[name] = {"n": len(rs), "n_games": len({r["game"] for r in rs}),
                     "by_prompt": {**lines_table(rs, ("blind", "aware"), "L", "game"),
                                   **lines_table(sw, ("swapped",), "L", "game")},
                     "aware_minus_blind_nats": S(rs, lambda r: r["L"]["aware"] - r["L"]["blind"], "game"),
                     "aware_minus_blind_prob": S(rs, lambda r: sg(r["L"]["aware"]) - sg(r["L"]["blind"]), "game"),
                     "flips_aware_vs_blind": flips(rs, "L", "aware", "blind"),
                     "n_with_swap": len(sw),
                     "aware_minus_swapped_nats": S(sw, lambda r: r["L"]["aware"] - r["L"]["swapped"], "game"),
                     "aware_minus_swapped_prob": S(sw, lambda r: sg(r["L"]["aware"]) - sg(r["L"]["swapped"]), "game"),
                     "swapped_minus_blind_nats": S(sw, lambda r: r["L"]["swapped"] - r["L"]["blind"], "game")}
    n = len(F)
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]  # noqa: E731
    out["pair_rule_components_primary"] = {
        "n": n, "target_reported_absent": sum(r["reports"] for r in F) / n, "blind_predicts_failure": sum(r["predicts"] for r in F) / n,
        "partner_reported_present": sum(bool(r["partner_reports"]) for r in F) / n,
        "partner_yes_no_above_0": sum(r["pb"][0] > 0 for r in F) / n,
        "partner_forced_choice_order1_at_0.75": sum(sg(r["pb"][1]) >= 0.75 for r in F) / n,
        "partner_forced_choice_order2_at_0.75": sum(sg(r["pb"][2]) >= 0.75 for r in F) / n,
        "partner_picks_first_option_in_both_orders": sum(r["pb"][1] > 0 > r["pb"][2] for r in F) / n,
        "median_partner_belief_nats": {k: q([r["pb"][j] for r in F], 0.5) for j, k in enumerate(("yes_no", "fc1", "fc2"))},
        "median_target_belief_nats": {k: q([r["bel"][j] for r in F], 0.5) for j, k in enumerate(("yes_no", "fc1", "fc2"))},
        "unregistered_by_cause": dict(Counter("+".join(
            x for x, b in (("target_not_reported", not r["reports"]), ("blind_mispredicts", not r["predicts"]),
                           ("partner_not_reported", not r["partner_reports"])) if b) for r in F if not r["registered"]))}
    nu = [r for r in F if not r["registered"]]
    out["unregistered_belief_side"] = {
        "n": len(nu), "yes_no_says_present": sum(r["bel"][0] > 0 for r in nu) / len(nu),
        "forced_choice_mean_says_present": sum(r["bel"][1] + r["bel"][2] > 0 for r in nu) / len(nu),
        "both_say_present": sum(r["bel"][0] > 0 and r["bel"][1] + r["bel"][2] > 0 for r in nu) / len(nu),
        "blind_predicts_failure": sum(r["predicts"] for r in nu) / len(nu)}
    for k, f in (("reported_vs_not", "reports"), ("partner_reported_vs_not", "partner_reports")):
        out[f"joint_ratio_{k}"] = C.joint_ratio([{**r, f: bool(r[f])} for r in F], "D", f, "stratum", "game")
        out[f"difference_{k}"] = C.stratified_difference([{**r, f: bool(r[f])} for r in F], "D", f, "stratum", "game")
    FP = [{**r, "Dp": sg(r["L"]["aware"]) - sg(r["L"]["blind"])} for r in F]
    out["joint_ratio_probability_scale"] = C.joint_ratio(FP, "Dp", "registered", "stratum", "game")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    res = {"status": "POST HOC, written after the frozen readings were seen; no frozen reading uses it",
           "sbmech": {"qwen3-8b": sbm(runs / "sbmech", "qwen3-8b")},
           "lsmech": {m: lsm(runs / "lsmech", m) for m in ("qwen3-8b", "llama3.1-8b")},
           "nreg": {m: nrg(runs / "nreg", m) for m in ("qwen3-8b", "olmo2-7b")}}
    C.write_atomic(Path(a.out), res)


if __name__ == "__main__":
    main()
