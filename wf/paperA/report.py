"""A plain-text summary of the metrics file (the metrics JSON is the record; this only formats it)."""
from __future__ import annotations

import json


def _f(x) -> str:
    if isinstance(x, (int, float)):
        return "nan" if x != x else f"{x:.3f}"
    if isinstance(x, list) and len(x) == 2:
        return f"[{_f(x[0])}, {_f(x[1])}]"
    return str(x)


def _row(name: str, e: dict | None) -> str:
    if not isinstance(e, dict):
        return f"| {name} | {e} | | |"
    return f"| {name} | {_f(e.get('estimate'))} | {_f(e.get('ci'))} | {e.get('n_items', e.get('n', e.get('n_pairs', '')))} |"


S6_ROWS = ("primary", "primary_unweighted", "primary_first_token", "yes_no", "step0", "later_steps",
           "settled_successes_S_S2", "specificity_cue_balanced_M2_minus_S2", "specificity_M_minus_S",
           "goal_minus_irrelevant_failure", "goal_minus_irrelevant_twin", "goal_role_plus_lines", "mention_part",
           "aligned_minus_neutral", "swapped_minus_neutral", "real_minus_assigned", "probability_shift",
           "sign_change_toward_success")
S7_ROWS = ("greedy_shift_C", "greedy_shift_settled_successes_S_S2", "greedy_shift_cue_balanced_failures_M2",
           "sampled_shift_C_validity", "greedy_accuracy_aligned_minus_swapped", "brier_aligned_minus_swapped_f",
           "decision_accuracy_aligned_minus_swapped", "linkage_spearman_dL_dgreedy", "linkage_auc_dL_flip_to_success",
           "linkage_spearman_dL_dsampled", "realised_ratio_dsampled_over_dscore")


def render(rep: dict) -> str:
    out = [f"# Paper A, ALFWorld studies 6 and 7: analysis ({rep['tier']} tier)", "",
           f"Items: {json.dumps(rep['items'])}. Parser certified: {rep['parser_certified']}.", "",
           "## Study 6 primary (composition-weighted aligned minus swapped, RQ2's rule)", "",
           "```", json.dumps(rep["study6_primary"], indent=1, default=str), "```", "",
           "## Study 7 primary", "", "```", json.dumps(rep["study7_primary"], indent=1, default=str), "```", ""]
    for tag, m in rep["models"].items():
        out += [f"## {tag}", "", f"Gate: {json.dumps((m.get('gate') or {}).get('scoring'), default=str)}", ""]
        s6, s7 = m.get("study6"), m.get("study7")
        if isinstance(s6, dict):
            out += ["| Study 6 | estimate | 95% CI | n |", "|---|---|---|---|"] + [_row(k, s6.get(k)) for k in S6_ROWS]
            out += [""]
        if isinstance(s7, dict):
            out += ["| Study 7 | estimate | 95% CI | n |", "|---|---|---|---|"] + [_row(k, s7.get(k)) for k in S7_ROWS]
            out += [""]
        elif s7:
            out += [f"Study 7: {s7}", ""]
    return "\n".join(out) + "\n"
