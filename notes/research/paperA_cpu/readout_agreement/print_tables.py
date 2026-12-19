"""Markdown tables of the EXPLORATORY readout-agreement study, generated from metrics.json only.

Usage:
    python print_tables.py metrics.json                 # print every table
    python print_tables.py metrics.json --fill README.md # replace the text between
                                                         # <!-- BEGIN TABLE X --> and <!-- END TABLE X -->

Every column has an explicit header and every row is built from one metrics entry, so no
value can move to a neighbouring column. Intervals are game-clustered percentile 95%
bootstrap intervals as stored in metrics.json.
"""
import json
import re
import sys

NAMES = {
    "gemma4-31b-it": "Gemma-4-31B",
    "llama3.1-8b": "Llama-3.1-8B",
    "mistral-7b-v0.3": "Mistral-7B-v0.3",
    "olmo2-7b-instruct": "OLMo-2-7B-Instruct",
    "qwen3-8b": "Qwen3-8B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.8-27b": "Qwen3.8-27B",
}
DASH = "–"


def num(x, d=2):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    s = f"{x:.{d}f}"
    return s.replace("-", "−")


def ci(b, d=2):
    """estimate [lo, hi] from a bootstrap block."""
    if not isinstance(b, dict):
        return str(b)
    lo, hi = b["ci95"]
    return f"{num(b['estimate'], d)} [{num(lo, d)}, {num(hi, d)}]"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        assert len(r) == len(header), (header, r)
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def disp(k):
    return NAMES.get(k, k)


def t_a1(m):
    rows = []
    for k, v in m["part_A_crossmodel_4666"].items():
        r = v["recomputed"]
        if "metrics_json" in v:
            src = f"{v['metrics_json']['file']}, {v['metrics_json']['path']}"
        else:
            src = "size series (mean changes only; no input hashes)"
        rows.append([k, v["source_model_field"],
                     f"{num(r['yes_no_share'], 4)} [{num(r['yes_no_share_ci95'][0], 4)}, {num(r['yes_no_share_ci95'][1], 4)}]",
                     f"{num(r['two_candidate_std'], 4)} [{num(r['two_candidate_std_ci95'][0], 4)}, {num(r['two_candidate_std_ci95'][1], 4)}]",
                     src, "yes" if v["reproduced"]["exact_to_1e-9"] else "NO"])
    return table(["Checkpoint", "Run (model field)", "Yes/no item share [95% CI]",
                  "Standardized two-candidate effect [95% CI]", "Reproduced against",
                  "Equal to 1e-9"], rows)


def t_a2(m):
    rows = []
    for k, v in m["part_A_crossmodel_4666"].items():
        a = v["agreement"]
        rows.append([k, f"{a['n_items']} / {a['n_games']}", ci(a["change_spearman"]), ci(a["change_pearson"]),
                     ci(a["change_spearman_first_token_two_candidate"]), ci(a["change_within_game_rank_r"]),
                     ci(a["change_partial_spearman_given_both_swapped_levels"])])
    return table(["Checkpoint", "Items / games", "Spearman of the two changes",
                  "Pearson of the two changes", "Spearman, first-token two-candidate change",
                  "Within-game rank correlation", "Partial Spearman given both swapped-line levels"], rows)


def sign_cells(s):
    t = s["tie_excluded"]
    return [num(s["share_pos_x"]), num(s["share_pos_y"]),
            f"{num(s['agree'])} [{num(s['agree_ci95'][0])}, {num(s['agree_ci95'][1])}]", num(s["chance"]),
            f"{num(s['kappa'])} [{num(s['kappa_ci95'][0])}, {num(s['kappa_ci95'][1])}]",
            f"{num(s['pabak'])} [{num(s['pabak_ci95'][0])}, {num(s['pabak_ci95'][1])}]",
            f"{num(t['kappa'])} / {num(t['pabak'])} (n = {t['n_items']})", num(s["share_zero_x"], 3)]


SIGN_HDR = ["Moved share, yes/no", "Moved share, two-candidate", "Sign agreement [95% CI]",
            "Chance agreement", "Cohen's kappa [95% CI]", "PABAK [95% CI]",
            "Kappa / PABAK, exact zeros removed", "Exact-zero yes/no changes"]


def t_a3(m):
    rows = [[k] + sign_cells(v["agreement"]["sign"]) for k, v in m["part_A_crossmodel_4666"].items()]
    return table(["Checkpoint"] + SIGN_HDR, rows)


def floor_cells(f):
    above = f["change_spearman_yes_no_above_floor"]
    above = ci(above) if isinstance(above, dict) else f"not estimable ({f['n_items_yes_no_above_floor']} items)"
    return [num(f["share_yes_no_swapped_log_odds_below_floor"], 3), num(f["median_yes_no_swapped_log_odds"], 1),
            num(f["share_abs_yes_probability_change_below_0.01"], 3),
            num(f["share_abs_two_candidate_probability_change_below_0.01"], 3),
            f"{f['min_nonzero_abs_yes_no_change']:.2g}", above]


FLOOR_HDR = ["Share of swapped-line yes/no log-odds below −10 nats", "Median swapped-line yes/no log-odds (nats)",
             "Share with yes-probability change below 0.01", "Share with two-candidate probability change below 0.01",
             "Smallest nonzero yes/no change (nats)", "Spearman of the two changes, items above −10 nats"]


def t_a4(m):
    rows = []
    for k, v in m["part_A_crossmodel_4666"].items():
        a = v["agreement"]
        rows.append([k, ci(a["swapped_level_spearman"]), ci(a["neutral_level_spearman"])]
                    + floor_cells(a["yes_no_floor_and_resolution"]))
    return table(["Checkpoint", "Spearman of levels, swapped line", "Spearman of levels, neutral line"] + FLOOR_HDR, rows)


def t_b(m):
    rows = []
    A = m["part_A_crossmodel_4666"]
    for k, v in m["part_B_numerical_reproducibility_upper_bound"].items():
        rep = v["other_environment_reproduction"]
        ok = rep["reproduced"]["exact_to_1e-9"] if isinstance(rep, dict) else rep
        rows.append([k, f"{A[k]['source_model_field']} / {v['other_environment_model_field']}",
                     "yes" if ok is True else str(ok),
                     ci(v["yes_no_change_spearman_across_environments"]),
                     ci(v["two_candidate_change_spearman_across_environments"]),
                     ci(A[k]["agreement"]["change_spearman"]), ci(v["cross_readout_change_spearman_second_environment"]),
                     num(v["median_abs_difference_yes_no_change_across_environments"], 3),
                     num(v["median_abs_difference_two_candidate_change_across_environments"], 3)])
    return table(["Checkpoint", "Part A run / other-environment run", "Other run equals its metrics JSON",
                  "Yes/no change, Spearman across environments", "Two-candidate change, Spearman across environments",
                  "Cross-readout Spearman, part A run", "Cross-readout Spearman, other run",
                  "Median absolute difference, yes/no change (nats)",
                  "Median absolute difference, two-candidate change (nats)"], rows)


def t_readouts(part):
    rows = []
    for k, v in part.items():
        a = v["readouts"]
        rows.append([disp(k), f"{a['n_items']} / {a['n_games']}", ci(a["change_spearman"]),
                     ci(a["change_within_game_rank_r"]), ci(a["change_partial_spearman_given_both_swapped_levels"]),
                     ci(a["swapped_level_spearman"]), ci(a["neutral_level_spearman"])])
    return table(["Model", "Items / games", "Spearman of the two changes", "Within-game rank correlation",
                  "Partial Spearman given both swapped-line levels", "Spearman of levels, swapped line",
                  "Spearman of levels, neutral line"], rows)


def t_sign(part):
    rows = [[disp(k)] + sign_cells(v["readouts"]["sign"]) for k, v in part.items()]
    return table(["Model"] + SIGN_HDR, rows)


def t_floor(part):
    rows = [[disp(k)] + floor_cells(v["readouts"]["yes_no_floor_and_resolution"]) for k, v in part.items()]
    return table(["Model"] + FLOOR_HDR, rows)


def t_gen(part):
    rows = []
    for k, v in part.items():
        g = v["generation"]
        if not isinstance(g, dict):
            rows.append([disp(k), g] + [DASH] * 7)
            continue
        rows.append([disp(k), "assessable",
                     f"{g['n_flip_to_written_success']} / {g['n_could_flip_to_success']}",
                     str(g["n_flip_to_written_failure"]),
                     ci(g["two_candidate_change_vs_written_change_spearman"]),
                     ci(g["yes_no_change_vs_written_change_spearman"]),
                     f"{ci(g['two_candidate_change_auc_for_flip_to_success_unconditional'])}; {ci(g['two_candidate_change_auc_for_flip_to_success_among_could_flip'])}",
                     f"{ci(g['yes_no_change_auc_for_flip_to_success_unconditional'])}; {ci(g['yes_no_change_auc_for_flip_to_success_among_could_flip'])}",
                     f"{ci(g['two_candidate_swapped_level_auc_for_written_success'])}; {ci(g['yes_no_swapped_level_auc_for_written_success'])}"])
    return table(["Model", "Generations", "Flips to written success / items that could flip",
                  "Flips to written failure", "Spearman, two-candidate change vs written change",
                  "Spearman, yes/no change vs written change",
                  "AUC of two-candidate change for a flip: all items; items that could flip",
                  "AUC of yes/no change for a flip: all items; items that could flip",
                  "AUC of swapped-line level for a written success: two-candidate; yes/no"], rows)


def t_e1(m):
    E = m["part_E_cross_rendering_reliability"]
    rows = []
    for k, v in E["models"].items():
        h = v["cells"]["pos_head"]
        rg = v["range_over_gated_cells"]
        rows.append([disp(k), v["n_gated_cells"], ", ".join(c for c, h in v["cells"].items() if isinstance(h, dict)),
                     ci(h["cross_readout_spearman_reference"]), ci(h["yes_no_retest_spearman"]),
                     ci(h["two_candidate_retest_spearman"]), ci(h["disattenuated_cross_readout"]),
                     ci(h["disattenuated_cross_readout_cross_rendering_numerator"]),
                     f"{num(rg['yes_no_retest_spearman'][0])} to {num(rg['yes_no_retest_spearman'][1])}",
                     f"{num(rg['two_candidate_retest_spearman'][0])} to {num(rg['two_candidate_retest_spearman'][1])}"])
    return table(["Model", "Number of gated cells", "Gated cells", "Cross-readout Spearman, reference rendering",
                  "Yes/no retest, head cell", "Two-candidate retest, head cell",
                  "Disattenuated cross-readout, head cell", "Cross-rendering-numerator variant, head cell",
                  "Yes/no retest, range over gated cells", "Two-candidate retest, range over gated cells"], rows)


def t_e2(m):
    E = m["part_E_cross_rendering_reliability"]
    rows = []
    for k, v in E["models"].items():
        for c, h in v["cells"].items():
            if not isinstance(h, dict):
                rows.append([disp(k), c, h] + [DASH] * 6)
                continue
            rows.append([disp(k), c, f"{h['n_items']} / {h['n_games']}", ci(h["yes_no_retest_spearman"]),
                         ci(h["two_candidate_retest_spearman"]), ci(h["cross_readout_spearman_other"]),
                         ci(h["cross_readout_spearman_cross_rendering"]), ci(h["disattenuated_cross_readout"]),
                         ci(h["disattenuated_cross_readout_cross_rendering_numerator"])])
    return table(["Model", "Other rendering", "Items / games", "Yes/no retest", "Two-candidate retest",
                  "Cross-readout Spearman, other rendering", "Cross-readout Spearman, across renderings",
                  "Disattenuated cross-readout", "Cross-rendering-numerator variant"], rows)


def t_partial(m):
    rows = []
    for part, label in [("A", "A (4,666 settled failures)"), ("C", "C (548 fresh-game failures)"),
                        ("D", "D (format study, reference rendering)")]:
        s = m["summaries"][part]
        for k, (raw, par) in s["rows_partial_below_raw"].items():
            rows.append([label, disp(k), num(raw), num(par)])
    return table(["Part", "Row", "Spearman of the two changes", "Partial Spearman given both swapped-line levels"], rows)


TABLES = {
    "A1": t_a1, "A2": t_a2, "A3": t_a3, "A4": t_a4, "B": t_b,
    "C1": lambda m: t_readouts(m["part_C_replication548"]), "C2": lambda m: t_sign(m["part_C_replication548"]),
    "C3": lambda m: t_floor(m["part_C_replication548"]), "C4": lambda m: t_gen(m["part_C_replication548"]),
    "D1": lambda m: t_readouts(m["part_D_generation_formats_ref"]),
    "D2": lambda m: t_sign(m["part_D_generation_formats_ref"]),
    "D3": lambda m: t_floor(m["part_D_generation_formats_ref"]),
    "D4": lambda m: t_gen(m["part_D_generation_formats_ref"]),
    "E1": t_e1, "E2": t_e2, "PARTIAL": t_partial,
}


def main():
    m = json.load(open(sys.argv[1]))
    out = {k: f(m) for k, f in TABLES.items()}
    if "--fill" in sys.argv:
        path = sys.argv[sys.argv.index("--fill") + 1]
        text = open(path).read()
        for k, t in out.items():
            pat = re.compile(rf"(<!-- BEGIN TABLE {k} -->\n)(?:.*?\n)?(<!-- END TABLE {k} -->)", re.S)
            text, n = pat.subn(lambda mm: mm.group(1) + t + "\n" + mm.group(2), text)
            if n != 1:
                sys.exit(f"marker for table {k} found {n} times")
        open(path, "w").write(text)
        print(f"filled {len(out)} tables in {path}")
    else:
        for k, t in out.items():
            print(f"### {k}\n{t}\n")


if __name__ == "__main__":
    main()
