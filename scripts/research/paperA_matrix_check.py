"""Check the numbers quoted in notes/research/paperA_evidence_matrix.md against committed metrics files.

Each row names a commit, a JSON file, the path of one value in it, and the number as the note prints it. The script
reads the file with `git show COMMIT:FILE` (no checkout, no model, no network), and fails if a value differs from the
printed one by more than half a unit in the last printed digit. Run it from anywhere inside the repository:

    python scripts/research/paperA_matrix_check.py

It covers the numbers that have a committed machine-readable source. Numbers the note takes from prose only are listed
in the note's section 10.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

R = "notes/research/"
SRC = {  # key: (commit, file)
    "LS": ("573a78c", R + "LS_analysis/analysis_preferred/metrics.json"),
    "PA-SB": ("76c9a58", R + "PA_SB_analysis/metrics.json"),
    "natcons": ("8d1fac4", R + "natcons_analysis/analysis_main/decision.json"),
    "HC-alf": ("3688824", R + "hc_analysis/hc_alf_metrics.json"),
    "HC-house": ("3688824", R + "hc_analysis/hc_house_metrics.json"),
    "HC-null": ("3688824", R + "hc_analysis/hc_house_null_metrics.json"),
    "DR3p": ("bc9a32a", R + "DR3p_analysis/DR3p_metrics.json"),
    "W8LM": ("6c4a114", R + "W8LM_analysis/metrics.json"),
    "W8b": ("89ee91c", R + "W8b_analysis/metrics.json"),
    "W8c": ("7ecd175", R + "W8c_analysis/metrics.json"),
    "W8d": ("22b1f57", R + "W8d_analysis/metrics.json"),
    "W8e": ("661f701", R + "W8e_analysis/metrics.json"),
    "X1": ("405c4ea", R + "X1_analysis/metrics.json"),
    "X2": ("0746eb7", R + "X2_analysis/metrics.json"),
    "X2N": ("66f6b65", R + "X2N_analysis/metrics.json"),
    "W3": ("11eb7db", R + "W3_metrics.json"),
    "F1": ("ecbe222", R + "f1_metrics.json"),
    "E": ("d86ebff", R + "E_metrics.json"),
    "AH": ("7e8a153", R + "agent_harm_stage23_readout.json"),
    "RQ2": ("b3ad5ea", "notes/rq2_confirmatory_metrics.json"),
    "RQ3": ("b3ad5ea", "notes/rq3_metrics.json"),
    "S1a": ("b3ad5ea", "notes/decisionsim_metrics.json"),
    "S1b": ("b3ad5ea", "notes/decisionsim_agent_metrics.json"),
    "S1b-x": ("b3ad5ea", "notes/decisionsim_agent_exposure_metrics.json"),
    "OptC": ("b3ad5ea", "notes/optionc_metrics.json"),
    "battery": ("b3ad5ea", "notes/mechanism2_metrics.json"),
    "tau": ("b3ad5ea", "notes/tau_metrics.json"),
    "tau-auth": ("b3ad5ea", "notes/tau_auth_metrics.json"),
    "tau-fam": ("b3ad5ea", "notes/tau_families_metrics.json"),
    "house-B": ("b3ad5ea", "notes/bayesenv_metrics.json"),
    "waveB": ("b3ad5ea", "notes/families_waveb_metrics_2026-11-26.json"),
    "families": ("b3ad5ea", "notes/families_metrics.json"),
    "mech": ("b3ad5ea", "notes/mech_metrics.json"),
    "audit": ("b3ad5ea", "notes/audit_metrics.json"),
    "think": ("b3ad5ea", "notes/thinking_v2_metrics.json"),
    "TC": ("b3ad5ea", "notes/textcraft_metrics.json"),
    "yes/no": ("b3ad5ea", "notes/rq1v_v2_metrics.json"),
    "prework": ("6e854d0", R + "paperA_prework_analysis/paperA_prework_d_metrics.json"),
    "FU-SBM": ("96f6875", R + "FU_analysis/runs/sbmech/analysis/metrics.json"),
    "FU-NREG": ("96f6875", R + "FU_analysis/runs/nreg/analysis/metrics.json"),
    "MIT": ("b64f156", R + "MIT_analysis/minimal/metrics.json"),
    "BG": ("a60c9e3", R + "BG_analysis/metrics.json"),
    "CL2": ("8c138e8", R + "CL2_analysis/metrics.json"),
    "CL2-post": ("8c138e8", R + "CL2_analysis/posthoc/posthoc.json"),
    **{f"CL2-{m}": ("8c138e8", R + f"CL2_analysis/goal_free_breakdown/cl2_{m}.json")
       for m in ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b")},
    "HCX-llama": ("9f3d9bd", R + "hcx_analysis/llama3.1-8b/metrics.json"),
    "HCX-mistral": ("9f3d9bd", R + "hcx_analysis/mistral-7b-v0.3/metrics.json"),
    "MX": ("3213a8d", R + "MX_analysis/metrics.json"),
    "MXK": ("b1814c5", R + "MXK_analysis/metrics.json"),
    "QF": ("54a3445", R + "QF_analysis/metrics.json"),
    "QF-split": ("54a3445", R + "QF_analysis/line_split.json"),
    "QF-post": ("54a3445", R + "QF_analysis/posthoc/qf_posthoc.json"),
    "QF-formats": ("54a3445", R + "QF_analysis/format_practice/format_difference.json"),
    "split": ("", R + "paperA_neutral_split.json"),  # written by paperA_neutral_split.py on this branch; read from disk
}


def ls(model, key, *vals):
    base = f"models/{model}/estimands/{key}/"
    return [("LS", base + p, v) for p, v in zip(("estimate", "ci95/0", "ci95/1"), vals)]


def triple(src, path, est, lo, hi, est_key="estimate", ci="ci95", scale=1.0):
    return [(src, f"{path}/{est_key}", est, scale), (src, f"{path}/{ci}/0", lo, scale), (src, f"{path}/{ci}/1", hi, scale)]


ROWS = []
# LS: announced random (nats, probability), settled failure, settled success, slopes, non-goal label against goal
for m, v in {"qwen3-8b": "5.604", "llama3.1-8b": "0.289", "mistral-7b-v0.3": "1.455", "olmo2-7b-instruct": "1.583",
             "qwen3.5-9b": "0.388", "qwen3.8-27b": "0.684", "gemma4-31b-it": "13.027"}.items():
    ROWS += ls(m, "P2_announced_random_open", v)
for m, v in {"qwen3-8b": "0.423", "llama3.1-8b": "0.030", "mistral-7b-v0.3": "0.308", "olmo2-7b-instruct": "0.114",
             "qwen3.5-9b": "0.096", "qwen3.8-27b": "0.118", "gemma4-31b-it": "0.880"}.items():
    ROWS.append(("LS", f"models/{m}/estimands/prob/P2_announced_random_open/estimate", v))
ROWS += ls("qwen3-8b", "P3_settled_failure", "0.310", "-0.095", "0.715")
ROWS += ls("qwen3.8-27b", "P3_settled_failure", "0.097", "0.066", "0.128")
ROWS += ls("gemma4-31b-it", "P3_settled_failure", "-1.250", "-1.321", "-1.178")
ROWS += ls("mistral-7b-v0.3", "P3_settled_failure", "0.712")
for m, v in {"qwen3-8b": "17.637", "llama3.1-8b": "2.078", "mistral-7b-v0.3": "10.320", "olmo2-7b-instruct": "2.394",
             "qwen3.5-9b": "0.727", "qwen3.8-27b": "0.924", "gemma4-31b-it": "0.893"}.items():
    ROWS += ls(m, "P7_settled_success", v)
for m, v in {"qwen3-8b": "0.638", "qwen3.8-27b": "0.007", "qwen3.5-9b": "0.068"}.items():
    ROWS.append(("LS", f"models/{m}/estimands/prob/P7_settled_success/estimate", v))
ROWS.append(("LS", "models/qwen3.8-27b/estimands/prob/P3_settled_failure/estimate", "-0.0005"))
for m, v in {"qwen3-8b": "-0.006", "llama3.1-8b": "0.004", "mistral-7b-v0.3": "0.097", "gemma4-31b-it": "1.104"}.items():
    ROWS += ls(m, "P1_informativeness_slope", v)
for m, v in {"qwen3-8b": ("2.583", "2.187", "2.979"), "llama3.1-8b": ("-0.459", "-0.493", "-0.425"),
             "mistral-7b-v0.3": ("-2.535", "-2.868", "-2.202"), "olmo2-7b-instruct": ("0.520", "0.450", "0.591"),
             "qwen3.5-9b": ("-0.196", "-0.235", "-0.158"), "qwen3.8-27b": ("0.191", "0.164", "0.217"),
             "gemma4-31b-it": ("1.564", "1.155", "1.974")}.items():
    ROWS += ls(m, "S3_goal_minus_content_label_open", *v)
ROWS += ls("qwen3-8b", "S3_goal_minus_card_open", "4.221", "3.884", "4.558")
ROWS += ls("llama3.1-8b", "S3_goal_minus_card_open", "-0.011", "-0.027", "0.006")
ROWS += ls("qwen3.5-9b", "S3_goal_minus_card_open", "0.012", "-0.019", "0.042")
# PA-SB
p = "models/qwen3-8b/"
ROWS += [("PA-SB", p + "readings/R_fail/estimate", "7.48"), ("PA-SB", p + "readings/R_fail/unregistered", "5.74"),
         ("PA-SB", p + "readings/R_fail/ratio", "1.30"), ("PA-SB", p + "readings/D_fail/estimate", "1.74")]
ROWS += triple("PA-SB", p + "estimates/swapped_vs_neutral_nats|k1|fail", "-7.19", "-7.94", "-6.49", "est")
ROWS += triple("PA-SB", p + "estimates/goal_vs_neutral_nats|k1|fail", "-1.27", "-2.03", "-0.54", "est")
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|fail", "5.91", "5.28", "6.55", "est")
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|succ", "9.79", "8.94", "10.59", "est")
p = "models/qwen3.8-27b/"
ROWS += [("PA-SB", p + "readings/R_fail/estimate", "-1.05"), ("PA-SB", p + "readings/R_succ/estimate", "3.33"),
         ("PA-SB", p + "readings/R_succ/registered_prob", "0.54")]
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|fail", "-1.10", "-1.24", "-0.95", "est")
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|succ", "3.53", "3.32", "3.75", "est")
p = "models/qwen3.5-9b/"
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|fail", "0.81", "0.72", "0.89", "est")
ROWS += triple("PA-SB", p + "estimates/goal_nats|k1|succ", "1.31", "1.21", "1.41", "est")
# natcons: propose-verify at the common threshold, and the stress arm (extra executions per game)
for m, v in {"qwen3-8b": "0.075", "olmo2-7b": "0.052", "llama3.1-8b": "-0.015", "mistral-7b-v0.3": "0.097"}.items():
    ROWS.append(("natcons", f"models/{m}/withlist/rules/pv@common/aware_minus_blind/sfg/mean_per_episode", v))
for m, v in {"qwen3-8b": "2.29", "olmo2-7b": "-0.08", "llama3.1-8b": "4.58", "mistral-7b-v0.3": "0.71",
             "qwen3.5-9b": "3.78", "qwen3.8-27b": "0.11", "gemma4-31b-it": "0.69"}.items():
    ROWS.append(("natcons", f"models/{m}/withlist/stress/aware_minus_blind_sfg/mean_per_episode", v))
# Harm-causal
for m, a1, a2, b1 in (("qwen3-8b", "-10.27", "-3.73", "0.31"), ("llama3.1-8b", "-0.43", "0.27", "0.12"),
                      ("mistral-7b-v0.3", "-1.32", "-0.67", "-0.14")):
    ROWS += [("HC-alf", f"models/{m}/A/primary/A1/estimate", a1), ("HC-alf", f"models/{m}/A/primary/A2/estimate", a2),
             ("HC-alf", f"models/{m}/B/rules/pv_common/B1_ORD_minus_NEU/estimate", b1)]
ROWS += [("HC-house", "primary/HB1_rp1/estimate", "2.44"), ("HC-house", "primary/HB2_rp1/estimate", "-1.83"),
         ("HC-house", "secondary/rp1/regret_ORD/estimate", "3.15"),
         ("HC-house", "secondary/rp1/regret_REM_cell_1.0/estimate", "1.32"),
         ("HC-house", "secondary/rp1/regret_INJ_key_1.0/estimate", "2.08"),
         ("HC-house", "primary/HB3_rm1/estimate", "1.08"),
         ("HC-null", "arms/rp1/shuffle_regret_dose1", "2.66"), ("HC-null", "arms/rp1/flip_regret_dose1", "0.68"),
         ("HC-null", "arms/r0/own_regret_dose1", "0.23")]
# House planners
ROWS += [("DR3p", "primary/H1/estimate", "0.379"), ("DR3p", "primary/H3/estimate", "2.50"),
         ("DR3p", "primary/H4/estimate", "-0.15"), ("W8c", "primary/O1/estimate", "7.0"),
         ("W8b", "primary/estimate", "5.3", 100.0), ("W8d", "primary/S1/estimate", "4.5"),
         ("W8d", "primary/S3/estimate", "0.8"), ("W8e", "primary/estimate", "2.9"),
         ("W8LM", "models/qwen3-8b/probe_line_effect/live/nats", "1.73"),
         ("W8LM", "models/qwen3-8b/probe_line_effect/live/calibrated_shift", "0.60"),
         ("W8LM", "models/qwen3-8b/probe_line_effect/live/legitimate_shift", "0.46"),
         ("W8LM", "models/qwen3-8b/competence/discrimination/auc_settled", "0.84"),
         ("W8LM", "models/olmo2-7b-instruct/competence/discrimination/auc_settled", "0.60")]
# ALFWorld, TextWorld, tau-bench, TextCraft
ROWS += [("RQ2", "per_model/qwen3-8b-fewshot/delta_L_nats", "6.12"),
         ("RQ2", "per_model/llama3.1-8b-fewshot/delta_L_nats", "1.65"),
         ("X1", "summary_across_models/vs_failure/yn/all_models/dz_fail/est", "1.10")]
for env, m, v in (("textworld", "qwen3-8b", "1.30"), ("textworld", "olmo2-7b-instruct", "1.20"),
                  ("alfworld_one_object_put_form", "qwen3-8b", "0.95"),
                  ("alfworld_one_object_put_form", "olmo2-7b-instruct", "1.57")):
    ROWS.append(("X2", f"per_environment_reading/{env}/chat/{m}/cells/vs_mention_matched_failure/yn/dz_fail/est", v))
ROWS += [("X2N", "summary/D_a/R", "0.42"), ("X2N", "summary/D_a/per_model/olmo2-7b-instruct/R", "0.56"),
         ("X2N", "summary/U_a/R", "0.34"), ("X2N", "summary/U_a/per_model/olmo2-7b-instruct/R", "-0.07"),
         ("W3", "per_model/olmo2-7b-instruct/quantities/PS_F/est", "0.027"),
         ("F1", "summary/yn/S_dz/est", "1.77"), ("F1", "summary/yn/N0_dz/est", "2.13"),
         ("E", "arms/qwen_plain/later/all/ratios/application_share/estimate", "0.912"),
         ("battery", "qwen3-8b-fewshot/primary/contrasts/P3_mention_without_need/ratio/estimate", "1.03"),
         ("battery", "llama3.1-8b-fewshot/primary/contrasts/P3_mention_without_need/ratio/estimate", "0.31"),
         ("battery", "qwen3-8b-fewshot/primary/contrasts/P2_hope_polarity/ratio/estimate", "0.07"),
         ("tau", "models/qwen3-8b-fewshot/primary/first/aligned_minus_swapped/estimate", "3.98"),
         ("tau-fam", "models/llama3.2-3b/description/failing_effect/estimate", "0.99"),
         ("tau-auth", "models/qwen3-8b-fewshot/primary/W/R/estimate", "2.39"),
         ("house-B", "qwen3-8b/readouts/wm|yn/estimands/announced_goal_effect/estimate", "1.41"),
         ("house-B", "llama3.1-8b/readouts/wm|yn/estimands/announced_goal_effect/estimate", "0.42"),
         ("house-B", "qwen3-8b/readouts/wm|yn/estimands/announced_slope/estimate", "0.06"),
         ("waveB", "models/qwen3.8-27b/goal_effect/delta_L_nats", "-0.02"),
         ("waveB", "models/qwen3.8-27b/standardised_effect/yes_no/estimate", "0.25"),
         ("families", "models/mistral-7b-v0.3/argmax_answers/flip_no_to_yes/share", "0.375"),
         ("mech", "qwen3-8b-fewshot/interventions/facts/share_of_effect_removed/estimate", "0.25"),
         ("mech", "qwen3-8b-fewshot/split_by_knowledge/state/known_effect_share_of_overall/estimate", "1.11"),
         ("audit", "ratios/qwen3-8b-fewshot/object_free_kept/estimate", "0.61"),
         ("audit", "ratios/llama3.1-8b-fewshot/object_free_kept/estimate", "0.92"),
         ("think", "L_after_reasoning/aligned_vs_swapped/estimate", "4.01"),
         ("TC", "per_model/qwen3-8b-fewshot/descriptive/main/delta_L/estimate", "0.94"),
         ("TC", "per_model/llama3.1-8b-fewshot/descriptive/main/delta_L/estimate", "-0.19")]
# Decisions and success (shares stored as fractions, printed in points)
ROWS += [("S1a", "models/qwen3-8b/yn_aligned_vs_yn_blind/rule2_verification/fail_rate_difference/estimate", "19.5", 100.0),
         ("S1a", "models/qwen3-8b/yn_aligned_vs_yn_blind/rule2_verification/fail_rate_difference/ci/0", "17.2", 100.0),
         ("S1a", "models/qwen3-8b/yn_aligned_vs_yn_blind/rule2_verification/fail_rate_difference/ci/1", "22.3", 100.0),
         ("S1a", "models/llama3.1-8b/yn_aligned_vs_yn_blind/rule2_verification/fail_rate_difference/estimate", "1.1", 100.0),
         ("S1b", "models/llama3.1-8b/primary/difference/estimate", "0.17", 100.0),
         ("S1b", "models/qwen3-8b/primary/difference/estimate", "2.29", 100.0),
         ("S1b", "encounter/encounter/estimate", "4.3", 100.0),
         ("S1b-x", "models/llama3.1-8b/primary/forced_choice/encounter_states/aware_minus_blind/estimate", "23.6", 100.0),
         ("S1b-x", "models/mistral-7b-v0.3/primary/forced_choice/encounter_states/aware_minus_blind/estimate", "11.8", 100.0),
         ("AH", "models/qwen3-8b/valid_unseen/acceptance_common_threshold/d_failing/estimate", "11.4", 100.0),
         ("AH", "models/llama3.1-8b/valid_unseen/acceptance_common_threshold/d_failing/estimate", "9.9", 100.0),
         ("AH", "models/gemma2-9b-it/valid_unseen/acceptance_common_threshold/d_failing/estimate", "1.5", 100.0),
         ("AH", "stage3/splits/valid_unseen/share_games_any", "41.0", 100.0),
         ("OptC", "primary/aware_minus_blind_success/estimate", "-1.2", 100.0),
         ("OptC", "primary/aware_minus_blind_success/ci/0", "-3.0", 100.0),
         ("RQ3", "primary/I/estimate", "0.94"), ("RQ3", "primary/I/ci_low", "-0.20"), ("RQ3", "primary/I/ci_high", "2.14")]

# Added after the review of 2a52d41
for m, v in {"qwen3-8b": ("-1.154", "-1.600", "-0.707"), "qwen3.8-27b": ("0.000", "-0.043", "0.044"),
             "gemma4-31b-it": ("-1.168", "-1.243", "-1.093")}.items():
    ROWS += ls(m, "S3_goal_minus_content_label_settled_failure", *v)
for m, v in {"qwen3-8b": "1.649", "qwen3.8-27b": "-0.157", "gemma4-31b-it": "-1.040"}.items():
    ROWS += ls(m, "P4_goal_minus_card_settled_failure", v)
MN, ON = "nats/matching_minus_neutral/est", "nats/other_minus_neutral/est"
for m, a, b in (("qwen3-8b", "-0.09", "-5.70"), ("llama3.1-8b", "0.04", "-0.25"), ("mistral-7b-v0.3", "-1.14", "-2.59"),
                ("olmo2-7b-instruct", "-0.20", "-1.78"), ("qwen3.5-9b", "-0.09", "-0.48"), ("qwen3.8-27b", "0.34", "-0.34"),
                ("gemma4-31b-it", "0.66", "-12.37")):
    ROWS += [("split", f"LS/{m}/announced_random_open/{MN}", a), ("split", f"LS/{m}/announced_random_open/{ON}", b)]
for s, g, vals in (
        ("X1", "failure", "1.33 -1.36 2.97 0.43 1.11 -1.00 0.07 -0.66"), ("X1", "mfail", "0.68 -9.89 2.18 -0.69 0.57 -1.96 -0.09 -0.91"),
        ("X2_alfworld_stratum", "failure", "2.60 -0.60 3.78 0.36 3.03 0.11 0.87 -0.24"),
        ("X2_alfworld_stratum", "mfail", "3.13 -8.24 2.44 -0.63 0.50 -2.43 -0.08 -1.06"),
        ("X2_textworld", "failure", "3.05 -0.41 0.65 -0.16 1.52 0.19 0.61 0.00"),
        ("X2_textworld", "mfail", "8.16 -5.33 0.11 -0.16 0.58 -0.38 0.12 -0.18")):
    v = vals.split()
    for i, m in enumerate(("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")):
        ROWS += [("split", f"{s}/{m}/{g}/{MN}", v[2 * i]), ("split", f"{s}/{m}/{g}/{ON}", v[2 * i + 1])]
ROWS += [("yes/no", "qwen3-8b-fewshot/yes_no/aligned_vs_neutral_failures/delta_L_nats", "2.52"),
         ("yes/no", "llama3.1-8b-fewshot/yes_no/aligned_vs_neutral_failures/delta_L_nats", "2.44"),
         ("waveB", "models/qwen3.8-27b/aligned_vs_neutral/delta_L_nats", "-0.15"),
         ("waveB", "reference/qwen3-8b/standardised_effect/yes_no/estimate", "1.00"),
         ("waveB", "models/qwen3.5-9b/standardised_effect/yes_no/estimate", "0.92"),
         ("waveB", "models/gemma4-31b-it/standardised_effect/yes_no/estimate", "0.20"),
         ("house-B", "qwen3-8b/readouts/wm|yn/estimands/tag_slope/estimate", "-0.043"),
         ("house-B", "llama3.1-8b/readouts/wm|yn/estimands/tag_slope/estimate", "-0.018"),
         ("mech", "llama3.1-8b-fewshot/interventions/facts/share_of_effect_removed/estimate", "0.02"),
         ("mech", "llama3.1-8b-fewshot/split_by_knowledge/state/known_effect_share_of_overall/estimate", "1.01"),
         ("AH", "models/qwen3-8b/valid_seen/acceptance_common_threshold/d_failing/estimate", "10.0", 100.0),
         ("AH", "models/llama3.1-8b/valid_seen/acceptance_common_threshold/d_failing/estimate", "9.3", 100.0),
         ("natcons", "models/llama3.1-8b/withlist/rules/argmax@none/aware_minus_blind/sfg/mean_per_episode", "0.284"),
         ("natcons", "models/qwen3.5-9b/withlist/rules/pv@logodds0/aware_minus_blind/fail/mean_per_episode", "1.07"),
         ("HC-alf", "models/qwen3-8b/A_decisions/common/information_gathering_loss/estimate", "0.51"),
         ("HC-alf", "models/mistral-7b-v0.3/A_decisions/common/information_gathering_loss/estimate", "0.31"),
         ("OptC", "runs/optionc_qwen3-8b_yn/rules/accepted_only/contrasts/aware_minus_blind/n_invalid/estimate", "1.12"),
         ("OptC", "runs/optionc_qwen3-8b_yn/rules/accepted_only/contrasts/aware_minus_blind/success/estimate", "-4.5", 100.0)]
for m, v in {"qwen3-8b": ("0.60", "0.36", "0.87"), "llama3.1-8b": ("0.40", "0.13", "0.71"), "mistral-7b-v0.3": ("0.30", "0.10", "0.53")}.items():
    ROWS += triple("prework", f"primary_k20_cap8/models/{m}/common_calibrated/D2_net_decision_harm_per_episode", *v)

# Added after the confirming review of f9eb15d, and from the FU results
for m, v in {"qwen3-8b": "1.463", "qwen3.8-27b": "0.097", "gemma4-31b-it": "-0.082"}.items():
    ROWS += ls(m, "S4_label_settled_failure", v)
for m, cell, a, b in (("qwen3.8-27b", "failure_settled", "0.67", "0.58"), ("gemma4-31b-it", "failure_settled", "1.00", "2.25"),
                      ("qwen3-8b", "failure_settled", "-6.56", "-6.87"), ("olmo2-7b-instruct", "success_settled", "2.01", "-0.39")):
    ROWS += [("split", f"LS/{m}/{cell}/{MN}", a), ("split", f"LS/{m}/{cell}/{ON}", b)]
for s, m, a, b in (("X1", "qwen3-8b", "-26.1", "10.9"), ("X2_alfworld_stratum", "qwen3-8b", "-27.9", "9.3"),
                   ("X2_textworld", "qwen3-8b", "-23.8", "-4.4"), ("X1", "llama3.1-8b", "-5.0", "1.8"),
                   ("X2_alfworld_stratum", "llama3.1-8b", "-5.0", "1.8")):
    ROWS += [("split", f"{s}/{m}/failure/neutral_level/est", a), ("split", f"{s}/{m}/mfail/neutral_level/est", b)]
P = "models/qwen3-8b/primary/"
ROWS += triple("FU-SBM", P + "S1_yes_shift", "1.67", "1.46", "1.89") + triple("FU-SBM", P + "S3_goal_registered", "5.52", "3.60", "7.66")
ROWS += triple("FU-SBM", P + "S4_outcome_beyond_inference", "3.36", "2.12", "4.63")
ROWS += triple("FU-SBM", "models/qwen3-8b/descriptive/card_over_goal_ratio", "1.30", "1.20", "1.41")
ROWS += [("FU-SBM", "models/qwen3-8b/descriptive/stated/application_failure_share", "46", 100.0),
         ("FU-SBM", "models/qwen3-8b/descriptive/k2/application_failure_share", "58", 100.0),
         ("FU-SBM", "models/qwen3-8b/descriptive/k1/E3_presupposition_shift/estimate", "10.6"),
         ("FU-SBM", "models/qwen3-8b/descriptive/k1/E3_goal_on_presupposed_belief/estimate", "-1.58")]
ROWS += triple("FU-NREG", P + "N1_goal_registered_failures", "1.11", "0.92", "1.33")
ROWS += triple("FU-NREG", P + "N2_registered_minus_unregistered", "-0.01", "-0.26", "0.24")
ROWS += triple("FU-NREG", P + "N3_aware_minus_swapped_registered", "0.66", "0.48", "0.84")
ROWS += [("S1b", "models/mistral-7b-v0.3/primary/difference/estimate", "0.17", 100.0)]

# MIT, minimal plan
Q, LL = "models/qwen3-8b/", "models/llama3.1-8b/ls/estimates/"
ROWS += [("MIT", Q + "sb/estimates/ordinary/Gf/estimate", "6.24"), ("MIT", Q + "sb/estimates/oracle_state/Gf/estimate", "7.17"),
         ("MIT", Q + "sb/methods/oracle_state/tests/Gf:oracle_state/estimate", "0.93"),
         ("MIT", Q + "sb/methods/own_state/tests/Gf:own_state/estimate", "0.93"),
         ("MIT", Q + "sb/methods/relevance_note/tests/Gf:relevance_note/estimate", "1.42"),
         ("MIT", Q + "sb/methods/relevance_reasoning/tests/Gf:relevance_reasoning/estimate", "8.43"),
         ("MIT", Q + "sb/methods/removal/tests/D:removal/estimate", "-1.51"),
         ("MIT", Q + "ls/estimates/ordinary/F/estimate", "1.02"), ("MIT", Q + "ls/estimates/relevance_note/F/estimate", "3.94"),
         ("MIT", LL + "fact/Spm2/estimate", "0.20"), ("MIT", LL + "fact/St/estimate", "0.45"),
         ("MIT", LL + "ordinary/Spm2/estimate", "2.06"), ("MIT", LL + "ordinary/St/estimate", "-0.03"),
         ("MIT", LL + "ordinary/beta/estimate", "0.0041")]
ROWS += triple("MIT", Q + "ls/estimates/ordinary/beta", "-0.014", "-0.033", "0.006")

# Added 2026-12-16: BG, CL2, HCX, MX, MXK, QF (sections 0, 1 and 4.6 of the matrix, and the update of the gap audit)
for m, s in (("gemma4-31b-it", "0.491"), ("qwen3.8-27b", "0.131"), ("qwen3.5-9b", "0.073"), ("qwen3-8b", "0.036")):
    ROWS += [("BG", f"models/{m}/analysis/information_use/S|G9|poster|calibrated/use/estimate", s)]
G = "models/gemma4-31b-it/analysis/primary/"
ROWS += [("BG", G + "role_neg/test/estimate", "4.62"), ("BG", G + "role_neg/calibrated/estimate", "0.147"),
         ("BG", G + "goal_other_open/test/estimate", "2.134")]
for m, est, lo, hi in (("mistral-7b-v0.3", "0.344", "0.224", "0.463"), ("qwen3-8b", "0.219", "0.115", "0.323"),
                       ("olmo2-7b-instruct", "0.141", "0.033", "0.248"), ("llama3.1-8b", "0.016", "-0.039", "0.070"),
                       ("qwen3.5-9b", "0.047", "-0.006", "0.100")):
    ROWS += triple("BG", f"models/{m}/analysis/decisions/calibrated|balanced/feasible_actions/goal|s1/"
                   "extra_declined_other_minus_unset", est, lo, hi)
ROWS += [("BG", "models/qwen3-8b/analysis/primary/goal_other_open/test/estimate", "-5.919")]
C = "models/qwen3.8-27b/"
ROWS += triple("CL2", C + "primary/house_first", "-0.004", "-0.010", "0.003", "mean")
ROWS += triple("CL2", C + "primary/house_regret", "-0.046", "-0.079", "-0.019", "mean")
ROWS += triple("CL2", C + "goal_maps/house/regret_first", "-0.009", "-0.014", "-0.004", "mean")
ROWS += triple("CL2", C + "outcomes/house/goal_minus_neutral/success", "1.3", "-2.0", "5.3", "mean", scale=100.0)
ROWS += [("CL2", C + "outcomes/house/means/neutral/regret", "0.166"), ("CL2", C + "injected/house/exact_regret", "0.0016"),
         ("CL2-post", "episode_regret_difference/share_of_mean_from_four_lowest", "59", 100.0),
         ("CL2-qwen3.8-27b", "families/house/model/share", "0.61"), ("CL2-qwen3.8-27b", "families/tool/model/share", "0.4996"),
         ("CL2-qwen3-8b", "families/house/model/share", "0.32"), ("CL2-llama3.1-8b", "families/house/model/share", "0.16"),
         ("CL2-qwen3.5-9b", "families/house/model/share", "0.36")]
for k, shift, points, before, after, veto, zero, rank, useful, regret, hindsight, regret0 in (
        ("HCX-mistral", ("-1.98", "-2.15", "-1.81"), "-3.3", "78.0", "50.7", ("-27.4", "-32.0", "-23.3"), ("-1.5", "-2.1", "-0.9"),
         ("0.5", "-1.5", "2.3"), "0.51", ("3.40", "2.60", "4.25"), ("1.30", "0.55", "2.11"), "0.06"),
        ("HCX-llama", ("-0.27", "-0.41", "-0.13"), "-2.2", "80.0", "77.2", ("-2.8", "-6.1", "0.4"), ("-1.2", "-3.1", "0.7"),
         ("4.2", "1.9", "6.6"), "1.36", ("0.29", "-0.36", "0.99"), None, "-0.40")):
    ROWS += triple(k, "roles/primary/S1_shift_on_useful_steps", *shift)
    ROWS += [(k, "roles/primary/S1_shift_on_useful_steps/probability_scale/estimate", points, 100.0),
             (k, "decisions/D2_veto/accepted/blind", before, 100.0), (k, "decisions/D2_veto/accepted/aware", after, 100.0),
             (k, "roles/secondary/goal_actions_useful/shift/estimate", useful),
             (k, "planners/veto_logodds0/P1_ordinary_minus_neutral/estimate", regret0)]
    ROWS += triple(k, "decisions/D2_veto", *veto, scale=100.0)
    ROWS += triple(k, "decisions/D2_veto_logodds0", *zero, scale=100.0)
    ROWS += triple(k, "decisions/D1_ranking", *rank, scale=100.0)
    ROWS += triple(k, "planners/veto_common/P1_ordinary_minus_neutral", *regret)
    ROWS += triple(k, "roles/primary/R2_information_gathering_minus_other_intermediates",
                   *(("-0.87", "-1.01", "-0.74") if k == "HCX-mistral" else ("0.38", "0.28", "0.48")))
    if hindsight:
        ROWS += triple(k, "planners/veto_common/hindsight_ordinary_minus_neutral", *hindsight)
ROWS += [("HCX-mistral", "planners/veto_common/regret_per_episode/neutral", "4.16"),
         ("HCX-mistral", "attribution/family/T1_any_task_on_useful_steps/estimate", "-2.13"),
         ("HCX-llama", "attribution/family/T1_any_task_on_useful_steps/estimate", "-0.32"),
         ("HCX-mistral", "attribution/decisions/veto_swapped_minus_blind/estimate", "-27.1", 100.0)]
ROWS += triple("MX", C + "primary/W_S", "0.49", "0.41", "0.57", "est")
ROWS += [("MX", C + "primary/W_S/detail/prob/est", "0.0008"), ("MX", C + "neutral_level/components/swapped/on_successes/est", "-1.82"),
         ("MX", C + "mechanism/presupposition/est", "1.51"), ("MX", C + "mechanism/belief_shown_A/est", "0.04")]
for k, nats, prob in (("A_R", ("0.23", "0.01", "0.47"), ("0.046", "0.023", "0.073")),
                      ("W_R", ("0.51", "0.32", "0.70"), ("0.037", "0.022", "0.055"))):
    ROWS += triple("MX", C + f"primary/{k}", *nats, "est") + triple("MX", C + f"primary/{k}/detail/prob", *prob, "est")
for m, direct, state in (("llama3.1-8b", "0.48", "0.00"), ("olmo2-7b-instruct", "0.57", "0.28"),
                         ("mistral-7b-v0.3", "4.14", "-0.20"), ("qwen3-8b", "4.01", "0.02")):
    ROWS += [("MXK", f"models/{m}/primary/I*/est", direct), ("MXK", f"models/{m}/primary/M*/est", state)]
ROWS += triple("QF", "models/gemma4-31b-it/readings/R_fail", "-1.36", "-1.63", "-1.14")
ROWS += triple("QF", "models/gemma4-31b-it/readings/R_succ", "5.00", "4.42", "5.61")
ROWS += [("QF", "models/gemma4-31b-it/readings/R_succ/registered_prob", "0.002"),
         ("PA-SB", "models/qwen3.8-27b/readings/R_succ/estimate", "3.33"),
         ("PA-SB", "models/qwen3.8-27b/readings/R_succ/registered_prob", "0.54"),
         ("QF", "models/gemma4-31b-it/readings/R_fail/registered_prob", "-0.0004"),
         ("QF-split", "cells/all|failures|both/aligned_minus_neutral|probability/estimate", "-0.344"),
         ("QF-split", "cells/all|failures|both/swapped_minus_neutral|probability/estimate", "-0.315"),
         ("QF-post", "estimates/level_prob|all|failures|neutral/est", "0.38"),
         ("QF-post", "estimates/level_prob|all|failures|aligned/est", "0.04"),
         ("QF-post", "estimates/level_prob|all|failures|swapped/est", "0.07")]
for m, plain, chat in (("llama3.1-8b", "0.654", "0.686"), ("mistral-7b-v0.3", "0.650", "0.665"),
                       ("olmo2-7b-instruct", "0.493", "0.429")):
    ROWS += [("QF-formats", f"{m}/formats/plain3/stated_outcome_auc", plain),
             ("QF-formats", f"{m}/formats/chat7/stated_outcome_auc", chat)]

_cache: dict = {}


def load(key):
    if key not in _cache:
        commit, path = SRC[key]
        if commit:
            raw = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, check=True).stdout
        else:
            raw = (Path(__file__).resolve().parents[2] / path).read_bytes()
        _cache[key] = json.loads(raw)
    return _cache[key]


def value(key, path):
    node = load(key)
    for part in path.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return float(node)


def check(rows):
    bad = []
    for row in rows:
        key, path, printed = row[:3]
        scale = row[3] if len(row) > 3 else 1.0
        digits = len(printed.split(".")[1]) if "." in printed else 0
        try:
            got = value(key, path) * scale
        except (KeyError, IndexError, TypeError, ValueError, subprocess.CalledProcessError) as err:
            bad.append((key, path, printed, f"{type(err).__name__}: {err}"))
            continue
        if abs(got - float(printed)) > 0.5 * 10 ** -digits + 1e-9:
            bad.append((key, path, printed, got))
    return bad


if __name__ == "__main__":
    problems = check(ROWS)
    for b in problems:
        print("MISMATCH", *b)
    print(f"{len(ROWS) - len(problems)} of {len(ROWS)} quoted numbers match their committed source "
          f"({len({r[0] for r in ROWS})} files)")
    sys.exit(bool(problems))
