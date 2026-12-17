# Reproducibility audit for Paper A downstream

CPU recompute on `research/paperA-explanatory`. Frozen metrics, reports, and analysis scripts were read and not edited. Score rows come from `text-wm-runs-archive/research_2026-12/DSPA/runs/`. `load_scores` in `wf/research/ds_pa/analyze_dspa.py` keeps the later directory when a key is in both, and `analyze_hx.py` `reproduction` passes `qual_depdag` then `conf_depdag`.

`notes/research/DS/12_format_audit.md` does not contain these issues. It has no occurrence of “disagree” or “mismatch.” “duplicate” there means a format rerun (line 5). “regret” there is the vg10 tie-break (line 188). The duplicate-score and missing-regret statements are in `notes/research/DS/hx/review.md` (Holds).

## 1. Duplicate qualification scores

**Status: confirmed.**

On the DepDAG qual partition (401 states, 2005 candidates), every blind key is in both score directories. Within each directory, no key is repeated. The qual directory stores only `blind` (2005 lines per model). Aware qual scores exist only in `conf_depdag` (2005 finite aware scores; 0 in `qual_depdag`).

Absolute gap is `|L_qual − L_conf|` on those 2005 blind keys. The median below is the median of the nonzero gaps. For Mistral, 1024 keys are identical, so the median over all 2005 gaps is 0.

| model | blind keys | unequal | median abs gap (nat), unequal keys |
|---|---:|---:|---:|
| mistral-7b-v0.3 | 2005 | 981 | 0.09375 |
| qwen3-8b | 2005 | 1964 | 0.296875 |
| qwen3.5-9b | 2005 | 0 | 0 |
| gemma4-31b-it | 2005 | 0 | 0 |

The review’s 0.094 and 0.297 are these medians at three decimals. Qwen3-8B’s median over all 2005 keys is the same 0.296875, because more than half the keys differ.

Frozen `tau_fpr10` is `notes/research/DS/dsq_depdag/metrics.json` `calibration.*.tau_fpr10`, refit with `threshold_for_rate(..., 0.10, conservative=True)` on the qual partition’s failing scores.

The **confirmatory copy** matches every frozen blind and aware `tau_fpr10`. The merge that keeps the confirmatory copy matches the same numbers. The qual-directory blind tau matches frozen only where the blind scores agree.

| model | frozen blind | qual-dir blind | conf / merged blind | frozen aware | conf / merged aware |
|---|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | 5.53125 | 5.5625 | 5.53125 | 5.640625 | 5.640625 |
| qwen3-8b | 3.8125 | 4.078125 | 3.8125 | −1.0 | −1.0 |
| qwen3.5-9b | 0.515625 | 0.515625 | 0.515625 | 1.484375 | 1.484375 |
| gemma4-31b-it | −18.53125 | −18.53125 | −18.53125 | −19.640625 | −19.640625 |

Qual-directory aware tau is the empty-score default 0.0 for every model, because that directory has no aware rows. The review’s “4.078” is 4.078125 at three decimals.

## 2. Missing ALFWorld regret

**Status: confirmed.** No regret value was imputed.

Source: `data/ds_pa/withlist_fresh_v1.jsonl.gz`, partition `confirmatory`.

- 3211 states
- 6325 candidates, every one with `works` set
- 3211 candidates with a numeric `regret`
- **3114 candidates with `"regret": null`**

The key is present and null. It is not an omitted field. `dspa_withlist/metrics.json` `conf_summary.n_cands` is the same 6325. The dev partition of the same file is 1423 states and 2857 candidates, of which 1494 have `regret: null`; that matches `dev_summary.n_cands` 2857 and was not used to fill the confirmatory holes.

## 3. DS-CL-LLM fails interval

**Status: documented Monte Carlo difference, not a point-estimate conflict.**

Fails, aware minus blind, Qwen3.5-9B, N=120. Point estimates are the same stored value, 0.9583.

| location | mean | ci95 | p |
|---|---:|---|---:|
| `dscl_llm_depdag/report.md` table | +0.958 | [+0.242, **+1.734**] | (interval only) |
| `dscl_llm_depdag/metrics.json` `models.qwen3.5-9b.contrasts.aware_vs_blind_fails` | 0.9583 | [0.2417, **1.7335**] | 0.0156 |
| `dscl_llm_depdag/secondary_diagnostics.json` `fails_A_minus_B` | 0.9583 | [0.2417, **1.725**] | 0.0128 |

`+1.734` is the report text. The metrics JSON stores 1.7335, which rounds to 1.734 at three decimals. `+1.725` is the secondary file. `11_paperA_final_downstream_report.md` line 115 states both, names `secondary_diagnostics.json` seed `20261220`, and calls the 0.009 upper-bound gap a Monte Carlo difference. The same final report also prints `+1.734` (lines 14 and 177) and `+1.725` (the fails row of the secondary table).

## 4. Full-information versus belief regret

**Status: confirmed.** Both keys are present. They are different state sets. Numbers below are the matched-FPR10 cells whose rounded values are the ones named in `hx/review.md`. Path prefix: `ds_existing_data_metrics.json` `net_cost_stage1b_7models.<model>.decisions_and_reversals`.

`pv.matched_fpr10.fullinfo_regret_all_2973_states`, field `works_vs_fails.net_fail_change_per_episode`, `n_states` 2973, 134 games:

- qwen3.5-9b: 0.5746268656716418, ci95 [0.291044776119403, 0.8656716417910447]
- mistral-7b-v0.3: 0.13432835820895522, ci95 [−0.007462686567164179, 0.27611940298507465]

`veto_gain.matched_fpr10.belief_regret_2948_states`, field `net_regret_change_per_episode`, `n_states` 2948, 134 games:

- qwen3.5-9b: 0.555423171641791, ci95 [0.31147957555970146, 0.8384748570895518]
- mistral-7b-v0.3: 0.5498028507462687, ci95 [0.3640728063432836, 0.7392604639925373]

The same pv policy on the belief set is a third figure, not the full-info fail change. `pv.matched_fpr10.belief_regret_2948_states` `net_fail_change_per_episode` is 0.5447761194029851 [0.26119402985074625, 0.835820895522388] for Qwen3.5-9B and 0.12686567164179105 [−0.014925373134328358, 0.26865671641791045] for Mistral. The review’s “+0.545 [0.261, 0.836]” and “+0.127 [−0.015, 0.269]” are those two.

## 5. Estimands

**Status: confirmed** as distinct published objects. Each paragraph names its metrics file.

**Fixed-trajectory decision.** One logged state; the policy picks one candidate; fail and regret are charged for that pick; the environment does not step. DepDAG: `notes/research/DS/dsq_depdag/metrics.json`. The same estimand on fresh withlist: `notes/research/DS/dspa_withlist/metrics.json`.

**One-step replay.** The logged withlist action is replaced by the counterfactual pick and only the immediate next outcome is scored. This is not closed-loop execution. `notes/research/DS/dspa_withlist_cf/metrics.json` key `1step`. Scored models in that file: `mistral-7b-v0.3` (272/272) and `qwen3.5-9b` (251/251).

**H=5 continuation.** An unverified five-step continuation from the counterfactual action, still not a closed loop. Same file, key `h5`: Mistral 147/147, Qwen3.5-9B 143/143. Qwen3.5-9B `delta_fails_total` 0.0629, ci95 [−0.2238, 0.3497].

**Closed-loop topdown.** The environment executes. Candidates come from `topdown_chain`, which does not call `propose_candidates`. The primary endpoint is steps, aware minus blind. `notes/research/DS/dscl_depdag/metrics.json`. All four models have `gate_blind_beats_none` true.

**Closed-loop LLM proposer.** The same execution loop with a frozen LLM proposer. A different candidate distribution. `notes/research/DS/dscl_llm_depdag/metrics.json`. Qwen3.5-9B only; `gate_blind_beats_none` is false (`steps_used` not assessable). Adding fails and subtracting unnecessary actions is not a mediation estimate.

## 6. Qualification versus endpoint competence

**Status: confirmed.** These are separate gates.

Setup-level Q1–Q5 in `notes/research/DS/dsq_qual/qual_metrics.json` (`Q5_exp` is the coded Q5). Cell rows inside DepDAG are not this gate.

| setup | models with Q1–Q5 all true |
|---|---|
| `depdag` | all four, including `Q1_craft` true |
| `house_settled` | all four |
| `textcraft` | all four. `is_multi_setup` is false, `n_mixed` is 0, and `Q5_exp` is true because `analyze_qual.py` sets `Q5_exp = (not is_multi_setup) or mixed_rate >= 0.05` |
| `nolist_valid_seen` | none. Q1–Q4 true, `Q5_exp` false, `passed` false, diagnosis `low_mixed_exposure`, for all four |

DS-CL dev self-proposers are `notes/research/DS/dscl_dev_qual/metrics.json` `dev_llm`. That block has no boolean `gate_blind_beats_none`. The comparison is the stored mean steps, blind versus none.

| model | N | none steps | blind steps | blind < none | N−B |
|---|---:|---:|---:|---|---|
| qwen3.5-9b | 60 | 13.85 | 13.5167 | yes | +0.3333, ci95 [−1.75, +2.25] |
| mistral-7b-v0.3 | 56 | 22.0 | 21.8214 | yes | +0.1786, ci95 [+0.0179, +0.3929] |
| qwen3-8b | 58 | 22.0172 | 22.0172 | no (equal) | 0, ci95 [0, 0] |
| gemma4-31b-it | — | — | — | no `dev_llm` record | — |

`dev_td` (`topdown_chain`) is a different proposer. All four models there have blind steps below none (benefits +8.0667, +3.25, +6.6333, +9.2833). That pass is not the self-proposer gate. Confirmatory `dscl_llm_depdag` `gate_blind_beats_none` is false for Qwen3.5-9B and is not this dev screen.

## 7. Exploratory selection

**Status: confirmed.**

`notes/research/DS/11_paperA_final_downstream_report.md` says `qwen3.5-9b` was selected as the primary closed-loop model from prior-wave `dsq_depdag` harm `+0.507 [+0.333, +0.680]`, and that the other three models are a Holm–Bonferroni secondary family. The same designation is in `notes/research/DS/10_dscl_design.md`.

The source number is `notes/research/DS/dsq_depdag/metrics.json` `qwen3.5-9b.decisions.pv10.aware_minus_blind.delta_fail_per_ep`: estimate **0.50667**, ci95 [0.33333, 0.68], 150 games, margin 0.15. `12_format_audit.md` line 19 records that `+0.507` and `[0.333, 0.680]` are that estimate and interval rounded. The other three models are not that selection.

## 8. Previously inspected populations

**Status: confirmed** as a scope label for any new analysis. None of these is an unread prospective confirmation sample.

- DepDAG qual: the margin-to-tau rule was fit on it (`CONTEXT.md`; `hx/review.md` Holds).
- DepDAG confirmatory even half: the predeclared confirmation half, already reported. Even-half confirmation of “neither” holds only for Gemma (`hx/review.md`).
- withlist and house: predeclared transfer, already compared with `dspa_withlist/metrics.json` and `dsq_house_d1/metrics.json` (`hx/review.md` Holds and checklist rows 1 and 7).
- DS-CL aggregates: published in `dscl_depdag/metrics.json` and the final report. The episodes used a seed independent of the offline wave (`10_dscl_design.md`); the aggregates have since been inspected.
- DS-CL-LLM aggregates: published in `dscl_llm_depdag/metrics.json` and the final report, including the failed `steps_used` gate.
