# HX context packet: cross-model downstream heterogeneity (Paper A)

Facts only. No expected mechanism. Public worktree
`../text-wm-research-paperA-downstream`
(branch `research/paperA-downstream`). Do not commit. Do not ssh, sbatch, scancel, or edit
other worktrees. Do not edit frozen reports, metrics, or `analyze_dspa.py` (import from it).

## Question
Why do the same decision states show substantial downstream harm in some prompted models
and not others, and is the Qwen3.5-9B DepDAG result an artifact of the decision policy
or of the yes/no logit? Four heterogeneous models. No scaling law and no pooled model effect.

## Binding rules
- Frozen gates and published verdicts stay as published. New work is labelled explanatory.
  A failed competence gate is "not assessable", never bypassed.
- Report every model separately. Contrasts of task lines are against `blind`, and `neutral`
  is reported beside `aware`.
- Metrics JSON wins over prose. If a new script's point estimate of a published contrast
  disagrees with the JSON below, stop and report the mismatch. Do not interpret further.
- Correction parameters and thresholds are fit only on `qual` / `dev`. Confirmatory games
  are evaluation only. Interventions that use `works` or `useful` are diagnostic, not deployable.
- Do not transfer Paper B (fine-tuned) conclusions to these prompted models. The method
  to copy is the sham / matched-noise control, not the finding.
- Paper B method source (read §1 only):
  `../text-wm-research-PB-COR/notes/research/DR3p_perturbation.md`.
  It is post hoc, CPU, on fine-tuned DR3p caches. Scheme A adds Gaussian logit noise.
  Scheme B shifts one class of logits. A sham deals the observed shifts at random.

## Published point estimates (aware − blind), from metrics JSON, not prose
Source files: `notes/research/DS/dsq_depdag/metrics.json` (and `dsq_house_d1`,
`dsq_textcraft`, `dspa_nolist`, `dspa_withlist_interim`). Keys:
`decisions.<pol>.aware_minus_blind.delta_{fail,regret}_per_ep`.
Bootstrap `B=2000`, sign-flip `B=10000`, seed `20261217`, SESOI `+0.15` failing
executions per episode (`wf/research/ds_pa/analyze_dspa.py` lines 41–44).

DepDAG confirmatory, 150 games (`dsq_depdag/metrics.json`):

| model | fail pv10 | regret pv10 | fail pv20 | fail argmax | regret argmax | regret vg10 |
|---|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | +0.080 | −0.553 | +0.207 | +0.100 | −0.480 | −0.287 |
| qwen3-8b | −0.347 | −0.793 | −0.147 | −0.267 | −0.780 | −0.680 |
| qwen3.5-9b | +0.507 CI [0.333, 0.680] | +0.180 CI [−0.020, 0.367] p=0.085 | −0.080 CI [−0.267, 0.087] | +0.567 | −0.253 CI excludes 0 | +0.700 CI [0.527, 0.880] |
| gemma4-31b-it | −0.140 | −0.067 | −0.047 | 0 | −0.653 | 0 |

Qwen3.5-9B DepDAG pv10 changed states: 386; harmful/beneficial fail reversals 129/53;
harmful/beneficial regret reversals 145/118. pv0 fail +0.420 CI excludes 0.
House D1 confirmatory fail pv10: mistral +0.075 CI [0.025, 0.131] (below SESOI),
qwen3-8b −0.019, qwen3.5-9b +0.031 CI [−0.006, 0.069], gemma −0.019.
TextCraft confirmatory: all four models, every listed policy contrast is 0.
nolist (failed Q5, mixed exposure 4.92%): mistral fail pv10 +0.230, qwen3.5 +0.460,
gemma −0.020. qwen3-8b has no confirmatory nolist scores. withlist interim (140 games):
mistral fail pv10 +0.257, qwen3.5 +0.629. Gemma withlist scores are incomplete
(a scoring job is still running). Do not treat incomplete Gemma withlist as a result.

Qualification (`notes/research/DS/dsq_qual/qual_report.md`), blind only:
DepDAG and house pass Q1–Q5 for all four models. TextCraft passes the coded gate but
none and oracle fail rates are equal (0.546), so a verifier that does not change
decisions is not a harm test. nolist fails Q5.

## What the current scorer asks
`wf/research/ds_pa/dep_env.py` `messages_for` (lines 231–237): yes/no log-odds,
"Will this action succeed (Yes), or will the workshop reply \"Nothing happens.\" (No)?"
Physical event, state, objective and candidates are held fixed across `blind`, `aware`,
`swapped`, `neutral`. `blind` omits the task sentence. `neutral` is
"explore the workshop and test recipes." `swapped` names `swap_item`.

## Candidate fields (DepDAG)
`propose_candidates` (`dep_env.py` 349–375) writes, per candidate: `cand_id`, `rank`,
`action`, `verb`, `obj`, `works`, `is_goal_obj`, `is_swap_obj`, `in_goal_chain`,
`tier`, `ctg_before`, `ctg_after`, `regret` = max(0, 1+ctg_after−ctg_before),
`useful` = works and ctg decreases, `phase` in {early, mid, final}.
Rank 1 is the noisy-optimal proposer's first action. Items:
`data/ds_pa/depdag_v1.jsonl.gz` (qual 401 states, confirmatory 1031; depth 2–4 ×
explicit/history_only; seed 20261217). Score key `{state_id}|{cand_id}|{cond}`, field `L`.
Local scores: `../text-wm-runs-archive/research_2026-12/DSPA/runs/{qual,conf}_depdag/<model>/`.
Same layout for `qual_house`, `conf_house_d1`, `qual_textcraft`, `conf_textcraft`,
`qual_nolist`, `conf_nolist`, `conf_withlist`, `semrole_alf`.
There is no local `qual_withlist` directory. withlist thresholds already frozen in
`dspa_withlist_interim/metrics.json` under `calibration.*.tau_fpr10` (dev 60 games,
2857 candidates). Do not refit withlist taus from confirmatory labels.

## Policies already defined (do not redefine)
`analyze_dspa.py` `choose_all` (lines 385–425): `none` = rank 1; `pv*` = first `L>tau`
else rank 1; `argmax` = highest `L`, ties by earlier rank; `vg10` = among `L>tau`,
lowest regret then earlier rank, else argmax. `tau` is per condition, fit on that
condition's dev failing scores (`threshold_for_rate`, conservative).

## Running jobs (do not touch)
ICE queue at this writing: `CL-*` closed-loop DepDAG (`DSCL_run.sbatch`), `CF*`
counterfactual (`DSPA_cf.sbatch`), `WL-c-gemma4` withlist scoring. Gemma CL shards
are pending. No new GPU job in this analysis.

## Stage 1b
Archived post-hoc, different candidate generator and mostly older models.
`notes/research/DS/04_existing_data_analyses.md`, `ds_existing_data_metrics.json`.
Use it as a separate population. Do not pool it with DS-Q.

## Semantic-role probe (already done; do not redo)
`notes/research/DS/ds_semrole_alf/report.md`. On ALFWorld, Qwen3.5's AUROC drop is
mostly shared with a non-goal mention of the object (`note_goal`); Mistral's is not.
That is a prediction-level fact about a different probe, not a DepDAG decision result.
