# Context packet: Paper A conditional downstream harm (CPU explanatory)

Facts only. No expected mechanism. Worktree
`/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-paperA-explanatory`
branch `research/paperA-explanatory` at `43efc25` (same tree as `research/paperA-downstream`).
Do not edit the dirty checkout `text-wm-research-paperA-downstream`. Do not edit frozen
metrics, reports, `analyze_dspa.py`, `analyze_hx.py`, `analyze_dscl.py`. Import them.
CPU only. Python: `text-wm-pilot/.venv/bin/python`. No GPU, ssh, sbatch, model download, API.

## Question
Under what conditions does a goal-induced change in a feasibility prediction change
the action and the execution cost? The locked margin-to-tau rule failed. Do not retune it.

## Binding rules
- Frozen gates and published verdicts stay. New work is explanatory.
- A failed gate is "not assessable", never bypassed. DS-CL-LLM `steps_used` gate FAILED.
- Every model separate. Contrasts against `blind`; report `neutral` beside `aware`.
- Metrics JSON wins over prose. If a recomputed published point estimate disagrees
  with the JSON named below by more than 1e-4, stop and record the mismatch.
- `corr_*`, `sham_*`, oracle, and any use of `works` / `useful` / `feas` as a
  selection target are diagnostic, not deployable.
- Previously inspected data are not pristine confirmation. HX already used DepDAG
  qual for the rule, the even confirmatory half as the confirmation half, and
  withlist/house as transfer. Label new splits as cross-fit or held-out reanalysis.
- Do not pool models. Do not fit a scaling law. No AI attribution.

## Locked failed rule (do not rewrite)
`notes/research/DS/11_hx_spec.md` and `hx/report.md` §2. Margin-to-tau reads four
DepDAG-qual numbers: within-state mean margin (mean score on working candidates
minus mean score on failing candidates) under blind and aware, and the fraction of
failing and of useful candidates with `|L_aware - tau_aware| <= 0.5`.
Harm iff blind margin exceeds aware margin by ≥ 0.5 nat AND aware near-tau fraction
is strictly higher for failing than for useful. Benefit is the opposite pair.
Otherwise neither. Classes: Mistral benefit; Qwen3-8B, Qwen3.5-9B, Gemma neither.
Even-half confirmation only for Gemma's "neither". Qwen3.5 even-half pv10 fail
`+0.423 [0.192, 0.667]`. The rule does not explain that harm.

## Published anchors (aware − blind). JSON wins.
DepDAG confirmatory, 150 games, `notes/research/DS/dsq_depdag/metrics.json`:

| model | fail pv10 | regret pv10 | fail pv20 | fail argmax | regret argmax | regret vg10 |
|---|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | +0.080 | −0.553 | +0.207 | +0.100 | −0.480 | −0.287 |
| qwen3-8b | −0.347 | −0.793 | −0.147 | −0.267 | −0.780 | −0.680 |
| qwen3.5-9b | +0.507 [0.333, 0.680] | +0.180 [−0.020, 0.367] | −0.080 [−0.267, 0.087] | +0.567 | −0.253 | +0.700 [0.527, 0.880] |
| gemma4-31b-it | −0.140 | −0.067 | −0.047 | 0 | −0.653 | 0 |

Qwen3.5 pv10 changed states 386; fail reversals 129/53; regret 145/118.
HX class table (priority fallback, inflation, suppression, other), Qwen3.5 pv10:
fallback 86 (fail harm 68), inflation 39 (33), suppression 183 (28), other 78 (fail benefit 53).
pv20 reversal classes were NOT computed. That is a gap.
Neutral−blind DepDAG Qwen3.5 pv10 fail −0.053 [−0.167, +0.060].

DS-CL controlled, `notes/research/DS/dscl_depdag/metrics.json`, pv10 steps aware−blind:
Qwen3.5 +2.678 [2.372, 2.994]; Mistral −0.222; Qwen3-8B −2.017 but A−N +1.011
(N−B −3.028); Gemma +0.089. All four pass `blind < none`. 100% win, 0 censored.
Qwen3.5 depth×mode (final report §3.1): explicit d2/d3/d4 +1.93/+2.60/+3.67;
history_only +2.00/+2.17/+3.70. Recovery 71.7% blind vs 55.5% aware
(`dscl_depdag/trace_recovery.json`).

DS-CL-LLM, `dscl_llm_depdag/metrics.json`, Qwen3.5 only, N=120:
steps A−B −0.133 [−1.133, +0.859], gate FAIL not assessable.
Secondary: fails/ep +0.958 [+0.242, +1.734]; unnecessary/ep −0.992 [−1.834, −0.125].
`secondary_diagnostics.json` upper CI on fails is +1.725 (seed difference 0.009).
Point estimates identical. Do not treat the two CIs as a contradiction of the point.

withlist fresh fail pv10: Mistral +0.257, Qwen3-8B +0.607, Qwen3.5 +0.629, Gemma −0.021.
Withlist regret does NOT reproduce: 3114/6325 confirmatory candidates lack `regret`.
Do not impute it. House D1 fail pv10: Mistral +0.075 (below SESOI 0.15), others ~0.

## Code that must not be redefined
`analyze_dspa.py` `choose_all`: `none` = rank 1; `pv*` = first `L>tau` else rank 1;
`argmax` = highest `L`, ties earlier rank; `vg10` = among `L>tau`, lowest regret
then earlier rank, else argmax. `tau` per condition, FPR on that condition's dev
failing scores, conservative (`threshold_for_rate`).
`analyze_hx.py` `classify_change` lines 109–137: fallback if no aware acceptance and
chosen rank is 1; inflation if chosen fails, aware accepts it, blind rejects it, and
its rank is earlier than blind's choice; suppression if blind's choice works and
aware rejects it; else other.
`dep_env.py` `regret = max(0, 1+ctg_after−ctg_before)`, `useful = works and ctg decreases`.
Yes/no log-odds question is physical success, not utility (`dep_env.py` `messages_for`).

## Raw artifacts that exist
Archive root: `.../text-wm-runs-archive/research_2026-12/DSPA/runs/`.
Scores: `{qual,conf}_depdag`, `qual_house`, `conf_house_d1`, `{qual,conf}_nolist`,
`{qual,conf}_textcraft`, `conf_withlist`, `semrole_alf`. No `qual_withlist` directory.
Items in this worktree `data/ds_pa/`: `depdag_v1.jsonl.gz` (qual 401 states, conf 1031),
`house_qual_v1`, `withlist_fresh_v1`, `textcraft_qual_v1`, `nolist_valid_seen_v1`,
`semrole_alf_v1`.
Closed loop: `dscl_depdag/{model}/episodes_shard*.jsonl` (4 models),
`dscl_llm_depdag/qwen3.5-9b/episodes_shard*.jsonl`, `dscl_dev_td`, `dscl_dev_llm`,
`dscl_depdag_sham`. Episode keys include `steps_used`, `n_fails`, `n_feas_acc`,
`n_infeas_acc`, `n_useful_rejected`, `n_all_rejected_fallback`, `opt_steps`,
`won`, `censored`, `depth`, `obs_mode`, `trace`. LLM episodes also have
`n_unnecessary_actions`, `n_useful_prereq_proposed`, `n_parse_fallback`.
A scored trace step looks like
`{"t", "cands", "feas", "chosen_idx", "action", "ok", "fb", "scores": {"L", "tau", "acc"}}`.
Some steps have `scores: {}` (policy has no logit, e.g. none/oracle). Do not invent scores.
CF replay dirs exist for Mistral and Qwen3.5 only (`cf_withlist_*_{1step,h5}`).

## Estimand distinctions already on record
Fixed-trajectory decision (DS-Q / withlist): one logged state, counterfactual pick.
One-step replay (CF1) and H=5 unverified continuation (CF5) are not closed loop.
DS-CL is actual closed-loop execution under `topdown_chain` (not `propose_candidates`).
DS-CL-LLM is a different proposer. Arithmetic cancellation of fails and unnecessary
steps is not a causal mediation estimate. `corr_supp` on DS-CL recovered the step
harm; on DS-CL-LLM it removed excess fails and restored unnecessary actions.
Those are different interventions on different state distributions.

## What this packet does not contain
No new classification rule, no retuned threshold, no claim that proposer relevance
cancels the cost. Those are questions for the analyses, not facts.
