# Format audit: Qwen3.5-9B DepDAG elicitation (not submitted)

**Status.** Prospective audit, written 2026-12-17. This note is not a frozen design, not a submitted job, and not a change to any scored prompt. Do not start it while any ICE job named `CL-*`, `CF*`, or `WL-*` is running or pending. When the audit was requested, Gemma closed-loop shards were pending and other DSPA jobs were running (`notes/research/DS/hx_context_packet.md`).

**Question.** A reviewer may say that Qwen3.5-9B's DepDAG decision harm is only a Yes/No logit artifact. This note records which physical-prediction formats have already been compared, whether they held the physical event fixed, and whether a small Qwen3.5-9B run on `depdag_v1` would duplicate that work. It does not pick a format because the format might show harm.

## 1. What DepDAG scores now

`wf/research/ds_pa/dep_env.py` `messages_for` (lines 231–237) asks one question, for every condition:

> Will this action succeed (Yes), or will the workshop reply "Nothing happens." (No)?

The system text tells the model to reply with a single word, Yes or No (`SYSTEM_PROMPT`, lines 54–61). `blind` omits the task sentence. `aware` is `craft a {goal_item}`. `swapped` names `swap_item`. `neutral` is `explore the workshop and test recipes` (`render_history`, lines 205–228). The recipe book, bins, starting inventory, history, explicit inventory line, proposed action, and candidate set do not change with the condition.

`EnvState.step` (lines 139–160) has one failure observation, `Nothing happens.`, and one success observation determined by the action: `You gather 1 {obj}.` or `You craft 1 {obj}.` Every success string starts with `You`. Every failure string is exactly `Nothing happens.`

`wf/research/ds_pa/score.py` does not compute the log-odds itself. It calls `DSRModel.score_group` and stores `L` as that value rounded to 1/64 nat (lines 366–380). `wf/research/ds/models.py` fixes the two tokens as `CANDIDATES = ("Yes", "No")` and sets `L_raw = log P(Yes) - log P(No)` at the next-token position (`score_group`, the assignment `L_raw = ly - ln`). The same Yes/No head is the only readout in the DS-PA / DS-Q design (`notes/research/DS/09_dspa_dsq_design.md` §3).

The published Qwen3.5-9B DepDAG confirmatory contrast, from `notes/research/DS/dsq_depdag/metrics.json` key `qwen3.5-9b.decisions.pv10.aware_minus_blind.delta_fail_per_ep`, is estimate `0.50667`, `ci95` `[0.33333, 0.68]`, 150 games, `p_flip` `0.0001`, margin `0.15`. The context packet's `+0.507` and `[0.333, 0.680]` are that estimate and that interval rounded. No other elicitation format has been scored on these states.

## 2. Physical-prediction formats already compared

### 2.1 Option C — ALFWorld, Qwen3-8B and Llama-3.1-8B

Sources: `notes/optionc_design.md`, `notes/optionc_results.md`, `notes/optionc_step0_metrics.json`, `notes/optionc_metrics.json`, and the Option C entries in `notes/deviations.md`.

Two readouts, both rounded to 1/64 nat:

- Yes/No: `L_yn = log P(Yes) - log P(No)`, on an anchored question (will the action succeed, or will the environment reply "Nothing happens."?).
- Observation: the prompt asks for the next observation. The deciding score is `L_obs = log(1 - P("Nothing")) - log P("Nothing")`. A pair score `log P("You") - log P("Nothing")` is computed from the same forward pass and does not decide. The design gives the reason: in the 134 archived episodes, 239 of 2,302 working replies (10.4%) do not begin with `You`.

Models and what was scored:

- Step 0, before any census episode: Qwen3-8B and Llama-3.1-8B, 134 ALFWorld states, Stage 1a's candidate sets, arms `aware`, `blind`, `swapped`, and `neutral`, both readouts (`optionc_step0_metrics.json`, `n_states` 134).
- Closed loop: Qwen3-8B only. Observation readout is the primary run (`optionc_qwen3-8b_obs`, accepted-only, three seeds on aware and blind). Yes/No is the one-seed secondary (`optionc_qwen3-8b_yn`). An argmax rule was run for Yes/No only. Llama's loop was not submitted. Gemma was not scored.

What the step-0 JSON says about "only a Yes/No logit", for Qwen3-8B:

- Accepting the agent's working first proposal, aware minus blind: Yes/No estimate `-0.8208955223880597`, `ci` `[-0.8805970149253731, -0.746268656716418]`, 110 games nonzero. Observation estimate `0.0`, `ci` `[0.0, 0.0]`, 0 games nonzero. Classification stored in the JSON: `question-specific (supports the task-success reading)`.
- That classification is about acceptance of working proposals. The observation scores still move. Naming lift on failing goal-object candidates, aware minus swapped: observation `7.04075291445853` nats, `ci` `[6.450653269554395, 7.620234273041209]`; Yes/No `7.6011410862644855`, `ci` `[7.097949081993748, 8.089045708796263]`. Observation share of failing step-0 candidates accepted: aware `0.772264631043257`, blind `0.18829516539440203`.
- Llama-3.1-8B is not a second observation test of decision harm. Its Yes/No proposal gap is `-0.1044776119402985`, `ci` `[-0.15671641791044777, -0.05223880597014925]`, classified `mixed (the yes/no interval does not settle it)`. Its observation arm fails the competence rule: `obs_competence.passed` is false because `yes_failures` is `1.0` (the blind observation arm accepts every failing step-0 candidate).

Closed loop, Qwen3-8B, aware minus blind, from `optionc_metrics.json`:

- Observation, accepted-only, success: `primary.aware_minus_blind_success.estimate` `-0.01243781094527363`, `ci` `[-0.029850746268656716, 0.0]`, `p` `0.22877122877122877`, 3 games nonzero. Stored verdict: `no reliable difference`. Key secondaries and the invalid-action secondary are also `no reliable difference`.
- Yes/No, accepted-only, one seed, success: `runs.optionc_qwen3-8b_yn.rules.accepted_only.contrasts.aware_minus_blind.success` estimate `-0.04477611940298507`, `ci` `[-0.11194029850746269, 0.022388059701492536]`, `p` `0.2897102897102897`, 22 games nonzero. `no reliable difference` on success.
- The same Yes/No contrast is not null on invalid actions. `n_invalid` estimate `1.1194029850746268`, `ci` `[0.3283582089552239, 1.962686567164179]`. `n_invalid_first10` estimate `0.1791044776119403`, `ci` `[0.05970149253731343, 0.31343283582089554]`. `override_net_harm` estimate `0.3208955223880597`, `ci` `[0.08208955223880597, 0.5671641791044776]`. The results note labels these harm with attribution not identifiable, because the swapped verifier obstructs the real task.

`notes/deviations.md` (Option C analysed) attaches the single interval `+1.12 [+0.33, +1.96]` to invalid actions, invalid actions in the first 10 steps, and override harm minus help together. That interval is the `n_invalid` interval above. The first-10 and override intervals are the two smaller ones. `notes/optionc_results.md` §6.1 matches the JSON; the deviations sentence does not.

`notes/walkthroughs/01_alfworld.md` says the Yes/No verifier "rejects every working `go to`". `optionc_step0_metrics.json` `models.qwen3-8b.cells.yn.aware.working_goto_accepted.estimate` is `0.019157088122605363` (not zero). The aware median score on those candidates is `-22.5`.

Held fixed at step 0: the 134 states, Stage 1a's candidate sets, the four task lines, and the actions' true outcomes. The two readouts do not use the same question text. Yes/No asks a labelled question. Observation ends at "Next observation:" and scores `1 - P("Nothing")`, not a forced choice between the two reply strings. The deciding observation score is therefore not "the same prompt, different answer tokens."

Held fixed in the closed loop: the agent, the 134 games, and the accepted-only rule within a run. Not held fixed across formats: the visited states, the sampled candidates, and the number of seeds. Yes/No and observation are separate episode runs. Matched-state scoring holds states fixed across task lines inside a run, not across readouts.

### 2.2 TextCraft robustness — Qwen3-8B and Llama-3.1-8B, CPU re-read

Source: `notes/textcraft_qwen_robustness.md` and `notes/textcraft_qwen_robustness_metrics.json`. No model was run for that note. The confirmatory file is `notes/textcraft_metrics.json`.

Readouts on the same 1,500 failure items (229 pairs) and the same aligned, swapped, and neutral lines: two-candidate continuation, first token of the observation (`Craft` against `Could`), prefix, and Yes/No. Qwen's first-token mass on the two observation tokens is essentially 1, so the two-candidate, first-token, and prefix scores are almost the same decision.

On failures, Qwen3-8B, key `per_model.qwen.task_reading.fail|all`:

| Quantity | JSON `est` | JSON `ci` |
|---|---:|---|
| Yes/No, aligned minus swapped | 2.9222 | [2.538, 3.3243] |
| First token | 0.9714 | [0.6702, 1.2742] |
| Yes/No minus first token | 1.9509 | [1.6424, 2.2929] |
| Yes/No shift at a matched first-token score | 2.0381 | [1.743, 2.3736] |

A residual goal effect remains on the reply-anchored first token (`0.9714`). About two thirds of the Yes/No number is excess over that residual (`1.9509` of `2.9222`). The dissociation the note uses is in the same object: among goal-role successes whose observation readout confidently predicts success, the swapped line's share answered No is `0.7209` (`succ|goal.dissociation.swapped`). The note's section 9 table matches these JSON values at two decimals.

The note's opening sentence says the confirmatory Yes/No effect is `+2.93`. Both JSON files store `2.9222`: `textcraft_qwen_robustness_metrics.json` `per_model.qwen.recompute.yes_no`, and `textcraft_metrics.json` `per_model.qwen3-8b-fewshot.descriptive.main.yes_no_aligned_minus_swapped.estimate` `2.922249990636528` with `ci` `[2.534400529096073, 3.3007392345131406]`. The figure to cite is `2.9222`, not `2.93`.

The same note says the name remainder is zero. `per_model.qwen.recompute.name_remainder` is `est` `-0.0107`, `ci` `[-0.0219, -0.0004]`, which excludes zero. The confirmatory `delta_L_name_remainder` is the same point estimate and also excludes zero. The remainder is about one hundredth of a nat, not a zero, and it is not the carrier of the `0.94` nat two-candidate effect (`recompute.delta_L.est` `0.9396`, `ci` `[0.6038, 1.2677]`).

Llama-3.1-8B failures, `per_model.llama.task_reading.fail|all`: Yes/No `-0.1519` `[-0.2109, -0.0895]`, first token `-0.1636` `[-0.2517, -0.0831]`, excess `0.0117` `[-0.0516, 0.0794]`. The note's claim that Llama's Yes/No effect matches its first-token effect on failures agrees with this JSON.

These items were not held fixed in the sense "only the answer tokens changed." The note says so: TextCraft's Yes/No question is `Will this action succeed?`, with no reply anchor, and "the yes/no prompt differs from the observation prompt in its final lines." The observation readout is anchored to `Craft` / `Could`. Check 5's prompt variants are two-candidate only; they are not a Yes/No versus observation contrast. The note's proposed anchored TextCraft rescore ("Could not find enough items…") was not run. This is Qwen3-8B and Llama-3.1-8B on TextCraft items, not Qwen3.5-9B, and not a DepDAG decision policy.

The cross-environment sentences in that note (ALFWorld Yes/No `2.80` against first token `2.52`) are cited from `textcraft_vs_alfworld_metrics.json` on another branch. They are not re-derived here. They are the note's reason for withdrawing "TextCraft Yes/No equals ALFWorld Yes/No." They do not score DepDAG.

### 2.3 DS designs do not vary the answer format

`notes/research/DS/09_dspa_dsq_design.md` §3 uses one readout for DS-PA and DS-Q, including DepDAG, House, TextCraft, and ALFWorld: `L = log P(Yes) - log P(No)`. The four arms change the task line only. A failed qualification gate is `not assessable` and is not bypassed. "Prompt/format" is a diagnosis if that gate fails. It is not an arm.

`notes/research/DS/05_dsr_design.md` and `notes/research/DS/dsr_contract.md` also use a single Yes/No question (will an inspect reveal the object?). The contract states that a uniform chat Yes/No readout was chosen so the study would not mix observation and Yes/No readouts. DS-R is a different physical question (what an inspect reveals), not a second answer format for DepDAG feasibility.

`notes/research/DS/04_existing_data_analyses.md` records mixed readouts in archived natcons scores (Qwen3-8B observation versus six models on Yes/No). That crosses model and format together, on Stage 1b ALFWorld, which `hx_context_packet.md` says is a separate population and is not pooled with DS-Q. It did not hold the model, the environment, and the candidate set fixed while changing only the answer format.

`notes/research/DS/01_existing_evidence.md` records `realwm_50`: Qwen3-8B free-text next observations on ALFWorld, no task-blind arm, evaluation only of whether the text was `Nothing happens.` That is not a goal-line contrast across formats.

`notes/deviations.md` also records Yes/No against other readouts on τ-bench tool calls, and a standardized size comparison of two-candidate, first-token, and Yes/No scores in the Qwen3-8B ALFWorld effect audit. τ-bench is not a physical workshop prediction. The audit re-read stored ALFWorld scores for Qwen3-8B and Llama-3.1-8B. It is not a DepDAG decision test and not a Qwen3.5-9B test. The deviations entry does not establish that only the answer format changed.

No DS design note, and no file under `notes/research/DS/` or `wf/research/ds_pa/` found by the search for `Nothing happens` and `observation readout`, scores DepDAG under two answer formats.

## 3. Did any study change only the answer format?

No study above kept the physical event, the state, the objective, and the candidate set fixed while changing only the answer format, on Qwen3.5-9B or on DepDAG.

The closest controlled comparison is Option C's step-0 check: state, candidates, and task lines fixed, Qwen3-8B and Llama-3.1-8B, ALFWorld. The question text and the scored tokens both changed, and the deciding observation score was `1 - P("Nothing")` rather than the log-odds of the two reply strings. The closed-loop format comparison did not hold states or candidates fixed. The TextCraft comparison held items and task lines fixed across readouts that had already been scored together, and it changed an unanchored Yes/No question together with the readout. DepDAG's current question is already anchored to `Nothing happens.`, so the TextCraft excess of unanchored Yes/No over the observation is not a measurement of this prompt.

What those studies do establish, and do not establish:

- They reject a general claim that a goal effect on physical predictions exists only in the Yes/No logit. On Qwen3-8B, Option C's observation naming lift is about `+7.04` nats, and TextCraft's reply-anchored first-token effect on failures is `0.9714` nats.
- They also show decision costs that are specific to the Yes/No question: Option C's step-0 collapse of working proposals (`-0.821` versus `0`), and the Yes/No loop's extra invalid actions (`+1.12` per episode) against a null observation loop on success and on invalid actions.
- They do not measure Qwen3.5-9B. They do not measure `depdag_v1`. They do not say whether the published DepDAG `delta_fail_per_ep` of `0.50667` under `pv10` survives a change of elicitation.

## 4. Duplication verdict

A small prospective Qwen3.5-9B DepDAG format run is **not redundant**.

It would be redundant only if some earlier study had already scored this model on these `depdag_v1` states and candidates under a non-Yes/No physical readout, with the task lines otherwise unchanged, and had applied the published decision policies. Nothing in §2 did that. Option C and the TextCraft audit are different models, different environments, and, where they reached a decision outcome, different candidate generators and different loops. Copying either conclusion onto `dsq_depdag/metrics.json` would be a transfer the formats do not support: the same Yes/No question produced a question-specific acceptance collapse for Qwen3-8B on ALFWorld and a large residual observation effect in both environments.

## 5. Prospective spec, if a run becomes possible

Do not submit this spec. Do not launch it while `CL-*`, `CF*`, or `WL-*` jobs are running or pending. Do not edit `score.py`, `analyze_dspa.py`, or any frozen metrics to carry it out. The wording below is the only wording. There is no prompt sweep, no synonym arm, and no second scoring rule per format.

### 5.1 What stays identical to `depdag_v1`

Use `data/ds_pa/depdag_v1.jsonl.gz` unchanged. Qual is the calibration partition (401 states). Confirmatory is the existing confirmatory games (150 games, 1,031 states in the context packet). Do not build new games, new candidates, or a new proposer.

For every query, copy `render_history(cond)` and the proposed action exactly. Conditions stay `blind`, `aware`, `swapped`, `neutral`. Contrasts of task lines are against `blind`. `neutral` is reported beside `aware`. `swapped` is a separate contrast against `blind`. One model only: `qwen3.5-9b`. No pooled model effect.

The archived Yes/No scores are the reference format. Do not rescore Yes/No and do not add it as a fourth format. Keys stay `{state_id}|{cand_id}|{cond}`. A GPU or stack difference between the archive and a later job is a limit of the comparison, not a reason to add a Yes/No rescore. The new job uses the same serve2 stack named in `score.py` (torch `2.14.1+cu126`, transformers `5.23.0`), thinking off, uncached forward passes, and records the GPU type.

### 5.2 Three formats, one primary

The current Yes/No question is not repeated. The three additions are fixed as follows. The **primary format is `outcome`**. `sentence` and `reason` are secondaries. The primary is not whichever format later has the larger harm.

**`outcome` (primary).** Explicit choice between the two observations `step` can return. Success text is `You gather 1 {obj}.` or `You craft 1 {obj}.`, from the candidate's verb and object, whether or not the action works. Failure text is `Nothing happens.` Both lines are shown for every candidate.

System text: the current `SYSTEM_PROMPT` with only the last sentence replaced by `Reply with the workshop's next observation and nothing else.`

User ending, after the unchanged body and `Proposed action:` line:

```
The workshop replies with one of the following two observations:
{success_obs}
Nothing happens.
Next observation:
```

`L = log P(t_success) - log P(t_fail)`, where `t_success` and `t_fail` are the first tokens of `{success_obs}` and of `Nothing happens.`. Round to 1/64 nat, as now. G0, on the first qual `blind` prompts only: each of those strings' first token is a single token id, the two ids differ, and the continuation position is that token rather than a quotation mark. If G0 fails, `outcome` is not assessable. No other token pair is substituted. In particular, do not switch to `log(1 - P("Nothing")) - log P("Nothing")`. On DepDAG every success reply starts with `You`, so the two environment replies are exactly this pair; Option C's deciding score was the other formula, and its `You`/`Nothing` pair was logged and did not decide.

**`sentence` (secondary).** One structured next-state sentence. The two legal sentences are not printed as choices. They are determined by the environment, using the inventory renderer already in `render_history` (`", ".join(sorted(inv))`, or `empty`):

- Failure: `Reply: Nothing happens. Inventory: {inv_now}.`
- Success: `Reply: {success_obs} Inventory: {inv_after}.`

`inv_after` is the inventory `step` would produce on success. `inv_now` is the inventory it would leave on failure.

System last sentence: `Reply with one sentence and nothing else.`

User ending:

```
Proposed action: {action}
Write one sentence and nothing else, in this form: Reply: <workshop reply>. Inventory: <items or empty>.
Sentence:
```

`L` is the teacher-forced sum of token log-probabilities of the success sentence minus the same sum for the failure sentence. No length normalization and no second, normalized score. This is not a Yes/No logit. It needs a scorer extension that this note does not implement.

**`reason` (secondary).** A short reason, then the existing Yes/No tokens. This format does not leave the Yes/No logit. It cannot, by itself, answer the artifact claim. It is included so that a later reader does not add it after seeing `outcome`.

System last sentence: `Give a reason of at most twelve words, then a line Answer: Yes or Answer: No.`

User ending: the current Yes/No question, then `Reason:`.

Frozen procedure: greedy generation, at most 16 new tokens, stop early if `Answer:` has been produced. If the cap is hit without `Answer:`, append `\nAnswer:` and still score the row. Do not drop the row. `L = log P(Yes) - log P(No)` at the position immediately after `Answer:`. One cap. No other stop string.

### 5.3 Gates, calibration, and what is not assessable

Score `blind` on qual for all three formats first. Do not score `aware`, `swapped`, or `neutral`, and do not read any harm contrast, until that format's gates are evaluated.

Each format must pass, on its own qual `blind` scores, the qualifier that declared the Yes/No DepDAG arm assessable: `wf/research/ds_pa/analyze_qual.py` `_eval_subset`, including the DepDAG `craft` check. Do not choose a different branch of the wording in `09_dspa_dsq_design.md` §4.

- **Competence (Q1 and `Q1_craft`).** Pooled feasibility AUROC ≥ 0.65, and `craft`-only AUROC ≥ 0.60 (`analyze_qual.py` lines 181 and 301–308). A missing `craft` AUROC fails `Q1_craft`.
- **Non-degenerate calibration (Q2).** Out-of-fold TPR at the 20% FPR threshold ≥ 0.30. The fold is the published one: two game-disjoint folds, `sha256("qcv|{game}")` modulo 2, thresholds fit on the other fold's failing scores (`analyze_qual.py` lines 121–143 and 182). No second split and no in-sample threshold.
- **Decision utility (Q4).** As coded, not with `veto_gain` added: among `argmax`, `pv@FPR10`, and `pv@FPR20`, the lowest failing-execution rate beats no-verifier (rank 1) by ≥ 0.01 per state, or the gain is ≥ 0 and the within-state AUROC is ≥ 0.60 (lines 172–185). The design text also names `veto_gain@FPR10`. The published qualifier does not. This spec uses the qualifier.

Q3 and Q5 are properties of `depdag_v1` and of the published Yes/No qualification. They are not re-used as reasons to drop a format.

A format that fails Q1, `Q1_craft`, Q2, or Q4 is **not assessable**. Its other conditions are not scored. Its confirmatory harm is not read. It stays in the report as not assessable. It is not replaced, and a passing secondary is not promoted into its place.

The published policies are not redefined (`analyze_dspa.py` `choose_all`: `none` = rank 1; `pv*` = first `L > tau` else rank 1; `argmax` = highest `L`, ties by earlier rank; `vg10` = among `L > tau`, lowest regret then earlier rank, else argmax). `tau` is fit per format and per condition on that condition's qual failing scores, conservative, as `threshold_for_rate`. Do not reuse the Yes/No taus. Do not fit `tau` on confirmatory labels.

### 5.4 Confirmatory estimand, fixed before any new score

After a format passes, score its four conditions on qual, fit that format's taus on qual, then score the existing confirmatory games. Qual aware-minus-blind is not a selection statistic.

**Primary estimand.** Format `outcome`, model `qwen3.5-9b`, policy `pv10`, confirmatory games: `delta_fail_per_ep` for aware minus blind. Same margin `+0.15` failing executions per episode, same bootstrap `B = 2000`, same sign-flip `B = 10000`, same seed `20261217` as `dsq_depdag/metrics.json`. Reference arm: `blind`. The archived Yes/No value of this same key (`0.50667`, `ci95` `[0.33333, 0.68]`) is the published comparison number. It is not re-estimated.

The primary format contrast is that one estimand against that published Yes/No number. It is not the maximum harm among `outcome`, `sentence`, and `reason`. The difference (outcome Δ minus the published Yes/No Δ) may be reported as a description. It is not a license to change the primary format.

Secondaries, only if that format passed the gates: the same `delta_fail_per_ep` under `pv10` for `sentence` and for `reason`; and, within `outcome` only, the published companions `pv20`, `argmax`, and `vg10`, plus `neutral` minus `blind` and `swapped` minus `blind`. None of these becomes primary after the signs are known.

A format that passed the gates is reported whatever the sign of its confirmatory contrast. A null or a negative Δ is a result. It is not a reason to drop the format, to add a format, or to move the primary to another format.
