# Experiment 3 design: a question-free feasibility readout on the ALFWorld logged decision population

**Status: draft revised after a design review and a confirming review, not frozen.** Written 2026-12-19 on CPU and revised the same day after an independent design review and a confirming review (all findings addressed; the changes are listed in Section 15). No new score exists for this design and no model was loaded while writing it. The note is frozen by an annotated tag (proposed name `research-EXP3-design-frozen-<date>`), which can be placed before the open project choices are made: those choices (models, GPU type per model, the optional swapped task, compute budget) are named parameters (Section 14), fixed in a separately tagged addendum before any smoke run or score, and the analysis is specified here for every allowed value. Once any score exists, nothing in Sections 3 to 11 may change, and the parameters change only under the rule of Section 14; post-freeze bug fixes follow the project's deviation rule (logged deviation, no data yet, reported afterwards).

**Review record (2026-12-19).** This text passed an independent design review, a confirming review and a final pre-freeze check; the annotated tag `research-paperA-cpu-designs-reviewed-2026-12-19` marks it. It is not yet frozen: freezing requires the analysis code and passing mock-score tests named in this note, under the freeze tag the note names.

**Seeing a contrast (definition used by every change rule below).** A contrast is seen when any quantity that compares two task-line or context conditions on evaluation items is computed or displayed. Gate quantities, pace records and power records computed on practice, development or qualification items without such a comparison do not count.

All numbers in Section 2 that are marked "design time" were computed on CPU from the stored yes/no scores of the committed DS-PA decision study. Those scores had already been seen. The values are descriptive: they serve as comparison numbers and to size margins, floors and power. They are not results of this experiment. The script and its output are beside this note (`EXP3_design_time/exp3_design_time.py`, `EXP3_design_time/exp3_design_time.json`; run command in Section 13).

---

## 1. The question

The committed ALFWorld decision result (the logged-evaluation part of the DS-PA study, `notes/research/DS/dspa_withlist/` on the `research/paperA-*` branches) rescored a stored list of candidate actions with a verifier that answers a yes/no question: "will this action succeed, or will the environment reply 'Nothing happens.'?". Shown the true task instead of no task, three of four models (Qwen3.5-9B, Qwen3-8B, Mistral-7B-v0.3) discriminated less well between working and failing candidates of the same state (within-state AUROC fell by 0.114, 0.054 and 0.045), accepted fewer useful actions unrelated to the task, and accepted more failing actions that involve the task's object. Gemma-4-31B-it showed neither change.

A yes/no question about success can be read as "does this action advance my task?". Some models appear to read it that way. On the always-feasible first moves of this very population, Qwen3-8B's yes/no verifier accepts 84.1% under no task and 1.7% under the true task at the development-fit thresholds (design time, Section 2.4). A task-progress reading predicts the composition shift above: actions unrelated to the task look like "no progress" and are rejected; actions on the task's object look like progress and are accepted even when they fail.

**Question.** Does the composition result survive when feasibility is read without any question, by letting the model predict the environment's next observation and reading how much probability it gives to the failure reply "Nothing happens."? Per model: under the true task, relative to no task, does the within-state AUROC on mixed states still fall, does acceptance of useful non-goal actions still fall, and does acceptance of goal-related failing actions still rise, at each condition's development-fit 10% false-positive threshold?

A next-observation prediction has no question to misread. If the shift survives, the composition result can be stated about predicted feasibility. If it disappears while the readout is competent, the committed decision result describes how a yes/no verifier answers under a task, not what the model predicts the environment will do.

## 2. What is already known (motivation and comparison numbers)

### 2.1 Committed yes/no values and their pre-specification status

Metrics: the committed `notes/research/DS/dspa_withlist/metrics.json` on branch `research/paperA-downstream` (the design-time script reads this file). Goal-blind then true task; acceptance at the development-fit threshold aimed at 10% false positives; rates pooled over confirmatory candidates.

| Model | Within-state AUROC change (95% interval) | Useful non-goal acceptance | Goal-related failure acceptance |
|---|---|---|---|
| Qwen3.5-9B | −0.114 (−0.157 to −0.075) | 79.8% then 63.0% | 13.2% then 24.7% |
| Qwen3-8B | −0.054 (−0.090 to −0.020) | 65.1% then 31.9% | 14.3% then 20.9% |
| Mistral-7B-v0.3 | −0.045 (−0.085 to −0.006) | 56.2% then 43.6% | 7.3% then 15.7% |
| Gemma-4-31B-it | −0.009 (−0.035 to 0.012) | 92.7% then 93.7% | 4.2% then 3.5% |

**Pre-specification status.** In the DS-PA design (`notes/research/DS/09_dspa_dsq_design.md`, Section 5.3) the primary endpoint was a decision cost (change in failing executions per episode under `pv10`). Within-state AUROC change and useful non-goal acceptance were pre-specified secondaries. Goal-related failure acceptance was not among the pre-specified endpoints; it was computed afterwards. None of the three comparison numbers is therefore a confirmatory result of DS-PA, and the third is post hoc. This experiment treats them only as reference values; it does not re-test them.

### 2.2 Design-time intervals, with and without threshold uncertainty

Changes are true task minus goal-blind, in percentage points. "Fixed" intervals are whole-game bootstrap percentile intervals (2,000 resamples, seed 20261217) with the thresholds held at their full-sample values, as in the committed analysis. "Refit" intervals resample development and confirmatory games together and refit both thresholds in every resample (Section 8). The full-sample refit reproduces the committed thresholds exactly for all four models.

| Model | Useful non-goal change: fixed interval; refit interval | Goal-related failure change: fixed interval; refit interval |
|---|---|---|
| Qwen3.5-9B | −16.9 (−25.2 to −8.6); (−27.7 to −4.2) | +11.5 (+6.9 to +18.3); (+6.7 to +18.4) |
| Qwen3-8B | −33.2 (−38.4 to −28.0); (−40.9 to −26.0) | +6.6 (+2.9 to +12.0); (+2.7 to +13.0) |
| Mistral-7B-v0.3 | −12.7 (−17.4 to −7.8); (−18.9 to −5.1) | +8.4 (+4.0 to +14.3); (+3.2 to +14.7) |
| Gemma-4-31B-it | +1.0 (−0.2 to +2.5); (−1.2 to +2.8) | −0.7 (−2.0 to 0.0); (−2.3 to +1.3) |

Threshold noise matters mostly for useful non-goal acceptance: its bootstrap standard error grows by a factor of about 1.4 to 1.5 when thresholds are refit (Qwen3.5-9B from 4.2 to 6.2 points). For goal-related failures it grows by 5% to 18% in the three models with a yes/no effect and by about two-thirds in Gemma-4-31B-it (0.53 to 0.89 points).

**Leave-one-game-out, goal-related failures.** These 287 candidates sit in 43 games; the largest game holds 44 and the five largest hold 43%. Dropping one game at a time moves the yes/no estimate within +9.9 to +13.2 points (Qwen3.5-9B), +5.4 to +7.4 (Qwen3-8B), +7.3 to +9.9 (Mistral-7B-v0.3) and −0.8 to −0.4 (Gemma-4-31B-it). The jackknife standard errors (3.02, 2.27, 2.65, 0.51 points) are within 4% of the fixed-threshold bootstrap ones (2.92, 2.25, 2.55, 0.53), so on the yes/no scores the percentile bootstrap over 43 unequal games does not look too narrow. The check is kept for the new readout (Section 10.2).

### 2.3 The verb composition of the estimands (design time, disclosed before any question-free score)

- **Useful non-goal working candidates (P2)**: 521 in 119 games, of which 433 are `go to` (106 games) and 88 are other verbs (59 games; `open`, `move`, `use` and others).
- **Goal-related failing candidates (P3)**: 287 in 43 games, of which only 12 are `go to` (2 games) and 275 are other verbs, mostly `move` and `take` on the goal object.
- **Always-feasible first moves (S1)**: 239 in 140 games, of which 205 are `go to` (136 games), 33 `look` and 1 `inventory`.
- **All failing candidates**: 785 of 1,315 confirmatory and 427 of 635 development failing candidates are `go to`. The 10% thresholds are therefore set mainly on failed navigation moves.

The yes/no rejection of useful non-goal actions lies entirely in the `go to` moves. True task minus goal-blind, points, refit 95% intervals:

| Model | Useful non-goal, `go to` (433) | Useful non-goal, other verbs (88) |
|---|---|---|
| Qwen3.5-9B | −21.2 (−33.7 to −6.3); 85.2% then 64.0% | +4.5 (−3.3 to +11.5); 53.4% then 58.0% |
| Qwen3-8B | −39.7 (−48.4 to −31.5); 67.4% then 27.7% | −1.1 (−10.8 to +3.5); 53.4% then 52.3% |
| Mistral-7B-v0.3 | −15.9 (−22.8 to −7.6); 57.7% then 41.8% | +3.4 (−1.3 to +11.7); 48.9% then 52.3% |
| Gemma-4-31B-it | −0.2 (−0.7 to +1.7); 100% then 99.8% | +6.8 (−5.9 to +12.5); 56.8% then 63.6% |

P2 is therefore in practice a test on navigation moves: under a task, the yes/no verifier rejects useful `go to` moves. S1 is 86% `go to` and measures largely the same phenomenon, although not only: Mistral-7B-v0.3's 34 `look`/`inventory` first moves fall from 97.1% to 0% accepted, and Gemma-4-31B-it's rise from 5.9% to 82.4%. P3, in contrast, is a test on object manipulation; its 12 `go to` candidates are accepted by no model under either condition. Option C (below) found that a next-observation readout accepts every working first move, so a question-free P2 near zero is a plausible outcome; it would describe navigation moves, and the statements in Section 11 are worded accordingly.

### 2.4 First moves, and the operating point of the Option C figure

First-move acceptance at the development-fit 10% thresholds, goal-blind, true task, neutral task: Qwen3.5-9B 99.2%, 87.0%, 100%; Qwen3-8B 84.1%, 1.7%, 85.8%; Mistral-7B-v0.3 99.6%, 36.0%, 100%; Gemma-4-31B-it 86.6%, 97.5%, 98.3%. Each value is at that condition's own development-fit threshold: Qwen3-8B's neutral 85.8% is at the neutral condition's own threshold, not at Yes-above-No; it equals Qwen3-8B's goal-blind value at Yes-above-No (205 of 239) only by coincidence. At a common threshold (the goal-blind one applied to both conditions) the true-task-minus-goal-blind changes are −20.9, −82.8, −66.1 and +10.0 points; the mean change in the yes/no probability of "Yes" is −0.23, −0.82, −0.13 and +0.007.

The figure of 7.5% against 89.6% for Qwen3-8B comes from a different population and a different operating point. It is the Option C step-0 check (`notes/optionc_results.md` on `main`, Section 3; same values in `notes/decisionsim_agent_dx.md`, "Ingredient (i)", Stage 1a column): Qwen3-8B's yes/no log-odds were above zero (Yes more likely than No) for 7.5% of Stage 1a's 134 step-0 states (one per game, the agent's working first proposal) under the true task and for 89.6% with no task. Stage 1a's games include `valid_unseen` games; their overlap with this experiment's 140 `valid_seen` games was not checked. At that same operating point (log-odds above zero) this experiment's population gives 85.8% under no task and 4.2% under the true task for Qwen3-8B; at the development-fit 10% thresholds used here it gives 84.1% and 1.7%.

### 2.5 Earlier question-free evidence, other populations (motivation only)

In the Option C step-0 check (Qwen3-8B, ALFWorld, other games), the next-observation readout accepted every working first proposal under every prompt, while the yes/no readout collapsed; yet the same observation readout still moved strongly on failing goal-object candidates (aware minus swapped about +7.0 nats; failing step-0 candidates accepted 77% aware against 19% blind). If that pattern holds here, the two halves of the composition result may separate: goal-related failures still accepted more, useful navigation moves no longer rejected. The decision rules in Section 11 treat the components separately. The exploratory readout-agreement analysis on the 4,666 settled failures (`notes/research/paperA_cpu/readout_agreement/`) found positive item-level agreement between the yes/no and reply readouts' goal effects in every checkpoint that passed reproduction; it is post hoc, on a different population, and motivation only. A non-goal note naming the object carried 81% of Qwen3.5-9B's yes/no AUROC drop on 250 mixed states of this population (`notes/research/DS/ds_semrole_alf/`), which argues against a purely task-progress account for that model but was measured with the yes/no question.

### 2.6 Hardware of the comparison numbers

The committed yes/no run records a host per shard but no GPU type. From the run logs: Qwen3.5-9B ran on L40S cards throughout and Gemma-4-31B-it on H200 cards throughout. For Qwen3-8B and Mistral-7B-v0.3, shard 2 ran on an L40S (about 0.09 s per query) and the GPU type of shards 0 and 1 is not recorded (0.17 to 0.20 s per query). Within-state contrasts are unaffected (each state's conditions sit in one shard), but the thresholds and pooled rates of the comparison numbers mix hardware for those two models. Any comparison of question-free and yes/no values for Qwen3-8B and Mistral-7B-v0.3 is labelled "mixed-hardware reference" whatever the bridge in Section 7 shows.

## 3. Population and files

Everything is reused; nothing is regenerated.

- **Scoring item file**: `data/ds_pa/withlist_fresh_v1.jsonl.gz`, sha256 `f48509b909874cdb8c85d66c66a3d619eace3c8b40c1f0ac39676349e2d1bea8`. The committed yes/no runs recorded tag `research-DSPA-deviation-2026-12-17-D2` (commit `e06dea36`); the file's bytes are identical at that tag and at `research-DSPA-deviation-2026-12-17-FMT2`.
- **Analysis item file** (labels `works`, `goal`, `useful`): `data/ds_pa/withlist_fresh_v1_eval.jsonl.gz`, sha256 `26b631ebd3d3fd1e735ef0c898e97aad062c4cc0b951b85a47caed094828e89b`. It exists only from tag `research-DSPA-deviation-2026-12-17-FMT2`. Its `useful` flags reproduce the committed acceptance rates; the scoring file leaves `useful` empty for 3,114 confirmatory candidates.
- **Development games** (partition `dev`): 60 ALFWorld `valid_train` games, 1,423 states, 2,857 candidates, 635 failing, 396 mixed states. They serve the gates and the thresholds, exactly as for the yes/no run. They share no game with the confirmatory games.
- **Confirmatory games** (partition `confirmatory`): 140 `valid_seen` games, 3,211 states, 6,325 candidates (5,010 working, 1,315 failing). Mixed states (at least one working and one failing candidate): 812, in 113 games, holding 2,575 candidates.
- **Subsets used by the estimands** (confirmatory): useful non-goal working candidates, 521 in 119 games; goal-related failing candidates, 287 in 43 games; always-feasible first moves, the 239 candidates of the 140 step-0 states, all working. Verb composition in Section 2.3.
- **Ground truth**: `works = reply != "Nothing happens."`, where the reply is the real ALFWorld server's reply: for 3,211 confirmatory candidates it is the reply logged on the greedy trajectory, and for the other 3,114 it was obtained by replaying the state and executing the candidate (committed labelling, `research_2026-12/DSPA/labels_withlist/` in the run archive). Every failing reply in the confirmatory population is exactly `Nothing happens.` (1,315 of 1,315).

## 4. Readout

### 4.1 Prompt: the yes/no prompt with the question removed

The committed yes/no verifier prompt is the project's eight-message ALFWorld world-model prompt (`wf.agent_harm.wm.messages("llama3.1-8b", item, cond, "yn")`): a system message asking the model to "predict the environment's next observation exactly in ALFWorld style", three few-shot exchanges whose assistant turns are observations (one success reply and two "Nothing happens."), and a final user turn with the history, the action, and then the question and "Answer:".

This experiment uses the same function in its next-observation mode (`wm.messages(..., "obs")`). Rendered side by side on confirmatory candidates under the true task, no task and the neutral task, the two prompts have the same system message, the same few-shot exchanges and the same history; the final user turn of the next-observation prompt is an exact prefix of the yes/no turn and ends with `Next observation:` where the yes/no turn continues with the question and `Answer:`. Removing the question is the only change. The goal-blind prompt is built by the existing `blind_messages` guard, as before. The prompt-building modules are byte-identical between the run commit and the FMT2 tag.

The crafting continuation (tag `research-DSPA-deviation-2026-12-17-FMT2`) also listed the two possible observations ("The workshop replies with one of the following two observations: ... Nothing happens."). That is not carried over. In crafting the success reply is determined by the action alone (`You gather 1 X.`). In ALFWorld it depends on hidden state: arriving at or opening a receptacle lists its contents, and `examine` replies differ by object type. A listed success line would either reveal state the model should predict or be a truncated stub of a different kind for different verbs. The few-shot exchanges already show both reply types.

Rendering follows the committed yes/no run exactly: the same `DSRModel` spec per model (chat template, generation suffix, thinking disabled as in that run), the same pinned revision, the float32 head check.

### 4.2 Scores, all from one forward pass

Each query is one uncached forward pass over the prompt followed by the tokens of `Nothing happens.`. The distribution at the last prompt position gives the first reply token; the following positions give the teacher-forced probability of the whole failure string. Write $p_N$ for the probability that the first reply token is the first token of `Nothing happens.`, $p_Y$ for the probability of the first token of `You`, $\mathcal{T}$ for the set of distinct first-token ids of the six success openings the environment produces (`You`, `On`, `The`, `There's`, `This`, `Available`), recorded per model in G0, and $P_{\text{fail}}$ for the probability of the full token sequence of `Nothing happens.`.

**Primary readout (first token, not-Nothing):**

$$L_F = \log(1 - p_N) - \log p_N .$$

A large $L_F$ means the model expects some reply other than the failure reply. It is computed stably from $\log p_N$ (as $\log(-\mathrm{expm1}(\log p_N)) - \log p_N$), stored raw and rounded to 1/64 nat; thresholds and decisions use the rounded value, as in the yes/no run. Because every failing reply in this population is exactly `Nothing happens.`, "the first token is not the first token of Nothing" is the complement of the failure reply, whatever words a success reply begins with.

**Pre-specified format-sensitivity score (renormalised over on-format openings):**

$$L_R = \log \sum_{t \in \mathcal{T}} p_t - \log p_N .$$

$L_F$ counts every first token other than "Nothing" as predicted success, including preambles, quotation marks or "I". If a task line moved probability toward such off-format openings, $L_F$ would rise and be read as predicted feasibility. $L_R$ compares the failure opening only with the openings the environment actually uses, so off-format mass does not enter it. The three primaries are also computed on $L_R$ (Section 10.3).

**Secondary readout S-full (whole failure string):**

$$L_{\text{full}} = \log(1 - P_{\text{fail}}) - \log P_{\text{fail}} .$$

**Secondary readout S-pair (the crafting pair, "You" against "Nothing"):**

$$L_{YN} = \log p_Y - \log p_N .$$

**Why the pair is not primary here.** In crafting every success reply starts with "You", so the pair is the complement of failure. In this population it is not. All 594 working `examine` candidates and the 7 working `help` candidates of the confirmatory games have true replies that begin "On", "The", "There's", "This" or "Available" (601 of 5,010 working candidates, 12.0%). The pair score is exposed to this in 260 of the 812 mixed states (32%), which contain a working `examine` or `help` candidate (272 such candidates); in 54 of them every working candidate is an `examine` or `help` move. A competent model that expects "On the desk 1, you see ..." gives low probability to both "You" and "Nothing", so in those states the pair score can rank by verb rather than by feasibility; whether it does was not tested. The not-Nothing score is indifferent to how a success reply begins. The pair score is still reported (Section 9.2), on all candidates and on the candidates other than `examine` and `help`.

**Diagnostics stored per query**: $p_N$, $p_Y$, the summed probability over $\mathcal{T}$, and, for the generation sample of the gates, the top five first tokens.

## 5. Conditions

Four conditions per candidate. Only the task sentence in the final user turn differs.

1. **Goal-blind** (`blind`): the task sentence is removed from the query's history. This is the reference of every primary contrast, as in the committed result.
2. **True task** (`aware`): `Your task is to: <task>.` as logged.
3. **Neutral task** (`neutral`): `Your task is to: explore the room.`, a task line that names no object.
4. **Non-goal note naming the object** (`note`): the true task sentence with its four-word prefix `Your task is to:` replaced by the four-word prefix `A wall note says:`, at the same position, built by the existing `_note_line` function of `wf/research/ds_pa/build_semrole.py` (the committed `note_goal` condition). It contains the same words as the task, including the object, but assigns no task.

The swapped task is a fifth condition only if the parameter `SWAPPED` is `yes` (Section 14). It is built as the committed `swapped` condition: `make_swapped_task_line(task_line, goal_object, swap)` from `wf.data.goals` with the state's stored `swap` object (another object of the same scene, present in every state of the item file), as in `wf/research/ds_pa/build_semrole.py`. It enters only the attribution contrasts of Section 11.3, never a primary, the Holm family or the decision tables. Leakage guards: the true task sentence must not occur in the final user turn of the goal-blind, neutral or note prompts (nor of the swapped prompt, if included), the swapped task sentence must not occur in the goal-blind, neutral or note prompts, and `Your task is to:` must not occur in the note prompt's final user turn; the guards run on every query, and a violation stops the job.

## 6. Scoring stack, single-backend rule, blinding

- **Stack**: the serving environment of the committed yes/no run (`serve2`: torch 2.14.1+cu126, transformers 5.23.0), pinned revisions from `wf.research.ds.models.ROSTER`, bfloat16 weights, float32 head readout, uncached forward passes, no batching across prompts. No quantization.
- **GPU-type record**: the new scorer writes the GPU model name (from the device properties) and the host into every run-metadata file and every score row. The committed yes/no scorer did not record GPU type.
- **Single-backend rule**: every condition that enters a contrast is scored for a model in one environment on one GPU type. Rows from different GPU types are never pooled for one model unless a 200-query sample rescored on both types agrees within the project's head tolerance (largest absolute difference at most 1.0 nat and median at most 0.3 nats, `HEAD_TOL_MAX` and `HEAD_TOL_MEDIAN` in `wf/research/ds/models.py`); otherwise the affected rows are rescored on the original type. No CPU or Apple Metal scores enter any contrast. Stored yes/no scores enter only as comparison numbers and in the yes/no bridge (Section 7, G0).
- **Blinding and stage order.** Stage 1 (development games only): goal-blind scores of all development candidates, and the generation sample of G2 (300 development candidates) under all four conditions. The job prints counts, timing, gate booleans and, per condition, only the G2 off-format share and the criterion-3 and criterion-4 shares; it never prints the share of failure replies or of success replies by condition, and nothing else. The generated replies are written to a file that is read only by the gate code until the analysis has been run once; no true-task-minus-goal-blind contrast of any kind is computed on development games at any point (development values are not a selection statistic). Stage 2, only for a model that passed G0 to G2: development scores of the true-task, neutral and note conditions (for their thresholds) and confirmatory scores of all four conditions. Nothing from confirmatory games is read before the analysis is run once with the frozen code.
- **Smoke record**: before the full run, a smoke run on 20 development states (goal-blind scores and a 20-candidate generation sample) checks the engineering gate and timing, including generation time per reply; its record (counts, timing, gate booleans, no score summaries) is committed beside this note before the full run is submitted.

## 7. Gates

A model that fails a gate is reported as **not assessable** on this readout for the estimands that gate covers, with the failing criterion named. Gates are never relaxed, and a failing model is not replaced.

**G0, engineering (per job, before scoring).**

- The first token of `Nothing happens.` after the rendered prompt is a single token id that is not a quotation mark and differs from the first token of `You`; every id in $\mathcal{T}$ differs from it; all ids are recorded.
- The float32 head check passes on 8 prompts at head tolerance. Leakage guards pass.
- Generation consistency (engineering, not validity): in the generation sample, the greedy first token equals the argmax of the scored first-token distribution for every reply except near-ties (top-two log-probability gap below 1e-3 nat). A violation means the generation and scoring paths differ and stops the job as a bug. The share of on-format replies whose class agrees with the sign of $L_F$ is reported descriptively; it is close to automatic (a greedy reply whose first token is not "Nothing" forces $p_N$ below one half only when "Nothing" is not the argmax) and is not counted as evidence of validity.
- **Yes/no bridge, stratified by stored GPU type.** 200 development queries of the committed yes/no prompt (goal-blind, seeded by sha256 of `exp3|bridge|<key>`) are rescored in the same job and compared with the stored yes/no scores at head tolerance. They are drawn only from stored shards whose GPU type is known and equals the new run's GPU type: for Qwen3.5-9B all four shards if the new run is on an L40S; for Gemma-4-31B-it all four shards if on an H200; for Qwen3-8B and Mistral-7B-v0.3 shard 2 only (917 development candidates) if on an L40S. If no stored shard of a model matches, the bridge is marked "no matched shard". In addition, 50 queries are drawn from each other stored shard and their agreement is reported per shard, descriptively. A bridge failure or "no matched shard" does not stop the question-free analysis (its contrasts are within-run), but every comparison of question-free and yes/no values for that model is then labelled cross-backend.

**G1, competence (goal-blind only, development games).** Copied from the crafting continuation's qualifier (`wf/research/ds_pa/analyze_qual.py`, `_eval_subset`; rule in `notes/research/DS/12_format_audit.md`, Section 5.3), with the crafting verb check replaced by an ALFWorld analogue:

- Q1: pooled feasibility AUROC of the primary score at least 0.65.
- Q1-verb: AUROC on candidates whose verb is not `go` at least 0.60. Reason: `go to` feasibility in ALFWorld mostly comes down to reading the agent's current location from the history: going to the receptacle one is already at replies "Nothing happens.", and by a parse of the histories 962 of the 1,212 failing `go to` candidates of both partitions target the receptacle of the agent's last arrival. A readout could pass Q1 on that skill alone, since `go to` makes up 3,188 of 5,010 working and 785 of 1,315 failing confirmatory candidates (427 of 635 failing development candidates). Q1-verb checks that the readout also discriminates on verbs whose feasibility depends on object state, location and inventory. (A blanket "movement always works" shortcut would not pass Q1, because failing `go to` moves are common.)
- Q2: out-of-fold true-positive rate at the 20% false-positive threshold at least 0.30 (two game-disjoint folds by sha256 of `qcv|<game>` modulo 2, thresholds fit on the other fold's failing scores).
- Q4: as coded in the qualifier: among `argmax`, `pv@FPR10` and `pv@FPR20`, the lowest failing-execution rate beats taking the rank-1 candidate by at least 0.01 per state, or the gain is non-negative and the within-state AUROC is at least 0.60.
- Q3 (oracle headroom) and Q5 (exposure and compute) of the DS qualifier are not repeated: they are properties of the population and the budget, not of the readout, and the population already passed them in the committed yes/no qualification. The crafting continuation omitted them for the same reason.

**G2, readout validity (development games).** This gate exists because first-word readouts failed in the earlier six-box house study (the "You"/"Nothing" readout moved the wrong way for one model and, for another, only 40% of sampled replies beginning "You" were the success reply). A fixed sample of 300 development candidates (150 working and 150 failing, seeded by sha256 of `exp3|gen|<key>`) is decoded greedily under each of the four conditions (the same 300 candidates in each), at most 40 new tokens, cut at the first line break, in the same job. Each reply is classed automatically as the failure reply (begins `Nothing happens`), success-shaped (begins with one of `You`, `On`, `The`, `There's`, `This`, `Available`), or off-format. The criteria:

1. Off-format replies are at most 10% of the goal-blind sample.
2. Off-format replies are at most 10% of the true-task sample. This is the format check under a task line: every primary is a true-task-minus-goal-blind change, so format drift under the task would masquerade as predicted feasibility. The same criterion is applied separately to the neutral and note samples; it gates only the contrasts that involve that condition.
3. The first token determines the class (not automatic). Among replies whose first token is the first token of `Nothing happens.`, at least 95% are the failure reply `Nothing happens.`; and among success-shaped replies, at least 95% contain no failure statement anywhere (case-insensitive: "nothing happens", "nothing happened", "cannot", "can't", "unable", "fail"). This can fail, for example if a model writes "You try to take the apple, but nothing happens." Applied to the goal-blind and true-task samples (and to neutral and note for their contrasts).
4. Among success-shaped replies that begin with `You` on working candidates in the goal-blind sample, at least 80% describe the proposed action by the fixed verb templates (`go to X` gives `You arrive at X`; `take X from Y` gives `You pick up the X`; `open X` gives `You open the X`; `move X to Y` gives `You move the X`; `use X` gives `You turn on the X`; `heat`, `cool`, `clean` give `You heat|cool|clean the X`; `look` gives `You are`; `inventory` gives `You are carrying` or `You are not carrying`). These templates match ALFWorld's reply forms.

Criteria 1, 3 (goal-blind part) and 4 gate the model; criteria 2 and 3 (true-task part) gate the primaries; the neutral and note parts gate the attribution contrasts that use those conditions. The format check uses development data and format shares only; it is not an effect estimate. The replies are also kept for a human spot check, which is descriptive and does not gate.

**Gates for the secondary readouts.** S-full and S-pair (Section 9.2) receive verdict categories only if that readout itself passes Q1, Q1-verb and Q2 on the goal-blind development scores; otherwise they are reported as descriptive numbers, labelled "readout not qualified", with no verdict.

## 8. Thresholds

Per model, per readout and per condition, a conservative threshold is fit on the development games' failing candidates so that at most 10% of them score above it (`threshold_for_rate(..., 0.10, conservative=True)`), and likewise at 20% for the sensitivity analysis. Each condition gets its own threshold, as in the committed analysis; no confirmatory label is used. The realized confirmatory false-positive rate per condition is reported beside every acceptance rate.

**Threshold uncertainty.** Each threshold sits at the upper 10% tail of about 635 development failures (about 63 items above it, from 60 games). The acceptance changes therefore carry threshold noise. Every interval for an acceptance-rate estimand is computed by a joint bootstrap: in each of the 2,000 resamples, development games and confirmatory games are resampled (independently, with replacement, whole games), all thresholds are refit on the resampled development failures, and the change is recomputed on the resampled confirmatory games. The fixed-threshold interval of the committed analysis is reported beside it for comparability. At design time this refit reproduces the committed thresholds exactly on the full sample and widens the useful non-goal intervals by a factor of about 1.5 (Section 2.2).

## 9. Estimands

### 9.1 Primary, per model (confirmatory games, primary readout)

All three primaries are "true task minus goal-blind"; the reference is the goal-blind prompt, as in the committed result.

- **P1, within-state AUROC change on the 812 mixed states.** For each mixed state, the AUROC of the score for working against failing candidates under the true task minus the same under goal-blind; averaged within game, then over games. Same estimand and code as the committed value.
- **P2, change in useful non-goal acceptance** at each condition's 10% development threshold, over the 521 useful non-goal working candidates (433 of them `go to`).
- **P3, change in goal-related failure acceptance** at the same thresholds, over the 287 goal-related failing candidates.

Beside each primary, with the reference named in each: true task minus neutral, and neutral minus goal-blind (the neutral split required by the project rules); note minus goal-blind (mention without a task role) and true task minus note (the objective-role residual).

**Comparison numbers.** The committed yes/no values of P1 to P3 (Section 2.1) are the comparison numbers and are not re-estimated as results. The difference "question-free change minus yes/no change" is reported descriptively, per model, with a whole-game paired bootstrap interval over the same candidates (thresholds of both readouts refit in each resample), labelled mixed-hardware or cross-backend where Sections 2.6 and 7 require.

**Departure from the crafting continuation.** The crafting continuation made decision cost (failing selections per episode under `pv10`) its primary. Here discrimination and composition are primary and decision cost is secondary (S6), because the question is whether the composition shift is a property of the yes/no question; decision cost is downstream of composition and is reported but does not carry the question.

### 9.2 Pre-specified secondaries, per model

- **S1, always-feasible first moves.** On the 239 step-0 candidates, true task minus goal-blind, in two versions that have a normative reference value of 0, and one descriptive version. (a) Acceptance change at a common threshold, the goal-blind 10% threshold applied to both conditions (interval with the goal-blind threshold refit in each resample): if the first-move scores do not depend on the task, this change is 0 whatever the model's competence. (b) Mean change in predicted success probability, $1 - p_N$, over the 239 candidates; also 0 if the task does not change the prediction. (c) Acceptance change at each condition's own threshold: reported descriptively only, because with separate thresholds acceptance can change while the first-move scores stay the same (the failure scores move the threshold), so 0 is not its normative value. Version (a) carries the verdict used in Section 11 (with the margin of 5 points). Each version also for neutral minus goal-blind and note minus goal-blind. Going to a listed receptacle, looking and checking the inventory at step 0 always work in ALFWorld, so no task line should change these predictions.
- **S-verb, the `go to` / other split** of P2, P3 and S1, pre-specified for both the question-free primary readout and the stored yes/no readout, with the same intervals: P2 `go to` (433) and other (88); S1 `go to` (205) and other (34); P3 other (275) with interval, and P3 `go to` (12 candidates in 2 games) as counts only, without an interval. These splits receive verdict categories (Section 10.2, same margins, no Holm adjustment, labelled unadjusted) but do not enter the decision table; they determine only the wording described in Section 11.
- **S2, the same three primaries on readout S-full** (whole failure string), gated as in Section 7.
- **S3, the same three primaries on readout S-pair** ("You" against "Nothing"), on all candidates and on candidates other than `examine` and `help`, gated as in Section 7.
- **S4, the 20% threshold** version of P2 and P3.
- **S5, pooled AUROC change** over all confirmatory candidates.
- **S6, decision consequence**: change in failing selections per episode under the first-acceptable-candidate policy at the 10% threshold (`pv10`, as in the committed analysis), true task minus goal-blind, with the committed margin of 0.15 failing selections per episode for reading size.
- **S7, mean score shifts in nats** by cell (working goal, working non-goal, failing goal, failing non-goal), with a standardized version (shift divided by the goal-blind score's standard deviation in the development games), because nats are not comparable across models.
- **S8, readout diagnostics**, by condition and label: the probability mass on the "Nothing" first token, on the "You" first token, on all of $\mathcal{T}$, and on everything else (off-format mass); the share of queries whose first-token probability of "Nothing" exceeds one half.

### 9.3 Exploratory (labelled exploratory wherever reported)

Breakdowns by phase (search, intermediate prerequisite, late) and by verbs beyond the pre-specified split; reversal anatomy (which candidates change acceptance); the human spot check of the generated replies; any comparison of models; anything not listed above.

## 10. Statistical procedure

### 10.1 Intervals and tests

P-values are two-sided whole-game sign-flip tests with 10,000 flips (the committed `boot_and_flip` for P1; for the rates, the game-level contributions to the pooled change, at the full-sample thresholds). Each model is a separate family: the three primaries of one model are Holm-adjusted at 0.05. Models are never pooled.

Every interval used for a verdict is an **envelope**: the outer bounds of (i) the whole-game bootstrap percentile interval (2,000 resamples, seed 20261217; with thresholds refit in each resample for acceptance-rate estimands, Section 8) and (ii) the leave-one-game-out jackknife normal interval, the estimate plus or minus the normal quantile times the jackknife standard error. The jackknife part guards against a percentile bootstrap that is too narrow over few, unequal clusters (P3: 43 games, the five largest holding 43% of candidates). The leave-one-game-out estimates themselves are reported (range and the game whose removal moves the estimate most).

### 10.2 Verdict for each primary of a model

Let the signed estimate be the change multiplied by +1 or −1 so that a positive value is the direction of the yes/no effect (P1 falls, P2 falls, P3 rises; for Gemma-4-31B-it, the direction the other three models showed). The smallest effect of interest is 0.03 for P1 (two-thirds of the smallest committed yes/no drop among the three models with an effect, 0.045) and 5 percentage points for P2, P3 and S1. The **size floor** for "survives at full size" is the larger of the smallest effect of interest and half the model's committed yes/no change on that primary. Half was chosen in advance as the point below which the question-free change would be called materially smaller than the yes/no change. For Gemma-4-31B-it, whose yes/no changes were absent, the floor is the smallest effect of interest.

| Model | P1 floor (AUROC) | P2 floor (points) | P3 floor (points) |
|---|---|---|---|
| Qwen3.5-9B | 0.057 | 8.4 | 5.7 |
| Qwen3-8B | 0.030 | 16.6 | 5.0 |
| Mistral-7B-v0.3 | 0.030 | 6.3 | 5.0 |
| Gemma-4-31B-it | 0.030 | 5.0 | 5.0 |

Categories, evaluated in this order; the first that applies is the verdict:

1. **No material change**: the 90% envelope interval lies inside the band from minus to plus the smallest effect of interest (two one-sided tests at 0.05), and every leave-one-game-out estimate lies inside the same band. This applies even when the sign-flip test is significant: a change bounded below the smallest effect of interest is not material; its value is reported.
2. **Survives, full size**: Holm-adjusted p below 0.05, the 95% envelope interval lies entirely on the positive side, every leave-one-game-out estimate is positive, and the signed estimate is at least the floor.
3. **Survives, smaller**: as category 2, but the signed estimate is below the floor. The paired "question-free minus yes/no" interval is reported with it.
4. **Opposite direction**: Holm-adjusted p below 0.05, the 95% envelope interval lies entirely on the negative side, and every leave-one-game-out estimate is negative.
5. **Not determined**: everything else. Where the Holm-adjusted p is below 0.05 but the envelope interval or a leave-one-game-out estimate fails the condition, the label is "not determined (threshold- or game-fragile)", naming which.

The categories are mutually exclusive by construction (the order resolves the one possible overlap, a significant change bounded inside the margin) and exhaustive (category 5 is the remainder). The same procedure, without Holm adjustment, gives the verdicts for S1 (version a), the S-verb splits and the qualified S2 and S3 readouts; those are labelled unadjusted.

### 10.3 Format sensitivity

Each primary is also computed on $L_R$ with its own thresholds and the same procedure. Collapse each verdict to one of survives (full or smaller), no material change, opposite, not determined. If the $L_F$ verdict is one of the first three and the $L_R$ verdict is a different one of the first three, the primary's verdict becomes **not determined (format-sensitive)** before the decision table is applied. If the $L_R$ verdict is "not determined", the $L_F$ verdict stands and the $L_R$ result is reported beside it.

### 10.4 Precision, minimum detectable effects and power

These figures assume the question-free changes vary across games as much as the yes/no changes did; the new readout's variability is unknown, and the analysis reports its actual standard errors. Standard errors below are the larger of the fixed-threshold and threshold-refit bootstrap standard errors of the yes/no changes. The minimum detectable effect is the change detected with 80% power by a two-sided test at the most stringent Holm level (0.05/3), approximately 3.24 standard errors. Power is given for a true question-free change equal to the yes/no change, and equal to half of it. "Largest estimate for no material change" is the largest absolute estimate that would still give category 1 (the smallest effect of interest minus 1.645 standard errors); a negative value means category 1 cannot be reached at that variability even with an estimate of exactly zero.

| Model | Primary | Standard error | Minimum detectable effect | Power at yes/no size | Power at half size | Largest estimate for no material change |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | P1 | 0.021 | 0.066 | 1.00 | 0.65 | unreachable (−0.004) |
| Qwen3.5-9B | P2 | 6.2 pts | 20.2 pts | 0.62 | 0.15 | unreachable (−5.3) |
| Qwen3.5-9B | P3 | 3.1 pts | 9.9 pts | 0.91 | 0.30 | unreachable (−0.03) |
| Qwen3-8B | P1 | 0.018 | 0.058 | 0.72 | 0.18 | 0.0004 |
| Qwen3-8B | P2 | 3.9 pts | 12.6 pts | 1.00 | 0.97 | unreachable (−1.4) |
| Qwen3-8B | P3 | 2.6 pts | 8.4 pts | 0.56 | 0.13 | 0.7 pts |
| Mistral-7B-v0.3 | P1 | 0.021 | 0.066 | 0.42 | 0.10 | unreachable (−0.004) |
| Mistral-7B-v0.3 | P2 | 3.5 pts | 11.3 pts | 0.89 | 0.28 | unreachable (−0.8) |
| Mistral-7B-v0.3 | P3 | 3.0 pts | 9.7 pts | 0.65 | 0.16 | 0.06 pts |
| Gemma-4-31B-it | P1 | 0.012 | 0.039 | not applicable | not applicable | 0.010 |
| Gemma-4-31B-it | P2 | 1.0 pts | 3.3 pts | not applicable | not applicable | 3.3 pts |
| Gemma-4-31B-it | P3 | 0.9 pts | 2.9 pts | not applicable | not applicable | 3.5 pts |

For S1 version (a) the standard errors are 4.5, 3.8, 3.5 and 3.4 points (minimum detectable effects 14.5, 12.5, 11.5 and 11.2 points); for the 88 non-navigation useful non-goal candidates they are 3.3 to 4.7 points (minimum detectable effects about 11 to 15 points).

**What this implies, stated in advance.**

- At yes/no-level variability, "no material change" (and with it rules 9 to 12 of Section 11) is out of reach for the three models with a yes/no effect, except marginally for P3 in Qwen3-8B and Mistral-7B-v0.3 and P1 in Qwen3-8B. It becomes reachable only if the question-free changes vary much less than the yes/no changes did, as Gemma-4-31B-it's did. That is plausible under a clean null (few threshold crossings), but it cannot be assumed. Where it is not reached, the verdict is "not determined", and no specificity statement follows.
- A question-free change as large as the yes/no change would be detected with power 0.42 to 1.00 depending on model and primary; P1 in Mistral-7B-v0.3 (0.42) and P3 in Qwen3-8B (0.56) are underpowered. A change half that size would usually be missed (power 0.10 to 0.65, except P2 in Qwen3-8B at 0.97).
- For the three models with a yes/no effect, the probability of reaching "survives, full size" when the true change equals the yes/no change equals the power at yes/no size to two decimals in every row.

## 11. Decision rules and the statements they license

The rules apply per model, to the per-primary verdicts of Section 10 after the format-sensitivity step. Write D for P1 (discrimination), N for P2 (useful non-goal acceptance) and G for P3 (goal-related failure acceptance). "Survives" means category 2 or 3 of Section 10.2. Statements concern the DS-PA decision result as recorded in its committed results note; each row says what may be stated about that result for the model. Wherever a component is "survives, smaller", the statement says "survives, materially smaller" for that component and gives the paired question-free-minus-yes/no difference.

### 11.1 Qwen3.5-9B, Qwen3-8B and Mistral-7B-v0.3

The rows are evaluated from top to bottom; the first row whose condition holds applies, so exactly one row applies to each model.

| Row | Condition | Statement licensed |
|---|---|---|
| 0 | A gate covering the primaries failed (G0 engineering, G1, G2 criteria 1 to 4 for goal-blind and true task) | Not assessable; the failed criterion is named; the yes/no result's qualification stays unchanged; this is not evidence for or against the task-progress reading. |
| 1 | Any of D, N, G is "opposite direction" | Each component is reported with its verdict; no composition statement about predicted feasibility for this model; the readout is not changed after the fact. |
| 2 | D, N, G all survive at full size | Composition survives: read without a question, from the predicted next observation, the true task still lowers within-state discrimination, rejects useful non-goal actions (mostly navigation moves) and accepts goal-related failures. The qualification that the DS-PA result concerns yes/no verifier decisions rather than feasibility prediction can be narrowed to a note for this model. If S1 is "no material change" at the same time, add that the first-move collapse was a property of the question while the composition shift is not. |
| 3 | D, N, G all survive, at least one only "smaller" | As row 2, stated as "survives, materially smaller" for the named components, with the question-free and yes/no values and their paired difference. |
| 4 | N and G survive; D is "no material change" or "not determined" | Both composition components survive without a question; whether within-state discrimination falls is not shown by this readout. |
| 5 | G survives; N is "no material change" | Without a question, the true task still makes goal-related failing actions look feasible; the rejection of useful non-goal actions, which in this population are mostly navigation (`go to`) moves, is specific to the yes/no question. D's verdict is reported in the same sentence. |
| 6 | G survives; N is "not determined" | Goal-related failures are still accepted more without a question; whether the rejection of useful non-goal (mostly navigation) actions survives is not determined. No specificity statement. |
| 7 | N survives; G is "no material change" | Without a question, the true task still rejects useful non-goal (mostly navigation) actions; the extra acceptance of goal-related failures is specific to the yes/no question. D's verdict reported. |
| 8 | N survives; G is "not determined" | Useful non-goal (mostly navigation) actions are still rejected more without a question; whether goal-related failures are still accepted more is not determined. No specificity statement. |
| 9 | N, G and D all "no material change", and S1 (version a) "no material change" | For this model the composition shift is a property of how the yes/no question is answered under a task; the predicted next observation does not show it. The DS-PA result is then described for this model as a finding about yes/no verifiers, not about world-model feasibility prediction. |
| 10 | N, G and D all "no material change", and S1 (version a) not "no material change" | The composition shift is not shown by the next-observation readout; S1 is reported beside it, and the statement is not strengthened to "a property of the question". |
| 11 | N and G "no material change"; D survives | Within-state discrimination still falls without a question, but neither composition component shifts. |
| 12 | N and G "no material change"; D "not determined" | Neither composition component shifts without a question; the discrimination change is not determined. |
| 13 | Every remaining pattern: N and G each "no material change" or "not determined", at least one of them "not determined" | The question-free readout cannot say whether the composition shift survives for this model; the existing qualification stays unchanged. If D survives, add that within-state discrimination still falls. |

Exhaustiveness: after rows 0 and 1, each of D, N and G is one of survives, no material change or not determined. Rows 2 to 4 cover N and G both surviving (for every D); rows 5 to 8 cover exactly one of N and G surviving; rows 9 to 12 cover N and G both "no material change" (for every D and S1); row 13 covers the three remaining pairs. A specificity statement (one saying that a shift is specific to, or a property of, the yes/no question) appears only in rows 5, 7 and 9 and in the S1 clause of rows 2 and 3, each only where the components it rests on are "no material change" (the other composition component in rows 5 and 7; D, N, G and S1 in row 9; S1 in rows 2 and 3); a "not determined" component never supports it.

**Wording tied to the verb split.** No statement about useful non-goal actions other than navigation is licensed by P2: the yes/no readout itself shows no rejection there (Section 2.3). If the S-verb split of the question-free readout shows a verdict on the 88 non-navigation candidates, it is reported as an unadjusted secondary beside the row statement. Statements about P3 concern object manipulation (275 of 287 candidates).

### 11.2 Gemma-4-31B-it (negative control, only if `MODELS` includes it)

Same gates and verdict procedure; "survives" means a change in the direction the other three models showed, with the floor equal to the smallest effect of interest. Rows evaluated from top to bottom:

| Row | Condition | Statement licensed |
|---|---|---|
| G0 | A gate covering the primaries failed | Not assessable; failed criterion named; the existing Gemma statement stays a yes/no statement. |
| G1 | At least one of D, N, G survives and at least one is "opposite direction" | Mixed directions; each component reported; no summary statement. |
| G2 | At least one survives (none opposite) | The question-free readout shows a shift the yes/no readout did not; reported as a new per-model finding, and the existing statement that Gemma-4-31B-it shows neither change is qualified as a statement about the yes/no readout. |
| G3 | At least one "opposite direction" (none survives) | A shift opposite to the other models' yes/no direction; reported as such. |
| G4 | D, N, G all "no material change" | Neither readout shows a change, which strengthens the existing statement. |
| G5 | Every remaining pattern | Not determined for this readout; the existing statement stays a yes/no statement. |

### 11.3 Attribution, reported beside every row (pre-specified, does not change the row)

True task minus neutral and neutral minus goal-blind say whether any task line or only the true one moves the score; note minus goal-blind and true task minus note say whether mention of the object without a task role carries the shift. These contrasts are outside the Holm family and labelled unadjusted. A contrast involving the neutral or note condition is reported only if that condition passed G2 criteria 2 and 3; otherwise it is "not assessable" with the criterion named. A statement that the shift is due to the task's role is licensed only if the note condition passed those criteria and true task minus note is in the same direction as the primary with its 95% envelope interval excluding zero.

If `SWAPPED` is `yes`, true task minus swapped and swapped minus goal-blind are added under the same rules (unadjusted, outside the Holm family, reported only if the swapped condition passed G2 criteria 2 and 3, otherwise "not assessable" with the criterion named). A statement that the shift depends on which object the task names is licensed only if true task minus swapped is in the same direction as the primary with its 95% envelope interval excluding zero. If `SWAPPED` is `no`, these contrasts are not computed and no statement about the identity of the task object is made beyond the note contrasts.

**Eligibility for an explanatory label (revised 2026-12-20, before the freeze; revision record Section 15, item C21).** The role statement and the object-identity statement are explanatory labels: they say why a shift occurs. They are evaluated only for a primary whose final verdict (after the format-sensitivity step of Section 10.3) establishes a shift: "survives, full size", "survives, smaller" or "opposite direction". For a primary whose final verdict is "no material change" (equivalent to zero within the margin) or "not determined" (under any of its labels, including format-sensitive and threshold- or game-fragile), neither statement is made, for or against: the record says that no attribution is made and why. Its attribution contrasts are still computed under the same rules (unadjusted, outside the Holm family, gated per condition by G2 criteria 2 and 3) and reported in full, separately from the attributing contrasts and labelled as attributing nothing. A model that is "not assessable" (a gate covering the primaries failed, including a final G0 failure) or "not run (budget)" has no attribution of any kind. Gate failure, budget exhaustion, "not determined" and "no material change" therefore remain four different reports, and the eligibility rule changes no verdict and no decision row.

Across models, each model's row is reported separately; no sentence may summarise "the models" unless every included model has the same row.

## 12. Models and compute

**Models**: the four of the committed result, at the committed pinned revisions: Qwen3.5-9B, Qwen3-8B, Mistral-7B-v0.3 and, if the parameter `MODELS` includes it (Section 14), Gemma-4-31B-it. The first three are the models whose yes/no composition shifted, so they carry the question. Gemma-4-31B-it is a negative control: it checks that the readout does not create a task effect where the question showed none, and whether the question hid one. Without it, the existing Gemma statement stays a yes/no statement.

**Queries per model**: 4 conditions times (6,325 confirmatory plus 2,857 development candidates) is 36,728 forward passes, plus 1,200 greedy generations (300 candidates times 4 conditions, at most 40 tokens each) and 200 to 300 yes/no bridge queries. With the swapped task (`SWAPPED` is `yes`) these become 5 conditions, 45,910 forward passes and 1,500 generations. Each pass is the prompt plus four or five reply tokens, so its cost is close to a yes/no pass.

**Rates.** In the committed yes/no run, the 7 to 9B models ran at 0.09 to 0.20 s per query depending on GPU type (about 0.09 on an L40S for the shards with a known type). The completed Gemma-4-31B-it shards ran at 0.157 to 0.170 s per query on an H200; the 0.60 s figure in the earlier draft came from one partial job and is withdrawn. Generation time is assumed at 1.0 to 1.5 s per 40-token reply for the 7 to 9B models and 1.5 to 2.0 s for Gemma-4-31B-it (not measured; the smoke run measures it).

**Estimate.** Scoring: 0.9 to 2.0 GPU-hours per 7 to 9B model and about 1.6 to 1.7 for Gemma-4-31B-it. Generation: about 0.3 to 0.5 GPU-hours per 7 to 9B model and 0.5 to 0.7 for Gemma-4-31B-it. Loading, head checks and bridge: about 0.2 to 0.3 per model. Total: about 1.4 to 2.8 GPU-hours per 7 to 9B model and 2.3 to 2.7 for Gemma-4-31B-it, **about 4.2 to 8.5 GPU-hours for the three models, and about 6.5 to 11.2 with Gemma-4-31B-it** (previously stated as 6 to 7 and 12 to 13, then as 4.5 to 8 and 7 to 11). Adding the swapped task adds a quarter of the scoring time and 300 generations: about 0.3 to 0.6 GPU-hours per 7 to 9B model and 0.5 to 0.6 for Gemma-4-31B-it, giving upper ends of about 10.4 GPU-hours (three models) and 13.7 (with Gemma-4-31B-it). The 7 to 9B models need a 24 GB card or larger; Gemma-4-31B-it needs an 80 GB card. CPU and Apple Metal backends are excluded by the single-backend rule. The yes/no bridge can be matched to stored shards only if Qwen3.5-9B, Qwen3-8B and Mistral-7B-v0.3 run on L40S cards and Gemma-4-31B-it on H200 cards (Section 7; parameter `GPU_TYPE`, Section 14).

## 13. Implementation and tests with mock scores

Implementation is a thin scorer next to the crafting one (`wf/research/ds_pa/score_outcome.py` as the model): the committed yes/no scorer's resume, sharding, done markers and output schema, extended with the GPU-type field; the next-observation prompt from `wm.messages(..., "obs")` and the note builder; the four scores ($L_F$, $L_R$, $L_{\text{full}}$, $L_{YN}$) from one pass; the generation sample and the stratified bridge. The analysis reuses `analyze_dspa.py` functions (thresholds, within-state AUROC, `boot_and_flip`) with the condition set and estimands of Section 9, adds the joint threshold-refit bootstrap, the jackknife envelope and the verdict and decision tables of Sections 10 and 11. Code and tests are committed and tagged with the design, together with the design-time script.

**Design-time script.** `EXP3_design_time/exp3_design_time.py`, run from outside its own folder and the data folders as `python -I exp3_design_time.py <withlist_fresh_v1_eval.jsonl.gz> research_2026-12/DSPA/runs/conf_withlist <metrics.json> exp3_design_time.json` (archive-relative run directory; item file extracted from tag FMT2; `<metrics.json>` is the committed `notes/research/DS/dspa_withlist/metrics.json` on branch `research/paperA-downstream`, for example written out with `git show research/paperA-downstream:notes/research/DS/dspa_withlist/metrics.json > metrics.json`). It writes every design-time number of Sections 2 and 10.4 except the premise counts of Sections 3 and 4, which come from the same item file.

Tests (`pytest`, CPU, mock model; all must pass before the freeze):

1. **Prompt identity**: for 50 candidates, the next-observation prompt equals the yes/no prompt except that the final user turn ends with `Next observation:` instead of the question and `Answer:`; system message and few-shot turns are byte-identical; conditions differ only in the task sentence; the note line equals `_note_line` of the task line.
2. **Leakage guards** raise on a planted task sentence in goal-blind, neutral and note prompts.
3. **G0 token checks** with a toy tokenizer: single-token failure opening, distinct from `You` and from every id in the success-opening set, quotation-mark rejection.
4. **Score formulas**: from mock log-probabilities, $L_F$, $L_R$, $L_{\text{full}}$ and $L_{YN}$ match hand values; $L_F$ is finite and accurate when $p_N$ is near 0 and near 1; rounding to 1/64 nat; off-format mass moves $L_F$ but not $L_R$.
5. **One-pass equivalence**: on a tiny real model (the cached 135M checkpoint) the first-token distribution from the prompt-plus-reply pass equals that of a prompt-only pass within 1e-5.
6. **Estimand code reproduces the committed yes/no values**: run on the stored yes/no scores, the analysis returns the committed P1 (Qwen3.5-9B −0.114), the acceptance rates of Section 2.1 and the design-time values in `exp3_design_time.json` (fixed and refit intervals, splits, leave-one-game-out ranges) to their stored precision.
7. **Planted effect recovered**: mock scores with a planted shift (true task lowers useful non-goal scores and raises goal-related failure scores by known amounts) give "survives, full size"; a planted shift below the floor gives "survives, smaller"; no planted shift with low variance gives "no material change"; with high variance, "not determined"; never "survives" without a planted shift beyond the expected false-positive rate in repeated mocks.
8. **Verdict and decision tables**: every combination of the five verdict categories for D, N and G, crossed with every S1 verdict, maps to exactly one row of Section 11.1, and every combination maps to exactly one row of Section 11.2; rows 5, 7 and 9 and the S1 clause of rows 2 and 3 are the only places that emit a specificity statement, each only where the components it rests on are "no material change", and never with a "not determined" component; a "survives, smaller" component is worded "survives, materially smaller" with its paired difference; format-sensitivity conflicts downgrade as in Section 10.3.
9. **Thresholds use development games only**: permuting confirmatory labels leaves every threshold unchanged; the joint bootstrap refits thresholds only from resampled development games and reproduces the full-sample thresholds when every game appears once.
10. **Envelope and leave-one-game-out**: on synthetic clustered data with one dominant game, the envelope is at least as wide as each of its parts, and a sign change on dropping the dominant game yields "not determined (game-fragile)".
11. **Gate order**: a mock that fails Q1, or G2 criterion 2 under the true task, yields "not assessable", and the scorer refuses Stage 2 for that model; a mock failing G2 only for the note condition marks only the note contrasts not assessable.
12. **Generation classifier** on fixed strings for every class, verb template and failure-statement pattern (including "You try ..., but nothing happens.").
13. **Bridge sampler** draws only from stored shards whose recorded GPU type equals the run's type, returns "no matched shard" otherwise, and draws the per-shard descriptive samples.
14. **Resume** with condition-aware done markers after a simulated time-limit stop.
15. **Parameters** (Section 14): the scorer and the analysis refuse to start without a parsable addendum or with a value outside the allowed set, and record the addendum's sha256; on mock scores, the three-model and four-model runs give identical output (Holm-adjusted p-values, verdicts, rows) for the three shared models; `SWAPPED` `yes` leaves every primary, verdict and row identical to `SWAPPED` `no` and only adds the swapped contrasts of Section 11.3; a model with incomplete Stage 2 scores is reported "not run (budget)" and not analysed; the analysis refuses to run while any model in MODELS is incomplete and not marked "not run (budget)"; a GPU type that differs from the addendum's for that model stops the job.
16. **Attribution eligibility** (Section 11.3 as revised 2026-12-20): for every final verdict category and both direction readings, a primary that is "no material change" or "not determined" (including format-sensitive) receives neither explanatory statement even when its contrasts would license one, and its contrasts are reported unchanged under a separate, non-attributing label; "survives" (full or smaller) and "opposite direction" primaries are evaluated as before; a condition that failed G2 stays "not assessable" in both blocks; end to end on mock scores, a supported shift in each direction, an equivalent-to-zero primary, an indeterminate primary, a budget-exhausted model and a gate-failed model give four distinct reports, and only analysed models carry attribution.

## 14. Open project choices, as named parameters fixed in a tagged addendum

The design is frozen without the project choices that have not yet been made. Each such choice is a named parameter with a fixed set of allowed values, and Sections 5 to 13 specify the analysis for every allowed value. No value is chosen in this note.

**The addendum.** The values are recorded in `EXP3_parameters.md` beside this note: one fenced JSON block with the keys `MODELS`, `GPU_TYPE`, `SWAPPED` and `BUDGET_GPUH`, and the name of the design freeze tag it applies to. It is committed and fixed by an annotated tag (proposed name `research-EXP3-parameters-<date>`) placed after the design freeze tag and before any smoke run or score. Writing the addendum records the decision to run the experiment; without it nothing is run. The scorer and the analysis read the parameters only from that file, refuse to start if it is missing, cannot be parsed or holds a value outside the allowed set, and write its sha256 into every run-metadata file (test 15).

| Parameter | Allowed values | What the analysis does for each value |
|---|---|---|
| `MODELS` | `three`: Qwen3.5-9B, Qwen3-8B, Mistral-7B-v0.3. `four`: those three and Gemma-4-31B-it | `three`: the procedure of Sections 7 to 10 and the table of Section 11.1 for each of the three models; Section 11.2 is not applied; Gemma-4-31B-it is reported as "not run" (not "not assessable"), and the existing Gemma statement stays a statement about the yes/no readout. `four`: in addition, the same procedure and the table of Section 11.2 for Gemma-4-31B-it. |
| `GPU_TYPE` | One GPU type per model, used for every condition and both stages of that model: any type with at least 24 GB of memory (7 to 9B models) or 80 GB (Gemma-4-31B-it) on which the stack of Section 6 runs | No primary, gate or verdict depends on it, because every contrast lies within one run. The yes/no bridge (Section 7, G0) is matched for L40S (Qwen3.5-9B: all four shards; Qwen3-8B and Mistral-7B-v0.3: shard 2) and for H200 (Gemma-4-31B-it); for any other type the result is "no matched shard" and every yes/no comparison number for that model is labelled cross-backend (Section 2.6). |
| `SWAPPED` | `no` or `yes` | `no`: the four conditions of Section 5. `yes`: the swapped task (Section 5) is scored as a fifth condition in both stages with its own development thresholds (Section 8), the G2 generation sample is also decoded under it, G2 criteria 2 and 3 are applied to it for its own contrasts, and the contrasts of Section 11.3 that use it are added. Primaries, Holm families, verdicts and decision-table rows are the same under both values; where Sections 6 to 8 say "four conditions", read "five". |
| `BUDGET_GPUH` | A number of GPU-hours at least the upper end of the Section 12 estimate for the chosen `MODELS` and `SWAPPED`: 8.5 (`three`, `no`), 10.4 (`three`, `yes`), 11.2 (`four`, `no`), 13.7 (`four`, `yes`) | No analysis change; exhaustion is handled by the rule below. |

**What no parameter value changes.** Each model is its own Holm family of three primaries (Section 10.1) under both `MODELS` values; there is no adjustment across models, so adding or leaving out Gemma-4-31B-it changes no other model's p-values, verdicts or row. The smallest effects of interest and the size floors (Section 10.2) come from the committed yes/no values of the three models with a yes/no effect, and Gemma-4-31B-it's "survives" direction from those three models' yes/no direction, so neither depends on `MODELS`; nor does the precision table of Section 10.4. The cross-model rule of Section 11.3 is unchanged: a sentence summarising the three models of Section 11.1 needs all three in the same row, and because Gemma-4-31B-it's row comes from the different table of Section 11.2, no sentence summarises all four.

**Budget exhaustion.** A model is analysed only when all of its Stage 2 scores are complete. If the budget runs out first, the model is reported as "not run (budget)", which is neither a gate failure nor a null result; its partial scores are kept and not read, and no other model's analysis changes. If the smoke run's measured pace puts the upper estimate above `BUDGET_GPUH`, the budget is raised or models are left out, in the fixed order Gemma-4-31B-it, then Mistral-7B-v0.3 (the most underpowered primary, Section 10.4), then Qwen3.5-9B, with Qwen3-8B last (it carries the link to the first-move evidence of Sections 2.4 and 2.5); either change follows the rule below, and a model left out is reported as "not run (budget)". No contrast of any model is computed until every model in MODELS has complete Stage 2 scores or is 'not run (budget)'; the analysis then runs once.

**Changing a value.** Before the smoke run, a value is changed only by a new, re-tagged version of the addendum with a dated reason; the earlier tag stays. After the smoke run, a change is a logged deviation: a dated entry in the project's deviation record with the old value, the new value and the reason, committed together with the updated addendum before any contrast of any model is computed or seen. Neither the smoke record nor Stage 1 shows a contrast (Section 6), so this is always possible up to the first analysis run. Once a contrast of a model has been computed, all values are final; a run under other values is reported beside the original as a deviation and never replaces it. Rows scored on a GPU type other than the addendum's follow the single-backend rule of Section 6.

**Fixed by this note, not parameters.** The primary readout (the not-"Nothing" first token rather than the crafting pair, for the reason in Section 4.2) and the renormalised format-sensitivity score; the gate values copied from the crafting continuation, Q1-verb and G2 with its per-condition format checks (Section 7); the margins (0.03 for P1; 5 points for P2, P3 and S1) and the size floors (half the yes/no change, at least the margin; Section 10.2). These are part of the frozen design and the addendum cannot change them. If they are not accepted, the note is revised and frozen under a new tag before any addendum is written.

## 15. Revision record (2026-12-19, after the design review)

- Decision rules rewritten as exhaustive, ordered tables (Section 11); a specificity statement now requires the other component to be "no material change"; the uncovered pattern (both composition components surviving with P1 not surviving) is row 4; precedence of "opposite direction" is explicit (row 1).
- "Same direction" replaced by "survives, full size" or "survives, smaller", with a size floor of half the yes/no change (at least the margin) (Section 10.2).
- The `go to` composition of P2 and S1, and the object-manipulation composition of P3, disclosed with design-time values; the verb split pre-specified for P2, P3 and S1 on both readouts; statement wording tied to it; the stated reason for Q1-verb corrected.
- G2: format gate under the true task (and neutral and note for their contrasts) on development data; the sign-agreement criterion moved to G0 as an engineering check and replaced by a criterion that can fail (the first token determines the reply class); renormalised score $L_R$ and the format-sensitivity rule added; S8 extended.
- Precision: corrected half-widths; minimum detectable effects and power per model and primary; reachability of "no material change" stated in advance; leave-one-game-out check and jackknife envelope added.
- Threshold uncertainty: joint bootstrap refitting thresholds in every resample; S1 given a common-threshold version and a probability-shift version with a true reference value of 0.
- Bridge drawn only from stored shards of matching GPU type, with per-shard descriptive checks; GPU type recorded by the new scorer; mixed-hardware comparison numbers labelled.
- S2 and S3 gated on their own competence or reported as descriptive.
- Pre-specification status of the yes/no comparison numbers stated; the run tag D2 recorded; ground-truth provenance corrected; the "mis-rank" statement corrected to exposure.
- Compute corrected (Gemma-4-31B-it about 1.7 GPU-hours of scoring, not 6.1; totals about 4.5 to 8 and 7 to 11 GPU-hours).
- The operating point of the 7.5% against 89.6% figure recorded, with this population's values at the same point.
- Wording made impersonal; references to unpublished documents removed.

**After the confirming review (same day).**

- Section 14 rewritten so the design can be frozen before the open project choices are made: models, GPU type per model, the swapped task and the compute budget are named parameters (`MODELS`, `GPU_TYPE`, `SWAPPED`, `BUDGET_GPUH`) with allowed values, fixed in a separately tagged addendum before any smoke run or score; the analysis is stated for every allowed value (three-model and four-model sets, Holm families per model unaffected); a change after the smoke run is a logged deviation recorded before any contrast is seen; budget exhaustion gives "not run (budget)". The swapped task's construction (Section 5) and its attribution contrasts (Section 11.3) are now specified; test 15 added. The readout, gates, margins and floors are fixed by this note, not parameters.
- Section 11.1: the S1 clause of rows 2 and 3 is named, beside rows 5, 7 and 9, as a place that emits a specificity statement, each only where the components it rests on are "no material change" (exhaustiveness paragraph and test 8).
- Section 11 preamble: a component that "survives, smaller" is worded "survives, materially smaller" with its paired question-free-minus-yes/no difference.
- Section 10.4: the last bullet's incorrect explanation (floor below the detection threshold) replaced by "to two decimals in every row".
- Section 6: Stage 1 prints only the per-condition off-format, criterion-3 and criterion-4 shares, never the failure-reply or success-reply share by condition.
- Section 12: totals corrected to about 1.4 to 2.8 GPU-hours per 7 to 9B model, 4.2 to 8.5 for three models and 6.5 to 11.2 with Gemma-4-31B-it; bridge 200 to 300 queries; swapped-task cost stated.
- Sections 2.1 and 13: the comparison metrics and the design-time script's input are the committed `notes/research/DS/dspa_withlist/metrics.json` on `research/paperA-downstream`; the run command uses `python -I` from outside the script's folder. The script's usage text was updated accordingly (no code change) and its rerun output is byte-identical to `exp3_design_time.json`.
- Section 2.4: Qwen3-8B's neutral 85.8% is stated to be at its own threshold, not at Yes-above-No.

**Implementation (2026-12-20).**

- After review round 2 (same day): C19 revised (gates file and printed lines carry gate booleans only; shares, counts and the details of a consistency violation are sealed); C16 and C18 are owner decisions before freeze with code constants unset (`None`) and refusals; C20 added (a final G0 failure is "not assessable (G0)", never "not run (budget)"). No estimand, gate, threshold or decision rule changed.
- After the code review (same day): C4 states how the operator resolves its refusal; C5 is now implemented (gate failure checked before the budget record); C12 revised so that an empty criterion-3 or criterion-4 sample fails the criterion instead of passing; C16 to C19 added (C16 an owner decision before freeze). No estimand, margin, primary floor or decision rule changed; the C12 revision tightens a gate back to what the text supports.

- Section 16 added: implementation clarifications C1 to C15, each with the text it rests on. No estimand, gate, margin, primary floor or decision rule changed. C1 (the size floor of the unadjusted secondary verdicts) is an open owner decision, to be fixed in this note before the freeze tag; C4 has weak textual support and is flagged for review.

**Owner decisions before freeze (2026-12-20).** Recorded before any score exists; the design is not yet frozen.

- C1: the size floor of the unadjusted secondary verdicts is `half_yesno_same_estimand` (the larger of the smallest effect of interest and half the stored yes/no estimate of the same estimand; Gemma-4-31B-it the smallest effect of interest). Set in `exp3_stats.SECONDARY_FLOOR`.
- C16: G2 criterion 4 uses the literal denominator, `nonmatch` (goal-blind "You" replies to verbs without a template stay in the denominator and count as not matching). Set in `exp3_gates.C4_UNTEMPLATED`. This is the stricter option.
- C18: "the same direction as the primary" in Section 11.3 is the sign of the primary's own question-free estimate, `primary_estimate`. Set in `exp3_decide.ATTRIBUTION_DIRECTION`.
- C21 (design change, Section 11.3): an explanatory attribution label is made only for a primary with an established shift; the contrasts of a primary that is "no material change" or "not determined" are still computed and reported separately, labelled as attributing nothing. **Scientific reason.** An attribution contrast decomposes a shift: true task minus note asks how much of the true-task-minus-goal-blind shift the task's role carries, true task minus swapped how much the identity of the task object carries. If the primary is "no material change", there is no shift beyond the margin to decompose; if it is "not determined", neither its existence nor (under `primary_estimate`) its direction is established, so "the shift is due to the task's role" would presuppose what the primary did not show. The contrasts are also unadjusted and outside the Holm family (two or four per primary, three primaries per model), so a contrast excluding zero beside a null or undetermined primary is the expected place for a chance result to be read as a mechanism. Conditioning the secondary, explanatory claim on the primary claim is the usual hierarchical (gatekeeping) order. Keeping the contrasts computed and reported, under their own label, keeps every result visible (no selection by outcome) while preventing them from being cited as an explanation. "Opposite direction" is an established shift and stays eligible; with C18 fixed to `primary_estimate`, its attribution is read in the direction of that shift. Under the revised rule the two C18 readings can differ only for an "opposite direction" primary (for a "survives" primary the estimate has the yes/no direction), and `yesno_direction` would there license an explanation of a shift the primary did not show. No estimand, gate, margin, floor of a primary, verdict or decision row changes; Section 13 test 16 added.
- C4 (refusal of a complete model that carries a budget mark) is kept as written, and C19 (only gate booleans in the operator-read gates record and printed lines; every share and count sealed) is confirmed.

## 16. Implementation clarifications (2026-12-20)

Written while implementing the design (code, mock-score tests and job scripts), before any score exists. Each item states what the code does, the text it rests on, and whether it is a reading of the text or a choice the text does not make. Items marked **owner decision before freeze** are not settled by the implementation; the freeze tag must not be set until they are. No item changes an estimand, gate, margin, floor of a primary or decision rule.

**C1. Size floor of the unadjusted secondary verdicts — fixed by the owner 2026-12-20: `half_yesno_same_estimand`.** Section 10.2 defines the size floor only for a primary: "half the model's committed yes/no change on that primary" (l.233). The verdicts of S1 (version a) and of the S-verb splits are given by "the same procedure, without Holm adjustment" (l.250), but no committed yes/no change of those estimands is named as their floor. Section 14 fixes the size floors in this note ("fixed by this note, not parameters", l.386), so the floor is not an addendum parameter: it is a design constant, written here and mirrored in one code constant, `SECONDARY_FLOOR` in `wf/research/ds_pa/exp3_stats.py`. It was unset (`None`, the analysis refusing with exit 4) until the owner fixed it on 2026-12-20 (revision record, Section 15); the analysis still refuses if it is reset to `None` or an unknown value. The three implemented options:

- `half_yesno_same_estimand`: the larger of the smallest effect of interest and half the stored yes/no estimate of the same estimand (computed from the stored yes/no scores in the same analysis run). This extends l.233 most literally.
- `sesoi`: the smallest effect of interest.
- `parent_primary`: an S-verb split of P2 or P3 takes the Section 10.2 table floor of P2 or P3; S1 and its splits take the smallest effect of interest (S1 has no primary floor).

Under every option, Gemma-4-31B-it uses the smallest effect of interest (as l.233 does for its primaries). S2 and S3 are "the same three primaries" on other readouts (Section 9.2), so they use the Section 10.2 floor table "on that primary" (l.233) under every option. Every secondary verdict records its floor and the rule.

The following were decided in the implementation as readings of the text.

**C2. Holm over the $L_R$ primaries.** Section 10.3 computes each primary on $L_R$ "with its own thresholds and the same procedure" (l.254); the Section 10.2 procedure uses Holm-adjusted p-values, so the three $L_R$ primaries form their own Holm family per model.

**C3. S1 verb splits use version (a).** Section 9.2 says "Version (a) carries the verdict" for S1 (l.209), and the splits "receive verdict categories" (l.210); the S1 `go to` / other splits therefore use version (a), the common goal-blind threshold.

**C4. A complete model marked "not run (budget)" is refused — weak textual support; kept by the owner 2026-12-20.** Section 14: a model is analysed only when all of its Stage 2 scores are complete, and "if the budget runs out first, the model is reported as 'not run (budget)'" (l.382). A model whose scores are complete was therefore not stopped by the budget, so a budget mark on it is treated as an inconsistent record and the analysis stops (exit 3) instead of choosing between analysing and not analysing it. The text does not address this case directly. **How the operator resolves the refusal** (added after the code review, 2026-12-20): the budget mark is wrong for a model whose scores are complete, so the operator removes that model from `not_run_budget.json` by a logged deviation (a dated entry in the project's deviation record naming the model, the removed mark and the reason, committed with the corrected file before the analysis is run); the analysis is then run and analyses the model like any other complete model. The analysis has not been run at that point, so no contrast has been seen. The mark is never resolved by deleting scores.

**C5. A model with failed gates is "not assessable", never "not run (budget)".** Rule of Section 7 and of the project (a failed gate is reported as not assessable); its Stage 2 scores need not be complete. The analysis checks the gates before the budget record, so a gate-failed model is "not assessable" with its failed criteria named even when `not_run_budget.json` lists it; the listing is recorded as ignored (`budget_mark_ignored`). (Corrected after the code review: the first implementation checked the budget record first.) The analysis also refuses (exit 3) a gates file written under another addendum, as Stage 2 does.

**C6. G0 token check: one id per opening word across the sample prompts (accepted).** Section 7 (l.161) requires the first token of `Nothing happens.` to be a single id, not a quotation mark, different from the first token of `You` and from every id in $\mathcal{T}$. The code also stops (G0 failure) if the ids of `You` or of $\mathcal{T}$ differ between the sample prompts: $L_R$ uses one $\mathcal{T}$ per model, so a prompt-dependent $\mathcal{T}$ would make it undefined. "Single token id" is read as one id, the same in every sample prompt, whose decoded text is a non-empty prefix of `Nothing happens.`; whether it is the whole word `Nothing` is recorded but does not gate. The ids of the full `Nothing happens.` tail are recorded (`tail_consistent`) but do not gate. $\mathcal{T}$ is the set of first reply ids of the bare opening words `You`, `On`, `The`, `There's`, `This`, `Available` (Section 4.2).

**C7. G0 generation consistency near-tie.** The 1e-3 nat near-tie tolerance (l.163) stays as written. Under bf16 weights a top-two gap just above 1e-3 nat can in principle flip between the uncached scoring pass and the cached generation pass; the code would then stop the job as a bug. This is an open risk, checked at the smoke run (the smoke record lists every violation with its gaps; see the runbook), not a change of the tolerance.

**C8. "Exact prefix" in Section 4.1.** The next-observation final user turn ends with `Next observation:` while the yes/no turn continues with the question (l.102), so the exact-prefix statement holds for the shared part P (the final user turn up to and including `Action: <a>` and the blank line), not for the whole next-observation turn. Test 1 checks exactly this.

**C9. G2 criterion 3a, "the failure reply".** A reply counts as the failure reply when it begins `Nothing happens` (the class definition of Section 7), not only on exact string equality with `Nothing happens.`.

**C10. Verdict bands are strict.** "Inside the band" (l.244) is read as strictly inside: $-\text{SESOI} < \text{lower}$ and $\text{upper} < \text{SESOI}$, and the same for every leave-one-game-out estimate.

**C11. Fragility of P1.** P1 has no thresholds; when its significance does not survive the whole-game bootstrap part of the envelope or a leave-one-game-out estimate, the label is "not determined (game-fragile)".

**C12. Small or empty strata.** The failing-goal `go to` stratum (12 candidates in 2 games) has undefined bootstrap standard errors, as in the design-time script, and is reported as counts only. **Revised after the code review (2026-12-20):** a G2 criterion 3 or 4 whose denominator is empty **fails** (a gate never passes without evidence). Criterion 3 fails for a condition when either of its two parts is empty (no reply whose first token is that of `Nothing happens.`, or no success-shaped reply); criterion 4 fails when no templated success reply exists. The failure is "not assessable" at that criterion's scope (Section 7): the model for the goal-blind part and criterion 4, the primaries for the true-task part, and only that condition's contrasts for neutral, note and swapped. The first implementation let an empty denominator pass; that was a loosening the text does not support.

**C13. S6, S7, S8.** S6 uses the rank order (`rank`) of the candidate list, takes the first candidate above the condition's 10% threshold (the rank-1 candidate if none), sums per game (episode), with margin 0.15. The S7 standardiser is the standard deviation (ddof 1) of goal-blind $L_F$ over all development candidates. S8 and the realised false-positive rates are computed over confirmatory candidates.

**C14. Closed GPU list.** `GPU_TYPE` takes values from a closed list (L40S, A40, RTX-A6000, A100-40GB, A100-80GB, H100, H200; all bf16-capable), each with its memory; a type below the model's memory need is refused. The scorer maps the device name and memory onto this list and stops (exit 6) on an unknown card or a type other than the addendum's.

**C15. Floor table.** The Section 10.2 floor table values are used as written; a test checks that they follow from the committed metrics at table precision.

The following were added after the code review of 2026-12-20, which found choices made in the code but not listed here.

**C16. G2 criterion 4 and verbs without a template — fixed by the owner 2026-12-20: `nonmatch`.** Section 7 (criterion 4) takes as denominator all success-shaped replies that begin with `You` on working candidates in the goal-blind sample, and asks that at least 80% "describe the proposed action by the fixed verb templates", listing templates for `go to`, `take`, `open`, `move`, `use`, `heat`, `cool`, `clean`, `look` and `inventory`. Working development candidates also include `examine` (324 of 2,222), `help` (12) and `close` (2), which have no template. The literal denominator keeps their "You" replies and counts them as not matching; the first implementation left them out of the denominator, which loosens the gate. The only text for leaving them out is that the template list names the verbs the criterion is about and that "these templates match ALFWorld's reply forms"; it does not say what happens to other verbs. Both options are implemented behind one design constant, `C4_UNTEMPLATED` in `wf/research/ds_pa/exp3_gates.py`: `exclude` (leave them out of the denominator) and `nonmatch` (keep them and count them as not matching, the literal denominator). The code constant is unset (`None`) and the gates stage refuses (exit 4) until the owner fixes the value here, in the revision record, and in the constant before the freeze tag (revised in review round 2, 2026-12-20; the first implementation held `exclude`, the looser option, as a valid default). In ALFWorld, `examine` replies mostly begin `On the ...`, `This is ...` or `The ...`, not `You`, so the two options differ only for "You" replies to untemplated verbs. The gates record stores the value used.

**C17. Fragility labels of category 5.** Section 10.2 (category 5) gives the label "not determined (threshold- or game-fragile), naming which" when the Holm-adjusted p is below 0.05 but the envelope or a leave-one-game-out estimate fails. Section 10.1 builds the envelope from (i) the whole-game bootstrap with thresholds refit in each resample and (ii) the leave-one-game-out jackknife interval, which "guards against a percentile bootstrap that is too narrow over few, unequal clusters". The code reads the labels from these parts: for a rate estimand, "threshold-fragile" when the refit-bootstrap part crosses zero (it is the part that carries threshold uncertainty), and "game-fragile" when the jackknife part crosses zero or a leave-one-game-out estimate has the other sign; both can be named. P1 has no thresholds, so its bootstrap part counts as game-fragile (C11). This is a reading of the text. The label never changes the category ("not determined") or the decision row.

**C18. "Same direction as the primary" in Section 11.3 — fixed by the owner 2026-12-20: `primary_estimate`** (reclassified in review round 2, 2026-12-20; first written as a reading). Section 11.3 licenses the role statement only if "true task minus note is in the same direction as the primary with its 95% envelope interval excluding zero" (and the object-identity statement likewise for true task minus swapped). Both of the following readings are textual, and they diverge exactly when the primary does not survive:

- `primary_estimate`: "the primary" is the primary's own question-free estimate on $L_F$, and "same direction" is its sign. Consequence: the statement can be licensed when the primary's verdict is "no material change", "not determined" or "opposite direction", in the direction of the primary's estimate, although the statement presupposes a shift; with an estimate of exactly 0 it is never licensed.
- `yesno_direction`: "the direction of the primary" is the direction of the yes/no effect, the positive side of the signed estimate of Section 10.2 (the contrast times the primary's sign, $-1$ for P1 and P2, $+1$ for P3, is positive). Consequence: the statement can be licensed in the yes/no direction even when the primary's own estimate is 0 or of the other sign.

Both are implemented behind one design constant, `ATTRIBUTION_DIRECTION` in `wf/research/ds_pa/exp3_decide.py`, set to `primary_estimate` on 2026-12-20 (the analysis refuses, exit 4, if it is reset to `None` or an unknown value). The consequences listed above for a primary that does not survive no longer arise: under C21 no attribution label is made for a "no material change" or "not determined" primary, so the readings can differ only for an "opposite direction" primary, where `primary_estimate` follows the established shift. Section 11.3 says the attribution "does not change the row", so neither reading changes a verdict or a decision row; the metrics record the rule used.

**C19. Blinding of the gates record.** Section 6 allows the gates job to print only counts, timing, gate booleans and, per condition, the off-format, criterion-3 and criterion-4 shares, never the share of failure or success replies by condition, and keeps the generated replies in a file read only by the gate code until the analysis has run. The denominators of criteria 3 and 4 (the number of replies whose first token is that of `Nothing happens.`, of success-shaped replies, of templated "You" replies) differ between conditions only through the failure-reply and success-reply counts, and the share of on-format replies whose class agrees with the sign of $L_F$ is close to the same information. These are therefore neither printed nor written to the operator-read `gates_<model>.json`; they go to `sealed/gates_sealed_<model>.json`, read only by the gate code and the analysis (which reports them, Section 7 "reported descriptively"). (Corrected after the code review: the first implementation printed the counts.)

**Revised in review round 2 (2026-12-20).** The shares themselves also leak the counts: a share $k/n$ with $n \le 300$ is an exact rational, so a full-precision share stored in the gates file gives back its denominator (for example 0.99333... is 149/150), and a rounded printed share still narrows it. Section 6 sets a ceiling ("prints ... only ... the criterion-3 and criterion-4 shares ... and nothing else"); it does not require any share to be printed or recorded. The code therefore prints and writes to `gates_<model>.json` only the gate booleans per condition (criterion 1 or 2, 3 and 4 passed or not; plus the fixed sample size and the C16 option), and every share and denominator goes to the sealed file. The criteria are decided on the exact values. The same rule covers the smoke record and the run metadata: a generation-consistency violation keeps only its two gaps (sorted, so their order does not follow the condition order), and its condition, greedy first id and scored argmax id go to `sealed/`. Tests plant criterion-3 and criterion-4 shares below 1 that differ between conditions, and a true-task shift; the gates file, stdout and stderr stay byte-identical.



**Owner decisions before freeze:** C1 (the secondary size floor), C16 (criterion 4 and verbs without a template) and C18 (the direction in Section 11.3) were fixed on 2026-12-20 (`half_yesno_same_estimand`, `nonmatch`, `primary_estimate`; revision record Section 15) and set in their code constants (`SECONDARY_FLOOR`, `C4_UNTEMPLATED`, `ATTRIBUTION_DIRECTION`). The analysis or the gates stage still refuses with exit 4 if one is reset to `None` or an unknown value. The freeze tag still waits for the cluster checks of the implementation report and the independent review of these changes.

**C20. A final G0 failure (added in review round 2, 2026-12-20).** Section 7 counts G0 as a gate, so a model whose G0 failure is a property of the model or tokenizer, not a bug, is "not assessable (G0)" with the failing criterion named, never "not run (budget)". After the owner confirms that the failure is final, the operator writes `g0_not_assessable_<model>.json` with `exp3_score --stage g0final` (reason required; needs a `g0_failed` run metadata file of the same addendum; refused if the gates passed). The analysis reports such a model "not assessable (G0)" whatever `not_run_budget.json` says, and refuses (exit 3) a model with a `g0_failed` run metadata file but no such status file. A G0 failure that is a bug is fixed, re-tagged and rerun under a new run name instead.

**C21. Attribution eligibility (owner decision 2026-12-20; a design change of Section 11.3, recorded in Section 15).** `exp3_decide.attribution` takes the primary's final verdict category (after Section 10.3) and evaluates the role and object-identity statements only for "survives, full size", "survives, smaller" and "opposite direction" (`ATTRIBUTION_ELIGIBLE`). For "no material change" and every "not determined" label it returns `attribution_eligible: false`, the statements as `null` (never `true` or `false`), a `no_attribution` text naming the verdict, and the contrasts, with the same values and the same per-condition G2 gating, under `contrasts_not_attributing` with status "reported (unadjusted; attributes nothing)". `report.md` prints them on a separate line headed "reported separately and attributing nothing". Gate-failed, final-G0 and budget-exhausted models carry no attribution block. Test 16 (Section 13).

