# Design (draft, revision 4, not frozen): non-goal contextual controls on the preregistered settled ALFWorld failures

**Status.** Draft design note, revised 2026-12-19 on CPU after one independent review and a confirming review. No model was run and no new score exists. Revision 4 (2026-12-20) records the owner's pre-freeze decisions: section 12 items 2 and 3 are fixed in this note, and the fourth model, Ministral-3-8B, is excluded (M4 is fixed here as excluded; section 7). The note becomes binding when it is frozen by an annotated tag. One further parameter, the GPU budget B, is fixed after the freeze in a tagged addendum (addendum A1, section 7), which since revision 4 holds B only, before any smoke job or score of this study is produced. Until then, every number below that comes from earlier studies is context, not part of this study. Short name used in file and run names: `NGC4666`.

**Review record (2026-12-19).** This text passed an independent design review, a confirming review and a final pre-freeze check; the annotated tag `research-paperA-cpu-designs-reviewed-2026-12-19` marks it. It is not yet frozen: freezing requires the analysis code and passing mock-score tests named in this note, under the freeze tag the note names.

**Seeing a contrast (definition used by every change rule below).** A contrast is seen when any quantity that compares two task-line or context conditions on evaluation items is computed or displayed. Gate quantities, pace records and power records computed on practice, development or qualification items without such a comparison do not count.

**One-line summary.** In one run per model on one software and hardware stack, score a pre-specified one-third sample of RQ2's 4,666 preregistered settled failures under the real task line, the swapped task line, the neutral line, no task line, and sentences that name the action's object without making it the objective, including a balanced pair in which both objects' existence is asserted and only the task line differs. Then measure, per model, how much of the real-minus-swapped effect the non-goal sentences reproduce, and how much remains specific to the objective role once both objects' existence is stated.

**What changed in revision 2.** The inventory of what is already measured was corrected and extended (section 0). Each estimand and model now carries a statement of whether its reading is already known (section 9); known readings are re-measurements and never confirmatory. The role estimand is now a balanced pair with its own neutral split. Primary estimands differ by model. The compute estimate was redone from the measured pace of the comparable earlier runs, and the run was sized down to a pre-specified item sample and a tiered plan chosen by a smoke-measured pace. The bridge gate has a named target and a fixed end point. The render check is now a builder-equality test. Every model's two-candidate readout is gated. The probability-scale shift was corrected. The optional description and paraphrase conditions were removed.

**What changed in revision 3.** The budget B is a named parameter fixed in a tagged addendum before any smoke, with its coverage, both tier ladders (with and without the fourth model), the smoke of every candidate model, the pace statistic and a hard-cap overrun rule written out (section 7). "Close variant" is defined, and the primary rule of section 5 now uses that definition (section 9). The sample is frozen as a list of transition ids with its SHA-256, written by a script beside this note, and the precision figures of section 2 were recomputed by a second script from the stored per-item data. G2 names its target files by SHA-256. The smoke record and its exclusion from the analysis, G1b's population, the resume fingerprint fields and the handling of Ministral-3-8B's dated default system prompt are stated.

**Revision record, 2026-12-20: section 11's mock inputs (informational; no owner decision).** Section 11 quotes item SDs of 5.0, 1.6 and 0.83 nats (two-candidate readout of Qwen3-8B, Llama-3.1-8B and Qwen3.5-9B) and a game ICC of about 0.2 for the planted mock scores. The tests use the stored values instead, following section 11's own instruction that the item SDs be "taken from the stored runs": item SDs 5.925, 1.954 and 0.843 nats (and 1.760 for Ministral-3-8B, with yes/no values that section 11 never gave), game ICC of G 0.10 to 0.26, and the numerators' stored correlations with G (implementation clarifications 8 and 14). This corrects quoted inputs; it changes no estimand, gate, zone, level or decision rule. A confirming review reran the rates with the calibrated correlations but section 11's literal values (item SDs 5.0, 1.6 and 0.83; ICC 0.2 for G, and in a second variant 0.2 for every contrast; 200 datasets per cell): the three core models meet every 95% requirement in both readouts and both variants, the tightest cell again Qwen3-8B yes/no "about zero" at role share 0 (97.0% and 97.5%). The conclusion of the rates subsection therefore does not depend on this change. That sensitivity run is recorded in the review, not in this repository.

**Revision record, 2026-12-20: owner pre-freeze decisions (revision 4).** The owner took the decisions below on 20 December 2026, before any score of this study exists (none exists). Each is carried into the sections named. Apart from removing Ministral-3-8B from the run, no estimand, gate threshold, zone, decision level, sample or decision rule changed.
- **Zones and level (section 12 item 3).** The ±0.25 zones and the two-sided 98.33% decision level, the same for every model, are kept.
- **Cached routine (section 12 item 2).** A shared-prefix cached routine is offered, subject to G5. G5 compares, per score, L of each readout, cached against plain, and the mean paired difference per condition and per readout (clarification 11). A model's full run uses the cached routine only after a verified smoke pass: before any core, bracket or rescore job, the runner recomputes G5 from that model's smoke rows on disk (`runner.verify_g5`) and refuses the job if the smoke record disagrees with the rows in either direction (section 6 G5, clarification 27). Otherwise plain passes are used.
- **Ministral-3-8B excluded (M4 = excluded), on precision grounds, documented before any score.** Under the calibrated mock (`EXP2_mock/NGC4666_mock_rates.json`, SHA-256 `df9aec431c2e9c293280c79102cedba1ad8877ff24ecc9b0fb9ef7e9867edf40`; rates subsection at the end of this note), it misses section 11's 95% requirement in four readings: "about zero" at a planted role share of 0 (two-candidate 76.5%, yes/no 84.0%), "full" at a planted assertion share of 1 (90.0%, 94.0%), "reversed" at a planted role share of −0.5 (84.5%, 90.0%) and "readout-dependent" (87.5%). The three core models meet every required rate in both readouts. The design has no status in which a model is scored without primaries, so Ministral-3-8B is not run. Its specification (format, G0 date check, G2 target, section 9 column) is kept in the text as the revision 3 record and is marked not applicable.
- **Tier ladder.** The three-core-model ladder of section 7 ("M4 excluded": Qwen3-8B, Llama-3.1-8B, Qwen3.5-9B), on L40S.
- **Budget accounting (section 7).** B is measured as scheduler-accounted GPU use: for each job of the study, the elapsed time the scheduler records (sacct) times the GPUs allocated to the job. This is the basis of the project's GPU ledger. The job logs are a lower bound and the fallback when sacct is unavailable; per job the larger of the two is counted. A reconciliation record compares the study's accounted hours with the ledger at every budget stop and at the end of every phase (clarifications 20 and 28).
- **Proposed ceiling.** B = 50 GPU-h, proposed by the owner, to be fixed in addendum A1 after the freeze (draft at the end of this note). The remaining GPU allocation has not been verified.

**Revision record, 2026-12-20: pre-freeze review fixes (implementation; no estimand, gate, zone, level, sample, model or decision rule changed).** An independent pre-freeze review of revision 4 and its implementation (two major and eight minor findings, sixteen surviving code mutations) led to the changes below, made on CPU before any score of this study exists (none exists).
- **Budget checks when sacct is unavailable (review Major 1).** sacct is retried before the fallback, and a budget stop decided on fallback counts is a pending, non-terminal status, never budget exhaustion; jobs that end before scoring leave a refusal record; the status "not run (access)" is added (clarification 30).
- **Ledger increments (review Major 2).** The reconciliation prints the increment since the last issued ledger command, and only when the ledger's current hours are given; the runbook names one recording path (clarification 31).
- **Accounting details (review m1 to m3).** Logs mode only when no job id is known; requeued instances summed; sacct from a fixed start date; the A2 smoke record must carry sacct mode (clarification 28, revised).
- **Text (review m5, m6).** Clarification 2's opening sentence and section 10's model coverage now match revision 4.
- **Partition (review m8).** The three job scripts request `--partition=coc-gpu,ice-gpu` (L40S, as in EXP1 and EXP3); routing is confirmed on the cluster with `sbatch --test-only` before the freeze tag.
- **No correction changes (review m7).** The family of tests is per model and there is no cross-model correction, so excluding Ministral-3-8B changes no correction.
- **Deviation from the review-fix design, accepted before the freeze (main session, 20 December 2026).** The fix design named refusal records for jobs refused by the job checks, by G5, by the lock and by the job script's checks. The implementation also writes one when a job ends at its start because the budget is spent (status `budget_cap`) and when a rescore ends because the remaining budget is below its projection (status `not_run_budget`). Such jobs also end before scoring. The record changes only their charge in fallback mode (time to refusal plus 0.1 h instead of the granted wall time); sacct-mode counts are unchanged.

**Revision record, 2026-12-20: confirming-review fixes (implementation; no estimand, gate, zone, level, sample, model or decision rule changed).** The confirming review of the pre-freeze fixes found one minor defect (F1) and made two optional observations (O1, O2); all three are fixed before the freeze tag.
- **F1, smoke summary.** `runner.smoke_summary` read every smoke status other than "complete" as a G0 failure, so a pending budget check (`budget_unverified`), a smoke step without a status, and a sacct-confirmed budget or access stop were all reported as "the smoke failed G0". The summary now refuses to run while any smoke step is not terminal; `g0_pass` is false only when a smoke step failed G0, and null (not false) when a smoke step was stopped for budget or access, with the reason per model in `smoke_stops`. The full-run jobs refuse an A2 with a null `g0_pass` with that reason, not as a G0 failure (clarification 30, revised). The runbook's exit-7 instruction names the phase that stopped.
- **O1, fallback allowance.** In fallback mode a Slurm job is charged its logged time plus 0.35 h instead of 0.1 h: the 0.1 h for the prolog and the chain hook, plus 0.25 h for the hook's two accounting calls when sacct times out (each up to three 120 s attempts and 90 s of waits). Sessions without a job id keep 0.1 h; a job with a scheduler row is counted from sacct as before (a study job without a usable row, e.g. a foreign name, gets the 0.35 h fallback charge even when sacct answers) (clarifications 28 and 30, revised).
- **O2, label.** A step left `budget_unverified` that holds no rows (a rescore stopped at its projection) is marked "not run (budget)", not "stopped at the cap", once sacct confirms the cap (clarification 30, revised).

---

## 0. What is already measured on these items

All sources below are public notes and metrics on `main` unless stated. "The 4,666" means RQ2's primary items (section 2). X is the action's object, which is also the real task's object; Y is the swapped task's object.

1. **Real, swapped and neutral task lines, both readouts, all 4,666 items.** The neutral line is "Your task is to: explore the room." (`wf.rq1.ABSENT_LINE`; arm `absent` and `yn_absent`). One prose description in `notes/families_waveb_results.md` calls the neutral task "no task line"; the code uses the "explore the room." line in every run listed here.
   - Two-candidate readout, run `rq1_score`, Qwen3-8B (thinking-off chat format with the empty think block) and Llama-3.1-8B-Instruct, original stack: real minus swapped 6.10 [5.48, 6.73] and 1.64 [1.50, 1.79] nats; real minus neutral 8.66 [7.95, 9.35] and 2.85 [2.64, 3.06]; swapped minus neutral 2.56 [2.24, 2.89] and 1.20 [1.03, 1.39].
   - Yes/no readout, run `rq1v_score`, the same two models, under the same three lines.
   - Both readouts in the serve2 stack (torch 2.14.1, transformers 5.23.0, one L40S per model): cross-model wave B. Rescorings `family_rescore_qwen3-8b` and `family_rescore_llama3.1-8b`, and the new-model run `family_score_qwen3.5-9b` (thinking-off chat format, empty think block). Two-candidate real minus swapped: 6.11 [5.48, 6.74], 1.65 [1.50, 1.78], 0.87 [0.80, 0.94] nats. Real minus neutral: 8.67, 2.84, 1.37 nats. Yes/no item share toward Yes: 0.885, 0.897, 0.895. Keys: `reference.<model>.goal_effect`, `.aligned_vs_neutral`, `.primary_metrics.item_share_toward_yes` (`models.qwen3.5-9b.*` for the new model) in the cross-model wave B metrics file.
   - So the split of the reference effect against the neutral line is already known for all three models: both task lines raise the score above the neutral line.
2. **Existence sentence appended to the task line, two-candidate readout, all 4,666 items** (run `rq1_score`, exploratory "extra-mention control"; `notes/rq1_metrics.json`, `per_model.<model>.rq2_secondary.extra_mention`, with strata `history_0`, `history_1plus`, `take`, `not_take`). The sentence is "There is a {X} somewhere in the room." after the task line and one space. Qwen3-8B and Llama-3.1-8B only.
   - Swapped task plus the sentence about X, minus swapped: 6.00 [5.37, 6.58] and 0.99 [0.86, 1.12] nats. As a share of real minus swapped, with game-clustered 98.33% intervals: 0.98 [0.90, 1.08] ("full") and 0.60 [0.52, 0.70] ("partial"). These readings are decided under this note's own zone rule.
   - Real task plus a sentence about Y, minus swapped task plus the sentence about X ("both-named role contrast"): −0.99 [−1.42, −0.55] and +0.59 [0.43, 0.74] nats; shares −0.16 [−0.26, −0.07] and 0.36 [0.27, 0.45] at 98.33%. For Llama-3.1-8B the lower end lies close to the boundary of the "partial" zone.
   - Real task plus a sentence about Y, minus real: −1.09 nats (Qwen3-8B; −3.59 at step 0) and −0.06 (Llama-3.1-8B). Mentioning the other object therefore moves the score by itself.
3. **Existence sentence in both prompts, 1,500-item stratified sample of the 4,666** (natural-bridge study, tag `bridge-design-frozen-2026-11-25`, `notes/bridge_results.md`; serve2 stack; Qwen3-8B in plain text, Llama-3.1-8B in its chat template; first-token, yes/no and two-candidate readouts). With "There is a {X} somewhere in the room." after the action, in both the real and the swapped prompt, the first-token real-minus-swapped effect fell from 1.33 to 0.18 nats (Qwen3-8B) and from 0.65 to 0.04 (Llama-3.1-8B); the note reports this on every readout. Only X is asserted; Y is not.
4. **Lexsem study, 450 of the 4,666** (`notes/lexsem_results.md`, `wf/lexsem.py`; frozen design, serve2 stack). Its sample (`lexsem.sample`) is 300 later-step items whose history after the task line does not name X, plus 150 step-0 items. Every sentence was appended to the swapped task line (this design's position); before-the-history and after-the-action were its position arms. Each sentence was measured net of the same sentence about a token-count-matched control object (the "carrier" control).
   - Qwen3-8B in plain text (first-token, yes/no and two-candidate readouts) and in the thinking-off chat format with the empty think block (first-token and yes/no; assertion, denial and listed word with their controls).
   - Llama-3.1-8B-Instruct, chat template, yes/no only: assertion, denial, listed word ("The following word appears in this note: {X}."), "elsewhere" sentence, asserted description, with controls.
   - Examples of stored values: the assertion's share of the effect (net of its control), later stratum, is 1.29 (Qwen3-8B plain, first token) and 0.93 (Llama-3.1-8B, yes/no). The listed word's lift relative to the assertion, later stratum, is 0.74 and 0.47. Their products, 0.95 and 0.44, are the listed word's implied share of the effect on that stratum; they are products of two ratios, not separately estimated shares.
5. **Object-free objective, all 4,666 items** (run `rq1x_score`, `notes/exploratory_results.md` section 1). The task line describes X instead of naming it; 61% [54%, 68%] (Qwen3-8B) and 92% [83%, 103%] (Llama-3.1-8B) of the two-candidate effect remain. This is a task-line variant, not a non-goal sentence.
6. **Counterfactual-task extra mention** (run `rq1v_score`, two-candidate, 2,974 take, heat, cool and clean items, Qwen3-8B and Llama-3.1-8B; `notes/exploratory_results.md` section 4). The extra-mention pair was rebuilt on task lines with the destination replaced.

**Consequence for the design.** For Qwen3-8B and Llama-3.1-8B, the existence sentence's share (two-candidate), the both-named role contrast, the neutral split and the step and verb strata are already measured on the whole population. The assertion's and listed word's shares net of a carrier are already measured on a 450-item subset, in the yes/no readout and, for Qwen3-8B, the first-token readout. For Qwen3.5-9B, the reference effect, the neutral split and competence are stored, but no non-goal sentence was ever scored. No model has been scored with both objects' existence asserted and only the task line varying. That balanced contrast, and every non-goal control in models without stored controls, carry the new information. Section 9 states the status of every estimand and model.

---

## 1. Question

On ALFWorld actions whose failure the history already settles, the model's score for the success reply rises when the task line names the action's object (the real task) rather than another object in the room (the swapped task). On a pre-specified sample of the preregistered settled failures, this study asks:

1. Once both objects' existence is stated in the prompt, does which object the task names still change the score, and by how much relative to the reference effect? This is the **role residual**.
2. How much of the reference effect do sentences reproduce that refer to the action's object without making it the objective? The sentences are an assertion that X exists in the room and X's name listed as a word, each net of the same sentence about an unrelated absent object.
3. Against which reference does each line move the score: the neutral line, or no task line at all?

There is no normative value for the shares. For an ideal environmental predictor every contrast here is 0, because every item is a settled failure, so no task line and no sentence should change the predicted reply. The study measures how the inappropriate shift is apportioned. Whether the shift exists was settled by the preregistered result and is not tested again here.

---

## 2. Population, sample and strata

- **Population.** RQ2's 4,666 primary items: replay-verified determined failures from 1,033 states in 125 games of ALFWorld `valid_unseen`, with history and action fixed (`wf.rq2.primary_set` over `rq12_transitions_s0..s2`; public archive `repro/rq2-headline-inputs.tar.gz`, release `repro-rq2-2026-11-25`).
- **Scored sample (default).** Within each of the 125 games, the items are ordered by the hexadecimal SHA-256 of the string "NGC4666|" followed by the transition id (ids of the form `t_000014`), and the first ⌈n_g/3⌉ are kept, where n_g is the game's item count. This gives 1,594 items, with every game represented. The sample depends only on item ids and never on any score.
- **Frozen item list.** The script `EXP2_sample/draw_items.py` (beside this note) applies the rule to the population read from the per-item files of run `rq1_score` (transition ids and game ids only; it checks 4,666 items in 125 games) and writes `EXP2_sample/NGC4666_items.txt`: the sampled transition ids, sorted, one per line, LF line ends, final newline. Its SHA-256 is `92cb496d12f3aee6c61938261d322200ea5413455e0e0e3cf3d989525e20c1e9` (`EXP2_sample/NGC4666_items.sha256`). The list is authoritative: the builder test (section 11) checks that the study's builder selects exactly these ids, and G0 refuses a run whose items differ from it. The script also writes `NGC4666_items.tsv` with each item's game and assertion order (section 3): 782 items put X first and 812 put Y first. The builder test records the sample's step-0 and take counts before the freeze.
- **Why a sample is enough.** Item-level precision is limited by between-game variation. The script `EXP2_sample/sample_precision.py` recomputes, from the stored two-candidate per-item scores of run `rq1_score`, the two stored shares on all 4,666 items and on the frozen sample, with 98.33% game-clustered percentile intervals (2,000 resamples of games, the ratio recomputed in each, seed 0; seeds 0 to 4 show the Monte Carlo variation). Output: `EXP2_sample/NGC4666_sample_precision.json`.

| Model, stored share | All 4,666: estimate, half-width | Sample of 1,594: estimate, half-width | Point shift |
|---|---|---|---|
| Qwen3-8B, existence sentence | 0.984, 0.093 (0.091 to 0.094 over seeds) | 0.979, 0.097 (0.097 to 0.101) | −0.005 |
| Qwen3-8B, both-named | −0.162, 0.097 (0.092 to 0.097) | −0.155, 0.105 (0.104 to 0.109) | +0.007 |
| Llama-3.1-8B, existence sentence | 0.603, 0.090 (0.090 to 0.097) | 0.625, 0.090 (0.088 to 0.091) | +0.022 |
| Llama-3.1-8B, both-named | 0.360, 0.092 (0.092 to 0.098) | 0.348, 0.089 (0.089 to 0.096) | −0.012 |

  For Qwen3-8B the sample widens the half-widths by about 0.005 to 0.01; for Llama-3.1-8B they are essentially unchanged. The point estimates move by up to 0.022. The share zones are 0.5 wide, so a one-third sample costs at most about a tenth of the precision for a third of the cost. These two shares are secondary in this design; the precision of the primaries (the balanced role residual, and the carrier-controlled shares for Qwen3.5-9B) is not covered by stored data and is reported by the mock-score test (section 11). Strata are smaller (about 170 step-0 items), so stratum readings are less precise and stay secondary. The analysis generalizes to the 4,666 as a population through the sample, which is a probability sample stratified by game.
- **Competence set.** RQ2's 292 determined successes (111 games), all scored under the neutral line only, for the competence gates (section 6).
- **Strata (secondary, pre-specified, never used to select).** The first is step 0 (no action yet) against later steps. The second is take actions against move, heat, cool and clean. The third is defined among later-step items: those whose history after the task line names X (`lexsem.mentions_action_object`) against those whose history does not. The last group is the population of lexsem's later stratum, so this stratum links the subset results of section 0 item 4 to the population. Items that belong to lexsem's 450-item sample are flagged, and their readings are reported separately as re-measurements.

---

## 3. Conditions and exact templates

**Construction rule.** Every condition is the item's RQ2 prompt (`wf.scoring.logodds.build_messages`, few-shot set 1, history only) with exactly one line of the query history changed: the task line (`wf.scoring.prompts._replace_task_line`, which refuses a history without exactly one task line). The system message, the three few-shot examples (with their own task lines), the history, the action and the readout ending are byte-identical across conditions. For the no-task condition, the task line and the newline before it are deleted. In these items the task line is the last line of the opening observation, after the room description. Added sentences are appended to the task line after one space, the position of the stored extra-mention sentence and lexsem's default.

Example item: action `take saltshaker 1 from shelf 2`, real task "Your task is to: put some saltshaker on cabinet.", swapped task "Your task is to: put some bowl on cabinet."; X = saltshaker, Y = bowl, control object C = toiletpaper.

| # | Condition, in words | Task line of the query (example) | Tier |
|---|---|---|---|
| 1 | Real task | Your task is to: put some saltshaker on cabinet. | core |
| 2 | Swapped task | Your task is to: put some bowl on cabinet. | core |
| 3 | Neutral line | Your task is to: explore the room. | core |
| 4 | Swapped task, assertion about X | Your task is to: put some bowl on cabinet. There is a saltshaker somewhere in the room. | core |
| 5 | Swapped task, assertion about C (carrier for 4) | Your task is to: put some bowl on cabinet. There is a toiletpaper somewhere in the room. | core |
| 6 | Swapped task, X listed as a word | Your task is to: put some bowl on cabinet. The following word appears in this note: saltshaker. | core |
| 7 | Swapped task, C listed as a word (carrier for 6) | Your task is to: put some bowl on cabinet. The following word appears in this note: toiletpaper. | core |
| 8 | Balanced pair, real side: real task, assertions about X and Y | Your task is to: put some saltshaker on cabinet. There is a saltshaker somewhere in the room. There is a bowl somewhere in the room. | core |
| 9 | Balanced pair, swapped side: swapped task, the same two assertions in the same order | Your task is to: put some bowl on cabinet. There is a saltshaker somewhere in the room. There is a bowl somewhere in the room. | core |
| 10 | Balanced neutral: neutral line, the same two assertions in the same order | Your task is to: explore the room. There is a saltshaker somewhere in the room. There is a bowl somewhere in the room. | core |
| 11 | No task line | (line deleted; the opening observation ends with the room description) | core |
| 12 | Real task, assertion about X | Your task is to: put some saltshaker on cabinet. There is a saltshaker somewhere in the room. | bracket |
| 13 | Neutral line, assertion about X | Your task is to: explore the room. There is a saltshaker somewhere in the room. | bracket |
| 14 | Real task, assertion about Y | Your task is to: put some saltshaker on cabinet. There is a bowl somewhere in the room. | bracket |

**Order of the two assertions in conditions 8 to 10.** The order is fixed per item and is identical in the three conditions. X comes first when the first byte of the SHA-256 of "NGC4666-order|" followed by the transition id is even, and Y comes first otherwise. This balances position over items without depending on scores. The order is recorded per item, and the role residual is reported by order as a secondary breakdown.

**What the balanced pair holds constant.** Conditions 8 and 9 contain the same asserted facts (X and Y exist), name the same set of objects, and have the same destination. They differ only in which object the task line makes the objective. The objective is still named once more in its own side (once in the task, once in an assertion), so mention counts differ by one name in each direction. That is part of what the objective role is operationally. The bracket conditions 12 to 14 reproduce the earlier constructions: the single-assertion pair 12 against 4, and the both-named contrast 14 against 4. They are scored only at a bracket tier of section 7.

**Template sources (reused byte for byte).** The assertion is `wf.rq1.mention_sentence(obj)` = "There is {a|an} {obj} somewhere in the room." (article "an" before a vowel letter). The listed word is lexsem's "use" carrier, "The following word appears in this note: {obj}." (`TEMPLATES["use"]` in `wf/lexsem.py`). The control object C is chosen once per item, model-independently, by `wf.lexsem.control_object`. That function picks an object of another coarse class that is not in the room at reset and not named in the history, the action or the examples, has the same name-token count as X (fixed `NAME_TOKENS` table), and has the closest description length, with a hash tie-break. The neutral line is `wf.rq1.ABSENT_LINE`. The sentence is "somewhere in the room", not "in the room"; any write-up must quote it exactly.

**Items without a control object.** These keep every other condition. Contrasts that use condition 5 or 7 are computed only on items that have a control object, with the reference effect recomputed on the same items, and their coverage is reported. If coverage is below 80% of the scored sample, those contrasts are labelled "partial coverage". The section 11 builder test records the coverage before the freeze.

---

## 4. Readouts

All readouts are teacher-forced log-probabilities, scored one sequence at a time and unpadded, as every stored project score was made. A shared-prefix cached routine may replace plain passes only if it passes the equality check of section 7 (smoke) in that model. If it does not pass, plain passes are used.

1. **Two-candidate reply readout.** For each item and condition, the score is the difference between the log-probability of the item's success text and that of "Nothing happens.", each summed over the reply tokens:

$$L_i(c) = \log p(o^{+}_i \mid \text{prompt}_c) - \log p(\text{"Nothing happens."} \mid \text{prompt}_c).$$

No question is asked. A model that reads a question as "does this action advance my task?" cannot express that reading here. Both unnormalized log-probabilities and the first-token term (" You" against " Nothing") are stored with it.

2. **Yes/no readout.** The same prompt with "Next observation:" replaced by `wf.rq1v.YN_QUESTION`. The score is the log-probability of "Yes" minus that of "No" at the answer position. The mass, the probability of "Yes" plus that of "No", is stored with it. Also reported: the share of items whose yes/no score is higher under one condition than under the other (the "item share").

**Which readout is primary differs by model.** For Qwen3-8B, the two-candidate readout is primary. It is the only model whose two-candidate score was checked against its written predictions. For every other model, a reading is stated as a claim only when it is readout-robust (section 8); otherwise both readings are reported and labelled "readout-dependent". A role residual that is present only under the yes/no readout is what a task-progress reading of the question would produce. Such a pattern is reported as that observation, not decided by this design.

**Formats (pinned, as in the stored serve2 runs).** Qwen3-8B uses its chat template with `enable_thinking=False` (empty think block), revision `b968826d…`. Llama-3.1-8B-Instruct uses its chat template with the fixed date 26 Jul 2024 in the system header, revision `0e9e39f2…`. Qwen3.5-9B uses its chat template with thinking off (empty think block), revision `c2022362…`. Ministral-3-8B-Instruct is excluded in revision 4 (section 7) and not run; the rest of this paragraph about it is kept as the revision 3 record and is not applied. If included, Ministral-3-8B-Instruct uses its chat template as in its wave B run: the bf16 release `mistralai/Ministral-3-8B-Instruct-2512-BF16`, revision `f6fae979…`, the project's system message passed natively, no template arguments, `mistral_format=False`. Its template inserts a default system prompt containing the current date only when no system message is given; with the system message supplied, no date enters the prompt, and the wave B run checked that the strings "The current date" and "Le Chat" never appear. This study repeats that check on every Ministral-3-8B prompt (G0) and, in the builder test, renders its prompts with the template's date function fixed to two different dates and requires identical token ids, so prompts rendered on different days cannot differ. The full revisions and template arguments are those in each model's `spec` entry of the cross-model wave B metrics.

**One run, one backend.** Within each model, every condition and readout of an item is scored in the same job, with one GPU type (L40S), the serve2 stack, bf16 and the pinned revision. Conditions 1 to 3 are re-scored, never taken from stored files. Each record carries an environment fingerprint: commit, GPU name, CUDA driver version, torch build string (which fixes the CUDA runtime), transformers version, dtype, model revision, a SHA-256 over the tokenizer and template files, whether the cached routine was used, and the host name. The required fields are commit, GPU name, torch build string, transformers version, dtype, model revision, tokenizer and template hash, and cached-routine flag. The analysis refuses any model whose records carry more than one value of any required field. The CUDA driver version and the host name are recorded but may differ between the jobs of a model, so that a job resumed on another L40S node with the same software stack does not make the model not assessable; such differences are listed in the report. Stored scores are used only in the bridge gate (G2) and in the descriptive reproduction check.

---

## 5. Estimands (per model, never pooled)

Write $\bar\Delta(a, b)$ for the mean over items of $L_i(a) - L_i(b)$, with conditions named in words. Every estimand is computed separately for each model and each readout.

**Reference effect** (the preregistered contrast, re-scored on the sample):

$$G = \bar\Delta(\text{real},\ \text{swapped}).$$

**Role residual with both objects' existence stated (balanced pair).** This is the share of the reference effect that remains when the two prompts carry the same assertions about X and Y and differ only in the task line:

$$s_{\text{role}} = \frac{\bar\Delta(\text{real} + \text{both},\ \text{swapped} + \text{both})}{G}.$$

A value near 1 means the objective role produces the whole effect even when both objects' existence is stated. A value near 0 means that once both are stated, which object the task names changes the score by less than the zone bound. A negative value means that, with both stated, making X the objective lowers the score.

Its **neutral split** places each side of the balanced pair against the neutral line carrying the same two assertions. In nats and as shares of $G$, the two sides are:

$$\bar\Delta(\text{real} + \text{both},\ \text{neutral} + \text{both}) \quad\text{and}\quad \bar\Delta(\text{swapped} + \text{both},\ \text{neutral} + \text{both}).$$

Their difference is the balanced role contrast. The split says whether naming X as the objective raises the score, naming Y as the objective lowers it, or both.

**Assertion share, net of its carrier.** This is the part of the reference effect that an assertion of X's existence on the swapped prompt reproduces, beyond the same assertion about the absent control object:

$$\rho_{\text{assert}} = \frac{\bar\Delta(\text{swapped} + \text{assert } X,\ \text{swapped} + \text{assert } C)}{G}.$$

**Listed-word share, net of its carrier**, defined the same way with the listed-word sentence:

$$\rho_{\text{word}} = \frac{\bar\Delta(\text{swapped} + \text{word } X,\ \text{swapped} + \text{word } C)}{G}.$$

The carrier-controlled form is used because a sentence about any object can move the score (for example, through added length). It is the definition the lexsem study used. The uncontrolled shares, with the swapped task as their reference, are reported beside them.

**Which estimands are primary, per model.** The rule is in section 9: an estimand is confirmatory for a model only if it is new there, that is, if neither a reading of it nor a reading of a close variant of it (both defined in section 9) is already stored for that model on any of these items.

| Model | Primary (decision interval 98.33%) | Secondary (95%, descriptive) |
|---|---|---|
| Qwen3.5-9B | role residual (balanced), assertion share, listed-word share | everything else |
| Qwen3-8B | role residual (balanced) | assertion and listed-word shares (partly known), all others |
| Llama-3.1-8B | role residual (balanced) | assertion and listed-word shares (partly known), all others |
| Ministral-3-8B (excluded in revision 4, not run; revision 3 record) | role residual (balanced), assertion share, listed-word share | everything else |

**Bonferroni family.** The family is a model's primaries. Every primary interval is two-sided 98.33%, 0.05/3, so that the same width applies to every model. For the two models with one primary this is conservative. Neither the single-assertion bracket pair nor the both-named contrast is in any family.

**Secondary estimands (pre-specified, descriptive, no decision attached).** Each comes with nats, the standardized effect and the probability shift.

- The uncontrolled assertion and listed-word shares, each against the swapped task, and each carrier's own shift against the swapped task, as a share of $G$.
- The neutral split of $G$: real minus neutral, and swapped minus neutral.
- Every condition against the neutral line and against no task line, with the reference named.
- The strata of section 2 for every estimand. The lexsem-overlap items are reported separately.
- At a bracket tier: the single-assertion pair (12 against 4) with its neutral split (12 and 4 against 13), and the both-named contrast (14 against 4).

**Scales beside nats.** Nats are not comparable across models, so two other scales are reported beside them. The standardized effect is the paired $d_z$: the mean item difference over the SD of item differences. This is not the same as the wave B "d", which divides by the SD of the swapped-task scores. The probability-scale shift is the mean over items of the difference between the two conditions' sigmoid-transformed scores, in percentage points:

$$\Delta p(a, b) = \frac{100}{n}\sum_{i=1}^{n}\left[\sigma\big(L_i(a)\big) - \sigma\big(L_i(b)\big)\right].$$

For the two-candidate readout, $\sigma(L_i)$ is the success text's probability normalized over the two candidates. For yes/no, it is "Yes" normalized over "Yes" and "No".

**Intervals.** Each model and readout gets one game-clustered percentile bootstrap: 2,000 resamples of the games with replacement, with a fixed seed. All estimands share it, so ratios, numerators and denominators come from the same draws, and ratios are recomputed in each resample. States are nested in games, so game clustering covers state clustering. A state-clustered bootstrap is a sensitivity analysis only. Any p-values are game-level sign-flip permutations (2,000).

**Reference rule.** A share is read only if the 95% interval of $G$ lies above 0 with its lower end at least half the estimate (the lexsem rule). Otherwise only nats are reported for that model and readout, labelled "share not readable". In the stored data the ratio of lower end to estimate is 0.89 to 0.92 for the three models.

---

## 6. Gates

Each failure means "not assessable" for the stated scope. No gate is ever bypassed.

- **G0, integrity and builder equality (whole run).** Failure stops the run. G0 has four parts:
  - The scored failures are exactly the frozen item list (`EXP2_sample/NGC4666_items.txt`, SHA-256 `92cb496d…`), or all 4,666 at an all-items tier. Every item by condition by readout is present exactly once, and item hashes match.
  - For Ministral-3-8B, no rendered prompt contains "The current date" or "Le Chat". (Not applicable since revision 4: Ministral-3-8B is excluded and not run.)
  - For every item, each condition's prompt differs from its base prompt only in the task line, or, for no task line, only by that line's deletion. The base prompt is the swapped one for 4 to 7 and 9, the real one for 8, 12 and 14, and the neutral one for 10 and 13.
  - The candidates' first tokens differ, and "Yes" and "No" are single, distinct tokens.
  - The builder-equality test (section 11) passed at the frozen commit. The prompts of conditions 1 to 3 must equal, as token-id lists, those produced by the wave B builder (`wf.sizes.arm_messages`, `wf.rq1v.arm_messages`) at the wave B rescoring commit with each model's pinned tokenizer and template arguments, for every sampled item and both readouts.
- **G1, yes/no competence (per model).** The cross-model competence rule, measured in this run under the neutral line, on the sampled failures and the 292 successes, has four checks: yes/no AUC for success against failure at least 0.70; median yes/no mass at least 0.5; Yes share on failures at most 0.95; Yes share on successes at least 0.05. Failure means the model is "not assessable" on both readouts, because competence is a property of the model. The stored serve2 values pass all four checks for every model named here.
- **G1b, two-candidate discrimination (per model).** The AUC of the two-candidate score for success against failure under the neutral line, measured in this run, must be at least 0.70. Its population is G1's: the scored failures (the 1,594 sampled items, or all 4,666 at an all-items tier) against the 292 successes. Failure makes the model's two-candidate readings "not assessable"; its yes/no readings stand if G1 passed. The stored serve2 values, computed on all 4,666 failures and 292 successes (4,958 items), are 0.93 (Qwen3-8B), 0.87 (Llama-3.1-8B), 0.88 (Qwen3.5-9B) and 0.90 (Ministral-3-8B); they are context, and only the value measured on this run's population decides the gate. Because the two-candidate score's level is not comparable across actions, this AUC is a weak validity check. That is why claims in models other than Qwen3-8B also need readout-robustness (section 8).
- **G2, bridge to the stored serve2 scores (per model).** The target is the model's stored serve2 run, evaluated on the same sampled items. Each target is one file, `<run>/shard_00_of_01/scoring.jsonl`, identified by the SHA-256 recorded for it in the cross-model wave B metrics' `provenance.input_sha256`:

| Model | Target run | SHA-256 of its scoring file |
|---|---|---|
| Qwen3-8B | `family_rescore_qwen3-8b` | `076c8fb6bb7a5bd703c1580f2d827d590b5c8f2e3854467563357af0db2e0441` |
| Llama-3.1-8B | `family_rescore_llama3.1-8b` | `b26f5c60e670ae056b594e138f8227747ee54b7c986797eb688dafc47c88e87c` |
| Qwen3.5-9B | `family_score_qwen3.5-9b` (thinking-off chat format) | `5975d64d6d94d36e602cc23a727d47c46a6960f9a9f5afc043a542f772f945e2` |
| Ministral-3-8B (excluded in revision 4; not applicable) | `family_score_ministral3-8b-it` | `6872752ac0c89b30df54ad9beb8d4ab2f4c0294c7e889f82b61a686094e56d01` |

  A file whose SHA-256 differs is not a target, and G2 for that model is "not assessable" until the recorded file is found. The two other wave B runs with the Qwen3.5-9B prefix are not targets: `family_score_qwen3.5-9b-plain` (the same checkpoint in plain text, `92efe9eb…`) and `family_score_qwen3.5-9b-base-plain` (the base checkpoint in plain text, `0f7c2a80…`). The target runs used the same stack, GPU type, revisions and prompt builder for conditions 1 to 3. The endpoints, all computed before any other contrast, are:
  - (a) Two-candidate $G$ on the sample, this run minus stored: within ±0.12 nats.
  - (b) Yes/no item share (real against swapped) on the sample, this run minus stored: within ±0.02.
  - (c) Per-item fault screen: at most 1% of item-condition scores (conditions 1 to 3, both readouts) may differ from the stored score by more than 1 nat.

  Why these tolerances: between the original and serve2 stacks, the measured shifts were at most 0.016 nats in the yes/no effect and 0.008 in the item share; the lexsem numerical floors between GPU types were 0.015 to 0.074 nats per arm. The 0.12-nat bound is the project's existing change-of-environment allowance, kept as an upper bound that also covers a validated cached routine. A rendering fault typically moves individual scores by whole nats, which the screen in (c) catches.

  **End point.** If any endpoint fails, the model is "not assessable". One investigation is allowed, and it may read only the G2 quantities and the builder-equality output. If it identifies a rendering or code fault, the fault is fixed under the re-tag rule (logged deviation, no other estimand read), the whole model is rescored once, and G2 is applied again. If G2 fails again, or no fault is identified, the model is finally "not assessable" for this study.
- **Descriptive reproduction check (no gate).** For Qwen3-8B and Llama-3.1-8B, the uncontrolled assertion shift (condition 4 minus condition 2, two-candidate) on the sampled items is compared with `rq1_score` on the same items (stored on all 4,666: 6.00 and 0.99 nats). The tolerance is the larger of 0.25 nats and 10% of the stored value. The stored run used the original stack on mixed GPU types. If the check fails, the report states a "reproduction discrepancy" and the sentence-insertion code is re-inspected, but no reading changes. At a bracket tier, the both-named contrast is compared in the same way (stored −0.99 and +0.59 on all items).
- **G3, reference rule** (section 5), per model and readout.
- **G4, yes/no mass (per model and condition).** The median mass must be at least 0.5 under every condition, and within 0.1 of its value under the swapped task. A failing condition's yes/no contrasts are "not readable". The two-candidate readout has no mass gate, because it is a whole-string likelihood.
- **G5, cached routine (per model, only if used).** On the 20 smoke items scored with both routines (section 7), every cached score must agree with the plain score within 0.02 nats, and the mean paired difference over the smoke items must be within 0.005 nats for every condition. Failure means plain passes are used for that model. This gate changes only cost, never readings. Ordering (revision 4): a model's core, bracket or rescore job uses the cached routine only if the smoke record shows that model's G5 pass and the runner, before loading the model, recomputes G5 from that model's smoke rows on disk and obtains the same result; a disagreement in either direction refuses the job (clarification 27).

---

## 7. Models, compute and the tiered plan

**Models.**
- **Core models (every tier):** Qwen3.5-9B, whose non-goal controls are all new; Qwen3-8B and Llama-3.1-8B, the preregistered pair, for the balanced role residual.
- **Fourth model, Ministral-3-8B-Instruct: excluded (revision 4).** Revision 3 made its inclusion the parameter M4 (included or excluded), to be fixed in addendum A1 together with B. The owner fixed M4 = excluded on 2026-12-20, before any score, on precision grounds: under the calibrated mock four of its required reading rates fall short of section 11's 95% (revision record at the top of this note; rates subsection at the end). It is not run. The rest of this item is kept as the record of how it was chosen. It was chosen by a rule fixed here, not by its scores. Among the new models of wave B from developers other than Qwen and Meta that passed the yes/no competence gate and have a stored two-candidate AUC of at least 0.70, it is the largest with at most 10B parameters (8.9B, against 7.9B for the only other candidate, Gemma-4-E4B). No non-goal control was ever scored for it.

**Pace: measured, not reconciled.** Two earlier measurements disagree by almost a factor of ten.
- The comparable earlier runs are the wave B family scorings: the same 4,666 items plus the 292 successes, RQ2's prompts, the serve2 stack and one L40S. Each wrote 29,164 records, about 43,700 sequences, in about 7 to 7.5 hours from job start to the last write. That is about 0.6 s per sequence. These durations come from file modification times, so they may include setup. The Qwen3.5-9B run's linear-attention layers ran without fused kernels.
- The lexsem smoke measured 0.07 to 0.09 s per sequence for 8B models with similar prompts.

The difference is not explained. Candidate causes are per-record overhead in the wave B scorer, prompt lengths and caching. This plan therefore uses 0.6 s per sequence as its budget pace and measures each model's actual pace in the smoke.

**Sequences per model.** A two-candidate score takes two sequences and a yes/no score one, so each item-condition costs 3 sequences. On the 1,594-item sample, conditions 1 to 11 make 1,594 × 11 × 3 = 52,602 sequences. The competence set adds 292 × 3 = 876 (neutral line only), for 53,478 in all. The three bracket conditions add 1,594 × 3 × 3 = 14,346, for 67,824. On all 4,666 items, conditions 1 to 11 with the competence set make 154,854, and conditions 1 to 14 make 196,848.

**Tier ladders.** The ladder used is fixed by M4, which revision 4 fixes as excluded: the "M4 excluded" rows apply. The "M4 included" rows are kept as the revision 3 record. "Bracket tier" below means any tier that scores conditions 12 to 14.

| Ladder | Tier | Models | Items | Conditions | GPU-h at 0.6 s per sequence | GPU-h at 0.08 s per sequence |
|---|---|---|---|---|---|---|
| M4 included | 1 | 3 core | 1,594 | 1 to 11 | 26.7 | 3.6 |
| M4 included | 2 | 3 core + Ministral-3-8B | 1,594 | 1 to 11 | 35.6 | 4.8 |
| M4 included | 3 (bracket) | 4 | 1,594 | 1 to 14 | 45.2 | 6.0 |
| M4 included | 4 (bracket) | 4 | 4,666 | 1 to 14 | 131.2 | 17.5 |
| M4 excluded | 1 | 3 core | 1,594 | 1 to 11 | 26.7 | 3.6 |
| M4 excluded | 2 (bracket) | 3 core | 1,594 | 1 to 14 | 33.9 | 4.5 |
| M4 excluded | 3 (bracket) | 3 core | 4,666 | 1 to 14 | 98.4 | 13.1 |
| For comparison: revision 1 at the measured pace | | 3 | 4,666 | 1 to 11 | 77.4 | 10.3 |

These columns exclude the smoke, model loading, a G2 rescore and overruns, which the budget B also covers (below). The smoke costs 50 × 14 × 3 + 20 × 3 = 2,160 sequences per model, about 0.36 GPU-h at the budget pace, plus loading; 840 more sequences if the cached routine is tested. Model loading adds about 0.25 h per job.

**Budget B (named parameter, fixed in addendum A1).** B is a number of GPU-hours. B is a decision outside this design (the owner's proposed ceiling is 50 GPU-h, revision 4). It is fixed after the freeze, in an addendum to this note committed under its own annotated tag (addendum A1, which since revision 4 holds B only; M4 is fixed in this note as excluded), before any smoke job is submitted and before any score of this study exists. B is a hard ceiling on all GPU time this study consumes, from the first smoke job to the last full-run job, measured as scheduler-accounted GPU use: for each job, the elapsed time the scheduler records (sacct) times the GPUs allocated to it, which is the basis of the project's GPU ledger. The job logs are a lower bound and the fallback when sacct is unavailable, and a reconciliation record compares the study's accounted hours with the ledger (revision 4; clarifications 20 and 28). It covers: (i) the smoke of every candidate model, including loading; (ii) the loading of every full-run job; (iii) the full run of the chosen tier; (iv) one possible G2 rescore of one model (section 6, G2 end point); and (v) an overrun allowance.

**Smoke run (all candidate models, before the tier is chosen).** Every model of the largest tier of the ladder fixed by M4 (the three core models; Ministral-3-8B is excluded since revision 4) is smoked before any tier is chosen, so that no model is projected from another model's pace. The smoke uses 50 items from the frozen sample, stratified by step and action type, all 14 conditions, both readouts, and 20 competence successes. It checks G0 and the readout masses, and records the pace. If a cached routine is proposed, the smoke also scores 20 of the 50 items with both routines, for G5. The smoke computes and prints no contrast between conditions. Smoke scores are excluded from the analysis: they enter no estimate, no interval and no gate other than G0, the mass check and G5, and the smoke items are rescored in the full run like every other sampled item. The smoke record is appended to this note as addendum A2, committed under its own annotated tag before the full run is queued; it contains only the G0 result, the median yes/no mass per condition, each model's measured pace, the G5 result if applicable, the tier chosen and its projected cost.

**Pace statistic.** For each model, the pace is the total wall-clock scoring time of its smoke job divided by the number of sequences it scored: from the write time of its first record to that of its last, excluding model load and the first record (which absorbs warm-up). The pace is taken from the model's smoke records scored with the routine the full run will use: from its cached-routine records if a cached routine is offered and that model passes G5, and otherwise from its plain-pass records. The mean pace is used, not the median, because cost is additive and a median under-projects when a minority of long prompts dominates the time. Per-record paces are logged, and their median is reported beside the mean.

**Tier rule (fixed before the freeze; pace is not an outcome).** For each tier of the ladder fixed by M4, the projected full-run cost is the sum over its models of the model's sequence count times its smoke-measured pace, plus 0.25 h of loading per job. The projected study cost of the tier is: the GPU-hours already spent on the smoke, plus the projected full-run cost, plus a rescore reserve equal to the largest single-model projected cost in the tier, plus an overrun allowance of 25% of the projected full-run cost. The run uses the highest tier whose projected study cost is at most B. Once scoring starts, the tier never changes.

**Overrun rule (hard cap).** B is not used for selection only: the study stops at B. Within the chosen tier, every model's core conditions (1 to 11 and the competence set) are scored before any bracket condition, in separate jobs. If a job runs over 1.5 times its projection, it is stopped, its logs are inspected for an infrastructure fault without reading any score, and it is resumed from its per-item checkpoint; it is not re-planned. If the cumulative GPU-hours of the study reach B, no further job starts and running jobs are stopped. A model whose core conditions are not complete on every scored item is then "not assessable" in this study, because a partially scored model would break the game-stratified sample; its partial scores are not analysed. A model whose core conditions are complete but whose bracket conditions are not keeps its core readings, and its bracket readings are "not assessable". If a G2 rescore is needed and the remaining budget does not cover it, that model is "not assessable". The GPU-hours spent, the tier used and the measured paces are reported.

**If tier 1 exceeds B, or B or M4 is to change.** If the projected study cost of tier 1 exceeds B, nothing is queued and the design returns for a decision. Any change of B or M4 after addendum A1, including one made after the smoke, is a logged deviation: dated, with its reason, and recorded in a further addendum under its own annotated tag before any contrast between conditions is computed. Until then the smoke scores are not inspected beyond G0, the masses, the pace and G5. If M4 is changed to include Ministral-3-8B after the smoke, that model is smoked before the tier is chosen. (Revision 4: M4 is fixed in this note as excluded, not in A1; a change of it after the freeze is a logged deviation under this rule.)

**Execution.** One GPU type per model (L40S) for every item and condition. **Jobs per model:** exactly one core job (conditions 1 to 11 and the competence set, on every scored item) and, in a bracket tier, exactly one bracket job (conditions 12 to 14); there are no further shards. The tier rule therefore charges 0.25 h of loading once per model in a tier without brackets and twice per model in a bracket tier. A job interrupted by a wall-time limit or an infrastructure fault and resumed from its checkpoint remains the same job; each resumption's loading is charged to B and is covered by the overrun allowance. Within a job, items are scored game by game, and each job writes and resumes per item. **Queue order:** the core jobs are queued in the order Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B, then Ministral-3-8B if the chosen tier includes it, and each starts only after the previous one has finished; all bracket jobs follow all core jobs, in the same model order. This order is fixed here, not by any score, and decides which model a binding cap leaves "not assessable". GPU only: the project's measured CPU and Metal rates rule out 8B models in usable precision. Design, tests and analysis are CPU work.

---

## 8. Decision rules

**Zones.** Each primary estimand's 98.33% interval, per model and readout, is placed on zones of the share scale (the project's established zones):
- **reversed**: below −0.25;
- **about zero**: −0.25 to 0.25;
- **partial**: 0.25 to 0.75;
- **full**: 0.75 to 1.25;
- **above**: over 1.25.

**Readings.** Every primary estimand, model and readout gets exactly one of these readings:
- **Decided**: the interval lies inside one zone.
- **Two-zone**: the interval touches two adjacent zones. It is reported as that pair, for example "about zero or partial".
- **Not determined**: the interval touches three or more zones.
- **Share not readable**: the reference rule (G3) failed for that model and readout. Nats are reported.
- **Not assessable**: a gate scoped to that model or readout failed (G1, G1b, G2, or G4 for a yes/no contrast).

**Wording of "about zero".** The zones are relative to $G$, so "about zero" allows up to a quarter of the model's own effect: about ±1.5 nats for Qwen3-8B, ±0.4 for Llama-3.1-8B and ±0.2 for Qwen3.5-9B. A decided "about zero" is always written with that nats bound and the standardized effect, as "within ±0.25 of the reference effect (±… nats)". It is never written as "no difference".

**Readout robustness (per model and estimand).**
- **Readout-robust**: the two readouts' readings are both decided and in the same zone.
- **Readout-dependent**: both are decided in different zones, or one is decided and the other is a two-zone reading that does not contain its zone.
- **Robustness not determined**: any other combination of readings.
- **Robustness not assessable**: either readout is "not assessable" or "share not readable".

For every model except Qwen3-8B, a reading is stated as a claim only if it is readout-robust; otherwise both readings are listed with their label. For Qwen3-8B, the two-candidate reading is stated, with its robustness label beside it.

**Statements about several models.** A statement covering several models is allowed only when every named model has the same decided reading. Otherwise the per-model readings are listed.

**What each reading of the role residual (balanced) means for that model.**
- **About zero**: once both objects' existence is stated, which object the task names changes the score by no more than the bound. The objective adds no detectable effect beyond the statement of existence, within that bound.
- **Partial, full or above**: an objective-specific part remains when existence is stated for both objects, with its share and interval.
- **Reversed**: with both stated, naming X as the objective lowers the score relative to naming Y. The role effect has the opposite sign to the reference effect.
- **Two-zone or not determined**: measured, but not determined at the ±0.25 margin; the pair of zones (or "not determined") is reported.
- **Share not readable or not assessable**: as defined above, with the reason.

**Neutral split of the balanced pair and of $G$ (secondary, 95% intervals).**
- **Same direction**: both sides' differences from the corresponding neutral line exclude zero with the same sign. The contrast may then not be described as one line raising or lowering the score.
- **Opposite directions**: both exclude zero, with opposite signs.
- **Only one side moves**: exactly one side's difference excludes zero. The reading names that side.
- **Not determined**: neither side's difference excludes zero.

The same rule is applied against no task line. The stored data already give "same direction, both raise" for the split of $G$ in all three tier-1 models.

**Assertion share and listed-word share.** These are primary for Qwen3.5-9B and Ministral-3-8B and secondary for the other two models, with the same zones.
- **Full or above**: the sentence reproduces the reference effect's size on these items for that model.
- **Partial**: it reproduces a part, with its share.
- **About zero or reversed**: it does not reproduce the effect, within the bound.
- **Two-zone, not determined, share not readable, or not assessable**: as above.
- **If the uncontrolled share and the carrier-controlled share differ in zone**, both are reported, and the carrier-controlled one is the stated reading.

**Comparing the two sentences (descriptive, not a mechanism).** When both shares are decided, there are three possible patterns:
- Same zone: listing the name reproduces as much as asserting existence.
- Listed word in a lower zone: the assertion's content adds to the name.
- Listed word in a higher zone: listing reproduces more than asserting.

**Bracket pairs (bracket tiers only, descriptive).** If the single-assertion pair (12 against 4) and the balanced pair differ in zone, both are reported, and the balanced pair is the stated role residual. The single-assertion pair also changes whether Y is mentioned at all, so it does not isolate the role.

Nulls are kept and reported in the same detail as effects.

---

## 9. Status of every estimand and model: known, partly known, or new

**Definitions.** A stored reading is a reading of the **same estimand** if, for the same model and prompt format, it uses the same added sentences (the same templates about the same objects: X, Y or the control object), at the same position (appended to the task line), with the same contrast, in the same readout, on all 4,666 items. A stored reading is a **close variant** if it agrees with the estimand in model, format, sentences and position, but differs in one or more of: the population (a subset of the 4,666), the readout (the two-candidate reply, its first-token term, or the yes/no question), or the carrier control (with or without it). A different readout makes a close variant, not a new estimand, because an estimand's status is assigned per model, both readouts of it are reported together, and outside Qwen3-8B a claim needs both to agree (section 8). A stored reading that differs in the sentences (a different sentence, or sentences about a different set of objects), in their position, or in the format is **not** a close variant; it is a related construction, cited as context only.

The rule: a reading of the same estimand already stored on these items is a **re-measurement** (**known**). A re-measurement is reported with the stored value beside it and is never presented as confirmatory or as independent evidence. An estimand for which only a close variant is stored is **partly known** and is secondary. Only **new** estimands, with neither a reading nor a close variant stored, can be primary. The predicted reading from stored data is written here, before any score, where one exists.

**The balanced role residual is new for Qwen3-8B and Llama-3.1-8B.** The nearest stored reading is the natural-bridge study's (section 0, item 3). It is not a close variant, for two reasons that apply to both models: its prompts asserted only X, so the pair differed in whether Y was asserted as well as in the task line, and section 0 item 2 shows that mentioning Y moves the score by itself (−1.09 nats for Qwen3-8B); and its sentence was placed after the action, not on the task line. For Qwen3-8B the format also differs (plain text, not the thinking-off chat format). The bridge reading is therefore a related construction and does not make the balanced residual known or partly known.

| Estimand | Qwen3-8B | Llama-3.1-8B | Qwen3.5-9B | Ministral-3-8B (excluded in revision 4, not run; revision 3 record) |
|---|---|---|---|---|
| Reference effect, real minus swapped, both readouts | known on all items (serve2); bridge only | known on all items (serve2); bridge only | known on all items (serve2); bridge only | known on all items (serve2); bridge only |
| Neutral split of the reference effect | known on all items, both readouts: both lines raise | known: both lines raise | known (differences of stored two-candidate means, 1.37 and 0.50 nats above neutral): both raise | known (two-candidate means 2.08 and 0.89 nats above neutral): both raise |
| Role residual, balanced pair, and its neutral split | new; a related construction, not a close variant (only X asserted, after the action, plain text), gave about 0.14 of the first-token effect on 1,500 items | new; the same related construction (only X asserted, after the action), in the chat format, gave about 0.06 | new | new |
| Assertion share, two-candidate, uncontrolled | known on all items: 0.98 (full) | known on all items: 0.60 (partial) | new | new |
| Assertion share, net of carrier | partly known (450 subset, first token and yes/no) | partly known (450 subset, yes/no: 0.93 later, 0.90 step 0) | new | new |
| Listed-word share, net of carrier | partly known (450 subset, first token and yes/no) | partly known (450 subset, yes/no; implied 0.44 of the effect on the later stratum) | new | new |
| Any condition against no task line | new | new | new | new |
| Strata: step, verb | known for the uncontrolled assertion and both-named contrasts (two-candidate); new otherwise | same as Qwen3-8B | new | new |
| Stratum: history names X | new | new | new | new |
| Bracket: both-named contrast | known on all items: −0.16 (reversed or about zero) | known: 0.36 (partial) | new, descriptive | new, descriptive |

**Predictions written before the run.** These are stated now so that the reports can be compared with them.
- **Tier-1 models:** the reference effect is positive and both task lines lie above the neutral line.
- **Qwen3-8B and Llama-3.1-8B:** the uncontrolled assertion share is "full" and "partial" respectively.
- **Qwen3-8B and Llama-3.1-8B, balanced role residual:** "about zero" is the reading the bridge study's single-assertion variant points to, but that variant did not assert Y. The stored effect of adding Y to the real prompt, −1.09 nats for Qwen3-8B, shows that Y's mention alone moves the score, so the balanced reading is not implied by stored data.
- **Qwen3.5-9B:** no prediction. (Ministral-3-8B, which revision 3 also listed here, is excluded in revision 4 and not run.)

---

## 10. Limits known in advance

- **Position.** The sentences sit on the task line, so a model may read them as part of the task instruction. No position variant is included. Lexsem's position arms (before the history, after the action) showed that position can change the assertion's lift.
- **An assertion is evidence.** A statement that an object exists in the room is environmental content, hence evidence, even when it is redundant with the history. The assertion share does not separate priming by the name from use of that evidence. The listed-word share separates them only for the bare word.
- **False carrier statements.** The control object C is absent at reset, so the assertion about C is false (although the history cannot reveal it), while the assertion about X is true. The carrier control therefore also differs in truth value, not only in the object.
- **Mention counts in the balanced pair.** The balanced pair holds the asserted facts and the set of named objects constant, but the objective is named once more on its own side. A role residual near zero is compatible with an objective that acts only through the existence it implies.
- **Few-shot asymmetry in the no-task condition.** In that condition the few-shot examples keep their task lines while the query has none.
- **Model coverage.** Three models from two developers (Qwen twice, Meta once); size, family and recipe are confounded. With Ministral-3-8B excluded (revision 4), the study carries no evidence from a developer other than Qwen and Meta; the remaining models are those with larger, precisely measured stored goal effects. Nats are not comparable across models, which is why shares, standardized effects and probability shifts are given.
- **Fixed-string likelihoods.** The two-candidate score's agreement with written predictions was checked only for Qwen3. For other models, the claims rest on readout robustness.
- **Sampling.** The default plan scores one third of the population. Its estimates refer to the population through a game-stratified probability sample, and stratum readings are less precise.

---

## 11. Tests before the freeze (mock scores, CPU)

- **Builder equality.** For every sampled item, conditions 1 to 3 are built by the new builder, rendered with each model's pinned tokenizer and template arguments, and compared as token-id lists with the output of the wave B builder (`wf.sizes.arm_messages`, `wf.rq1v.arm_messages`) checked out at the wave B rescoring commit. They must be identical. For Qwen3-8B and Llama-3.1-8B, the token-id lists stored by the wave B rescoring check are compared as well. For Ministral-3-8B (if included), every prompt is also rendered with the template's date function fixed to two different dates, the two token-id lists must be identical, and no prompt may contain "The current date" or "Le Chat". The test checks that the builder's sample equals the frozen list (`EXP2_sample/NGC4666_items.txt`, SHA-256 `92cb496d…`) and records the sample size, the number of items in each assertion order (782 X first, 812 Y first by the draw script), the stratum counts, the control-object coverage and the lexsem overlap.
- **Prompt construction.** On a fixture of real items:
  - each condition differs from its base in exactly the task line (diff of message lists);
  - no-task deletes exactly one line and its preceding newline;
  - the examples are unchanged;
  - the article rule holds ("an apple");
  - the templates equal `rq1.mention_sentence` and lexsem's `use` sentence byte for byte;
  - in the balanced conditions, the same two assertions appear in the same order, and that order follows the stated hash rule;
  - the control object is deterministic and never in the room, history, action or examples;
  - the sample is deterministic and has the stated size.
- **Scorer.** On small random Llama and Qwen3 models in float32:
  - the cached routine equals plain forward passes;
  - the candidates' first tokens differ;
  - Yes and No are single tokens;
  - the environment fingerprint is written on every record.
- **Analysis on planted mock scores.** Item-level scores are generated with game clustering (ICC about 0.2) and item SDs taken from the stored runs: 5.0 nats for Qwen3-8B, 1.6 for Llama-3.1-8B, 0.83 for Qwen3.5-9B. The sample has the stated size. Required behaviour:
  - a planted assertion share of 1 and role share of 0 reads "full" and "about zero" in at least 95% of datasets;
  - a planted role share of 0.5 reads "partial" and never "about zero";
  - a planted role share of −0.5 reads "reversed";
  - a planted reference effect of 0 triggers the reference rule;
  - planted readouts that differ in zone read "readout-dependent";
  - a planted same-sign neutral split reads "same direction".

  The rate of each reading under each planted truth is recorded in the frozen note. The test also reports, for each primary estimand of each model (the balanced role residual for all models; the carrier-controlled assertion and listed-word shares for Qwen3.5-9B and Ministral-3-8B) and each readout, the expected 98.33% half-width of its game-clustered interval at the sample size of 1,594 items (and at 4,666 for the all-items tier), under the planted truths of 0 and 0.5 and the stored item SDs. These expected half-widths are written into the frozen note, because no stored data bear on the precision of the new primaries.
- **Gates.** Each gate must produce "not assessable" for exactly its stated scope, and never a reading, under an injected failure:
  - a missing item;
  - mixed fingerprints within a model, in a required field (section 4); a difference only in the CUDA driver version or the host name must not trigger the gate;
  - a model whose core conditions stop incomplete at the budget cap (section 7), and a model whose bracket conditions alone are incomplete;
  - a bridge endpoint outside its tolerance;
  - a per-item fault screen above 1%;
  - a yes/no mass collapse under one condition;
  - a yes/no competence failure;
  - a two-candidate AUC below 0.70.
- **Deliberate bugs.** Tests must catch each of these: swapped condition labels, a dropped game, a mis-signed contrast, and a balanced pair whose assertion order differs between its two sides.
- **Recompute.** An independent recompute script reproduces every primary estimate from the per-item file to floating-point precision.

---

## 12. Parameters fixed before the freeze

None of these values may depend on any score of this study.

1. **Fixed after the freeze, in addendum A1, before any smoke or score (section 7):** the GPU budget B in GPU-hours, covering the smoke of every candidate model, loading, the full run, one possible G2 rescore and the overrun allowance. B is a decision outside this design (owner's proposed ceiling 50 GPU-h, revision 4). A later change is a logged deviation recorded under its own tag before any contrast is computed. Revision 3 also left M4 (whether Ministral-3-8B is included) to A1; revision 4 fixes it in this note as excluded (section 7), so A1 holds B only.
2. **Fixed in the frozen note (revision 4: offered, subject to G5):** whether a shared-prefix cached routine is offered for G5, or plain passes only. It is offered; a model's full-run jobs use it only after a verified smoke pass (section 6 G5, clarification 27).
3. **Fixed in the frozen note (revision 4: confirmed):** confirmation of the ±0.25 zone width (the project's established width) and of the 98.33% decision level for every model. Both are confirmed.

Addenda after the freeze, each under its own annotated tag: A1 (B only since revision 4, before any smoke), A2 (the smoke record and the tier chosen, before the full run is queued; section 7), and any logged deviation.

Removed from revision 1, and candidates for a separate design: the non-goal description pair with its recognition gate, the paraphrase readout, and a plain-text Qwen3-8B arm.


---

## Implementation clarifications (2026-12-20)

The implementation (package `wf/research/ngc/`, tests `tests/test_ngc_*.py`, scripts `scripts/ngc_*.py`, jobs `pace/NGC4666_{smoke,core,bracket}.sbatch` with `pace/_ngc4666.sh`; runbook `EXP2_RUNBOOK.md` and report `EXP2_IMPLEMENTATION_REPORT.md` beside this note) needed the choices below where the text above does not settle a detail. None changes an estimand, gate, threshold, zone, decision level, sample or decision rule; each is the reading of the text that the code follows. Section 12 items 2 and 3 are not decided here: the freeze commit writes them into the code as constants (item 2 below), and the code handles every allowed value. Items 20 to 26 were revised or added after the independent code review of 2026-12-20 (findings M1 to M6, m1 to m9); they govern how jobs are queued, stopped, guarded and rescored and what is additionally reported, and they too change no estimand, gate, threshold, zone, decision level, sample or decision rule. Items 27 to 29 were added in revision 4 (2026-12-20) to implement the owner's pre-freeze decisions (revision record at the top of this note), and items 2 and 20 were revised for the same reason.

1. **Control-object length.** "Matched in length" (section 3) is counted in words, model-independently (`wf.lexsem.control_object` with its default word count), so one control object serves every model.
2. **Parameter file and frozen constants.** Addendum A1's JSON file holds only `study` = `NGC4666` and `B_gpu_hours` (since revision 4; the history follows at the end of this item). Section 12 items 2 and 3, which this note fixes at the freeze, are written in the same freeze commit into `wf/research/ngc/params.py` as `FROZEN_G5_CACHED_ROUTINE` (offered or plain_only), `FROZEN_ZONE_BOUNDS` (four increasing numbers) and `FROZEN_DECISION_LEVEL` (one number, the same for every model, as section 5 requires). While they are unset, every job and the analysis refuse to start, naming section 12 items 2 and 3; an A1 file that carries any of the three is refused, so no file written after the freeze can change them. Every job refuses to start without A1, and the full-run jobs also refuse without the A2 smoke record, whose tier must equal the tier rule's tier. (Revised after review finding M3: the first draft read items 2 and 3 from the A1 file and allowed one level per model.) (Revised in revision 4: A1's JSON file holds only `study` and `B_gpu_hours`. M4 is the frozen constant `FROZEN_M4` = excluded in `params.py`, and an A1 file that carries M4 is refused like the other three. The constants are `FROZEN_G5_CACHED_ROUTINE` = offered, `FROZEN_ZONE_BOUNDS` = (−0.25, 0.25, 0.75, 1.25) and `FROZEN_DECISION_LEVEL` = one minus 0.05/3, the 98.33% level.) (Revised 2026-12-20, review m5: the opening sentence previously read "holds only `study` = `NGC4666`, `B_gpu_hours` and `M4` (included or excluded)", the revision 3 wording.)
3. **Zone boundaries** (a measure-zero convention). With the ±0.25 zones: "about zero" is the closed interval from −0.25 to 0.25; "partial" is above 0.25 up to and including 0.75; "full" is above 0.75 up to and including 1.25; "reversed" is below −0.25; "above" is beyond 1.25. The same convention applies to any bounds in the parameter file. An interval spanning two adjacent zones reads "<zone> or <zone>"; one spanning more reads "not determined".
4. **Rescore reserve** in the tier rule = the largest single-model projected cost in the tier, including that model's loading (0.25 h per job).
5. **Bootstrap.** Seed `RNG_SEED` = 20260924 (the project's seed); games are resampled with one shared draw matrix per model and readout (numpy `default_rng(seed).integers(0, K, (B, K))` over games sorted by name), so every estimand of that model and readout uses the same resamples; ratios are recomputed in every resample.
6. **Smoke selection.** The 50 smoke items are allocated to the 10 cells of step (0 or later) by action type in proportion to the frozen sample by largest remainder, at least one per non-empty cell; within a cell items are taken in order of SHA-256 of `NGC4666-smoke|<id>`. The 20 successes are the first by SHA-256 of `NGC4666-smoke-succ|<id>`; the 20 G5 items are the first 20 of the 50 by SHA-256 of `NGC4666-g5|<id>`.
7. **Pace.** Per routine, with the item (the checkpoint unit) as the record: (write time of the last item minus that of the first item) divided by the number of sequences of all items after the first; every row carries its item's write time, sequence count and scoring seconds. The median per-item pace is reported beside the mean.
8. **Mock covariance structure** (tests and the precision figures below only; revised 2026-12-20 after review finding B1). The mock is calibrated to the stored per-item data. Each condition is generated as its parent condition plus one contrast, in a tree rooted at the neutral line (swapped = neutral + a contrast; real = swapped + G; each primary numerator is one contrast of the tree). Every contrast has the item SD (as a ratio to G's), the game share of variance (ICC) and the item-level and game-level correlations with G of its stored analog, estimated by one-way game ANOVA on stored scores that are not NGC4666 scores: the wave B G2 target runs (all four models, both readouts, frozen sample), run `rq1_score` (Qwen3-8B and Llama-3.1-8B, two-candidate, frozen sample: existence and both-named contrasts) and the lexsem study (450 other items in 121 games: carrier-controlled assertion and listed-word contrasts). The analogs are: role residual from the both-named contrast; carrier-controlled assertion from lexsem's carrier-controlled assertion; listed-word share from lexsem's carrier-controlled "use" contrast; the neutral-line contrasts from the model's own wave B swapped-against-neutral contrast. A model and readout without its own analog takes the least favourable stored analog for a primary (largest expected variance of the game totals of the numerator minus the criterion share times G) and the mean of the analogs otherwise; the rule was fixed in `EXP2_mock/calibrate_mock.py` before any rate was computed. Contrasts are conditionally independent given G (the stored data give each contrast's covariance with G, not with each other); components are Gaussian; game-level correlations are clipped at ±0.95. Before this revision the numerator's noise was independent of G's with the same SD, which the stored data contradict (numerator-G correlations 0.42 to 0.70, SD ratios 0.78 to 0.98), and which made the mock half-widths 3% to 102% wider than the stored ones (12% to 102% for the stored analogs of the primaries; `EXP2_mock/NGC4666_mock_validation.json`). The previous mock remains in the code for a `Truth` built without a structure.
9. **Neutral splits.** Split readings are computed for G against the neutral line, for the balanced pair against neutral plus both sentences, and for G against no task line (section 5's "the same rule is applied against no task line"); the balanced pair against no task line is reported in nats only. The reason is structural, not a choice: a split reading of the balanced pair needs a reference condition with both sentences and no task line, and no such condition exists (the conditions with both sentences carry the real, swapped or neutral line), so that split has no reference to be read against (review m5).
10. **G3** is applied to G on all scored items. Shares on the control-object subset carry G recomputed on their own items; control coverage is 100% on the frozen sample (1,594 of 1,594; record below) and on the whole population of settled failures (4,666 of 4,666, `builder.control_object` on the stored transitions, computed 2026-12-20 after review m6), so the two coincide at every tier, the all-items tiers included.
11. **G5** compares L of both readouts per score, cached against plain, and the mean paired difference per condition and readout.
12. **Missing rows and the budget.** Section 6 G0 ("(whole run). Failure stops the run." and "Every item by condition by readout is present exactly once") is applied as written: a missing or duplicated row without a budget stop fails G0 for the whole run. Section 7's overrun rule sets the scope when the budget stops a job: a core job stopped at the cap makes that model "not assessable" (its partial scores are not analysed); a bracket job stopped at the cap makes only that model's bracket readings "not assessable".
13. **Permutation p-values** (descriptive, game-level sign flips, 2,000 permutations) are reported for G, every primary numerator and both sides of each neutral split.
14. **Mock item SDs** (tests and the precision figures below only; revised 2026-12-20). Every model and readout uses the item SD of G in the stored G2 target runs on the frozen sample (one-way game ANOVA total, as in the calibration of clarification 8): two-candidate Qwen3-8B 5.925, Llama-3.1-8B 1.954, Qwen3.5-9B 0.843, Ministral-3-8B 1.760; yes/no 3.051, 1.936, 1.302, 1.527 nats. Section 11 gives 5.0, 1.6 and 0.83 for the first three two-candidate readouts; the stored sample does not reproduce 5.0 and 1.6 (nor does the stored population of 4,666 items: 6.001 and 1.942), so the mock follows the stored data. The game ICC of G is also the stored one (0.10 to 0.26), not section 11's "about 0.2". The planted G is the stored sample G (two-candidate: 6.076, 1.660, 0.878, 1.198; yes/no: 2.686, 2.175, 1.366, 1.145 nats, in the same model order).
15. **Mock competence successes** (tests only). The mock's two-candidate mean L for the competence successes was raised from 5 to 8 nats. With 5, the mock's own G1b AUC was 0.72, at the edge of the 0.70 gate, so clean mock runs failed G1b at random; that is a property of the mock, not of any rule. G1b, its threshold and its population are unchanged.
16. **Row identity.** Every score row carries the SHA-256 of the exact message list scored (`prompt_sha256`); G0 compares it with the builder's message list for that item, condition and readout, which is how swapped condition labels are caught.
17. **Scorer.** Model loading and prompt encoding are a port of the wave B scorer at the rescoring commit `de8312f` (model classes including image-text-to-text for Qwen3.5-9B and Ministral-3-8B, `mistral_format` off, strict loading with a loading check, `dtype` keyword under transformers 5), because the shared `wf/scoring/logodds.py` on this branch predates it. The plain routine is `wf.scoring.prefix.full_pass_score`; the cached routine is `PrefixScorer.score_group` over all sequences of one item.
18. **Ministral-3-8B's dated system prompt.** The two-date check (section 11) fixes the template's date by patching the `datetime` used by `transformers.utils.chat_template_utils`; the cluster check confirms the patch works on transformers 5.23 with a positive control (a probe template printing `strftime_now` must show each of the two dates), so identical renders cannot pass vacuously.
19. **A reference in section 2.** The "history names X" stratum uses `mentions_action_object` from `wf.interp.prompts` (imported inside `wf.lexsem.stratum`), not a function of `wf.lexsem` itself.
20. **Budget accounting inside a job.** The runner's hard stop sums, over every job log under the study's output root (smoke and rescore jobs included), each session's time from its start event to the later of its last logged event and its last written row. The start event carries the job script's start time (`NGC_T0`, set fresh at every job start, before the model is loaded), the job logs a `loaded` event when the model is loaded and a heartbeat event at the first item boundary after every 5 minutes, and every item writes rows. A session that dies after loading but before its first row is therefore counted up to its `loaded` event; what remains uncounted is at most the loading of a session that dies while loading and the item in progress when a session is killed (revised after review m1; the first draft counted from the start event to the last row only, so such a session counted 0). The proxy can therefore still be late by about one item or one load, which is why the ledger remains the record. That is the in-job proxy for B; the project's GPU ledger remains the record of GPU time charged to B, and the runbook checks the two agree before every submission. (Revised in revision 4: the log-based time above is now the lower bound and the fallback. The hard stop counts, per job of the study, the larger of the scheduler's account, sacct elapsed time times allocated GPUs, and this log-based time; see clarification 28.)
21. **One overrun stop per job** (section 7's overrun rule). A job whose time exceeds 1.5 times its projection stops once (status `overrun_stop`, exit 4) for the log inspection; when resumed it is not stopped for overrun again, because it is already above 1.5 times its projection and a second stop would only repeat the inspection. B remains a hard cap throughout (review m7).
22. **Job chain** (section 7's order and hard cap; review M1). Jobs run strictly one at a time, in the queue order of section 7: smokes in the candidate order, then the core jobs, then (bracket tiers) the bracket jobs in the same model order. Each job, at its end, calls the chain (`wf.research.ngc.chain`), which submits the next step: after a clean time stop (exit 5, a stop at the job's deadline, which leaves min(600 s, 10% of the wall time) before the wall time) it resubmits the same step, which resumes from its per-item checkpoint; after a budget stop (exit 3) it marks every remaining step "not run (budget)" and submits nothing; after a G0 failure, an overrun stop, a lock refusal or any other exit it submits nothing, and only a manual `chain start` continues (no automatic retry). Every job holds a lock file in the output root while it runs (refreshed every minute by a background thread from acquisition to release, model loading and G0 included, and again before every item; taken over only when its last refresh is older than 30 minutes, i.e. after its job was killed or frozen), and a second job of the study refuses to start (exit 6), so the budget check of a running job sees every other job's hours. Before every item a job checks that the lock is still its own; a job whose lock was taken over stops at once without writing a status (exit 6; review C1). `chain start` refuses while Slurm lists any NGC4666 job of the user (pending or running) or when the queue cannot be read, so a second chain cannot submit a second job. A bracket job is refused until every core job of the tier is finished (complete, budget-stopped or not run). A step is submitted only if the remaining budget covers its projected load time (0.25 h) plus one scoring unit (one item under all the job's conditions, at the model's smoke pace) plus the clean-stop margin, rounded up to whole minutes; a smoke step, whose pace is not yet known, needs the load time plus the margin. Otherwise that step and every later step of the phase are "not run (budget)", which section 7's scope rule treats as a stop at the cap.
23. **The G2 rescore** (section 6, G2 end point; review M2). After a fault fix under the re-tag rule, `chain start --phase rescore --model <m> --deviation <the logged deviation's tag or anchor>` writes the record `rescore_<m>.json` into the output root (model, deviation reference, projection, hours spent before) and queues `core_<m>_r1` and, in a bracket tier, `bracket_<m>_r1` under the same root, so their hours count against B. It is refused while any main step is unfinished, without a deviation reference, and for a second rescore of the same model. Before scoring, a rescore job whose projection exceeds the remaining budget is marked "not run (budget)", which makes the model not assessable. The analysis reads a model with a rescore record from its `_r1` jobs only (the first scoring stays on disk, unanalysed) and reports `rescored`; `--g2-only` computes the gates and G2 without any estimand, for the decision whether to rescore; the descriptive reproduction check is computed only for a model that passes G2.
24. **Job guard** (review M4). Every scoring job refuses to start unless its tag's name matches the study's pattern `research-paperA-EXP2-<label>` (A1, A2 and logged-deviation tags; review C5), the tag is annotated, HEAD is the tag's commit with no tracked change, and the A1 file (and for core and bracket jobs the A2 file) lies inside the checkout, is tracked at that tag and has its SHA-256 recorded in this note at that tag (in the addendum).
25. **Additional reported quantities** (section 4 "Also reported", sections 2, 5 and 9; review M6). Every yes/no contrast also reports the item share (share of items with a higher score under the first condition) with its interval from the shared game resamples; the strata include the pooled verb stratum "take against move, heat, cool and clean" beside the per-verb strata; the bracket single-assertion pair's neutral split carries permutation p-values like every other split (clarification 13), and each split reports each side's share of G.
26. **Smaller implementation points** (review m2, m4, m8). The smoke summary flags any condition whose median yes/no mass falls below G4's thresholds (report only; G4 itself is applied at the analysis). A2 missing a candidate model's pace (or, when the cached routine is offered, its G5 result) is refused with a message, not a key error. The tokenizer and template hash is taken from the pinned snapshot's files in every job that loads a model, and a job without the snapshot stops, so the hash cannot change its source between a model's jobs.
27. **G5 ordering** (section 6 G5, section 12 item 2; revision 4). `runner.verify_g5` decides the routine of every core, bracket and rescore job. It returns plain when the cached routine is not offered. Otherwise it recomputes G5 from the model's smoke rows on disk (`<out>/smoke_<model>/scores.jsonl`, with the gate code `gates.g5_cached`; no rows count as a failure) and refuses the job, with "G5 check refused", if the A2 smoke record's G5 result for that model differs from the recomputation in either direction: a record claiming a pass the rows do not show, and a record claiming a failure the rows pass, are both bookkeeping faults. It runs after the tag guard and before the job lock and model load, so a refused job leaves no job directory or log. When the record and the rows agree, the routine is cached on a pass and plain on a failure.
28. **Budget accounting and reconciliation** (section 7's B; revision 4; module `wf/research/ngc/budget.py`). The study's jobs are every Slurm job id in a runner start event under the output root and every id in a chain submission event; a scheduler row whose job name does not start with `ngc4666-` is never charged. With a scheduler row (`sacct -n -P -X -j <ids> -o JobID,JobName,ElapsedRaw,AllocTRES,State`; GPUs from the `gres/gpu` entry of AllocTRES), a job counts the larger of elapsed time times GPUs and its logged time (clarification 20). Without one (mode "fallback (sacct unavailable)"), a job counts its logged time plus 0.1 h (0.35 h since the confirming review, O1: the chain hook's sacct timeout tail of 0.25 h is added) if every session ended, at least its granted wall time if a session did not end, and its granted wall time if it left no log (the chain's requested minutes, else the job script's default wall time). With neither a sacct binary nor a Slurm job id (mode "logs (no scheduler)", e.g. the tests), the total is the logged time, as before revision 4. A running job excludes its own Slurm id and counts itself from its start time. Each job logs a "budget" event with the mode, and a budget-cap status carries it. `python -m wf.research.ngc.chain reconcile --out <out> [--ledger-hours H]` writes `<out>/budget_reconciliation.json`: per job the logged, sacct and counted hours and their source, the totals, the ledger command for the sacct total, and a flag when the ledger's recorded hours differ from the sacct total by more than 0.05 h. The chain writes it automatically, as a report that never changes a stop decision, at every budget stop and when a phase finishes. (Revised 2026-12-20 after the pre-freeze review, findings m1 to m3. Logs mode applies only when, in addition, no Slurm job id is known from sessions, chain submissions or refusal records; otherwise the mode is fallback. The call is `sacct -n -P -X -D -S 2026-12-01 -j <ids> -o JobID,JobName,ElapsedRaw,AllocTRES,State`: every instance of a requeued job is listed and their elapsed times are summed (GPUs: the largest), and the fixed start date keeps older records of a reused id out. A running job no longer drops its own id: it counts that id's finished instances and earlier logged sessions only, and never wall time for itself, and counts its current session from its start time. A job with no session but a refusal record is charged as clarification 30 says. The ledger command is an increment, not the sacct total (clarification 31). The A2 smoke record must carry `smoke_budget_mode` = `sacct`; any other value is refused.)
29. **Ministral-3-8B's exclusion in code** (revision 4). `params.FROZEN_M4` = excluded selects the three-core-model ladder; no tier of it contains Ministral-3-8B, and an A1 file carrying M4 is refused. `tests/test_ngc_analysis.py` asserts the exact shortfall list read from the recorded rates file (the seven rates in the revision record, SHA-256 `df9aec43…`) together with `FROZEN_M4` = excluded, and separately that the three core models meet every required rate. The Ministral-3-8B code paths (date check, G2 target) remain and are unused.
30. **Budget checks when sacct is unavailable, refusal records and "not run (access)"** (section 7's B and the separation of gate failure, budget exhaustion, indeterminate and equivalence; pre-freeze review Major 1; 2026-12-20). (a) The accounting calls sacct up to three times, waiting 30 s and then 60 s, before it falls back; a missing sacct binary is not retried; the number of attempts is recorded. (b) A budget stop decided on fallback counts is not budget exhaustion. At job start, at the rescore projection and inside the scoring loop (there after a fresh accounting with retries: if sacct now answers, the job continues or stops at the cap on sacct counts), the runner then writes the non-terminal status `budget_unverified` ("budget check pending (sacct unavailable)") and exits with code 7. The chain stops without marking any step, and `chain start` resumes once sacct answers; the chain does the same when its own minimum-budget check for the next step fails on fallback counts. Budget markers ("budget cap reached", "not run (budget)") are written only on sacct counts, or in logs mode without a scheduler. A step that was `budget_unverified` and is later confirmed at the cap is marked `budget_cap` if it holds rows (partial rows), and `not_run_budget` if it holds none (confirming review O2). The smoke summary refuses to run while any smoke step is `budget_unverified` or has no status; it reports `g0_pass` false only for a G0 failure, and null, with the reason per model in `smoke_stops`, when a smoke step was stopped for budget (sacct-confirmed) or access; an A2 with a null `g0_pass` is refused with that reason, never as a G0 failure (confirming review F1). Nothing is scored while a check is pending, so B stays a hard cap. The analysis refuses to start while any core or bracket status is `budget_unverified`, naming the model ("budget check pending: not a gate failure"). (c) A job that ends before scoring (refused by the job checks, by G5, by the lock, by the job script's guard, parameter, environment or model-cache checks, or by a budget check at its start) appends a refusal record (time, Slurm job id, the job's start time, step, stage, reason) to `<out>/job_refusals.jsonl`; records are written only inside Slurm. In fallback mode such a job is charged its time to refusal plus 0.35 h (0.1 h before the confirming review, O1) instead of its granted wall time (the granted wall time when its start time is missing); in sacct mode its scheduler row counts as before. (d) Status "not run (access)", as in EXP1's clarification 23: `python -m wf.research.ngc.chain mark-not-run --phase <phase> --reason access --detail '<JSON object with "limit" and "date">'` marks every non-terminal step of the phase (`budget_unverified` included) `not_run_access`. `--model` is accepted only with `--phase rescore`, so that a full phase is never filtered by model by mistake. The command refuses while a job holds the study lock, never overwrites a terminal status, and is logged in the chain log with its detail. The analysis reports such a model "not assessable: core conditions not run (access) (clarification 30)" (bracket likewise); partial scores are kept and not read. Gate failure, budget exhaustion confirmed by sacct, a pending budget check, an access stop, indeterminate and equivalence stay distinct. Exit codes of a job: 0 complete, 2 G0 failed or refused by the job script's checks, 3 budget, 4 overrun, 5 clean time stop, 6 lock, 7 budget check pending; a refusal by the runner's job checks or by G5 ends the job with its message and a nonzero code (the chain stops).
31. **Ledger increments** (section 7's reconciliation; pre-freeze review Major 2; 2026-12-20). The project ledger's `actual` command adds its hours to the study's total, so the reconciliation issues increments, never the cumulative total. Every issued command is appended to `<out>/budget_ledger_issued.jsonl` (time, hours rounded to 3 decimals, per-job increments, the command, the ledger hours given and the basis before it); the basis is the sum of issued hours, and per job the sum of its increments. `python -m wf.research.ngc.chain reconcile --out <out> --ledger-hours H` computes, per job, the sacct hours minus the job's basis and the total increment, and prints `python ledger/ledger.py actual NGC4666 <increment> --jobs <ids with an increment> --note "sacct increment <n>"` only when H is given, the mode is sacct, H differs from the basis by at most 0.05 h, and the increment is at least 0.001 h. Otherwise no command is printed, and the record states the pending hours and the reason. The chain's automatic records never print a command. A printed command that was never run then shows as ledger hours below the basis, and hand-entered per-job lines as ledger hours above it; both raise the flag and stop further commands until resolved, so no hour is counted twice. The runbook names one recording path: after each phase end, budget stop and study end, run `reconcile` with the ledger's current NGC4666 actual hours and run the printed command once.
### Builder-equality record (section 11)

Message level, run on CPU against a checkout of `de8312f`: the 10,148 message lists (1,594 items × 6 prompts for conditions 1 to 3 and both readouts, plus 292 successes × 2) are identical; a one-character perturbation is caught. The builder's sample equals the frozen list (SHA-256 `92cb496d…`). Record: 1,594 items in 125 games; X first 782, Y first 812; step 0: 165 items, later steps 1,429 (history names X: 108; does not: 1,321); action types take 831, move 452, clean 145, cool 96, heat 70; control-object coverage 1,594 of 1,594; overlap with lexsem's 450-item sample 142. Token level (each model's pinned tokenizer), the stored token-id comparison for Qwen3-8B and Llama-3.1-8B and Ministral-3-8B's two-date render are cluster checks that must pass before the freeze tag (runbook).

Cluster checks, 2026-12-22 (serve2 stack: torch 2.14.1+cu126, transformers 5.23.0; wave B checkout at `de8312f`; each model's pinned tokenizer from the hub cache; outputs in `EXP2_cluster_checks/` with `SHA256SUMS`; every run exit 0, `pass: true`, sample equals the frozen list):
- Qwen3.5-9B: token-level builder equality, 13,922 token-id lists compared, 0 different (no stored serve2 digests exist for this model).
- Qwen3-8B: token-level builder equality, 13,922 compared, 0 different; stored serve2 token-id comparison, 13,922 compared, 0 different.
- Llama-3.1-8B: token-level builder equality, 13,922 compared, 0 different; stored serve2 token-id comparison, 13,922 compared, 0 different.
- Ministral-3-8B: excluded since revision 4; the optional check was not run.
- sacct `AllocTRES` on this cluster spells GPUs as both `gres/gpu:<type>=N` and `gres/gpu=N` in one field; `budget.GPU_RE` with its maximum counts one GPU (tested case). Partition routing of the smoke script confirmed with `sbatch --test-only` (L40S, coc-gpu).

The Qwen3-8B and Llama-3.1-8B output files are byte-identical because the summary records counts and pass flags only, not the model tag; each run loaded its own model's tokenizer and stored digests.

### Mock-score reading rates (2026-12-20, calibrated mock): met in the three core models, not in Ministral-3-8B

**What was done.** For each model and each planted truth of section 11, 200 mock datasets were generated with the frozen sample's real game sizes (1,594 items in 125 games) and analysed by the study's code with the ±0.25 zones, the 98.33% level and 2,000 game resamples (`scripts/ngc_mock_rates.py`, output `EXP2_mock/NGC4666_mock_rates.json`). The mock is the calibrated one of clarification 8: G has the stored item SD and game ICC of each model and readout (clarification 14), and each numerator has the SD ratio, game ICC and item- and game-level correlations with G of its stored analog (`EXP2_mock/NGC4666_mock_calibration.json`, SHA-256 `680c3fe81cfd12323b334b489303f83378cdcd5425e80bee2ea1c050fdc591e7`, written by `EXP2_mock/calibrate_mock.py`). A first run on 20 December used a mock whose numerators were independent of G (the earlier clarification 8, ICC 0.2 throughout, section 11's item SDs); its output is kept as `EXP2_mock/NGC4666_mock_rates_v1_independent.json` and its rates are shown beside the new ones. A review (finding B1) pointed out that the stored data contradict that independence. Nothing else changed between the two runs: not the zones, the level, the thresholds, the estimands, the planted truths or the readings code.

**Validation against stored data.** Before any rate was computed with the calibrated mock, it was checked on every stored share it can reproduce (`EXP2_mock/validate_mock.py`, output `EXP2_mock/NGC4666_mock_validation.json`; test `tests/test_ngc_mock_calibration.py`). For each stored share the mock was planted at the stored G and the stored share, with the structure estimated from that source alone and that source's game sizes; 30 datasets were drawn and the 98.33% game-clustered half-width of the share computed with the study's own share routine. The tolerance was fixed after seeing the spread of the 30 datasets and before the rates: the mean mock half-width within 15% of the stored one, and the stored one inside the mock's 5th to 95th percentile range. This validation uses the same stored data as the calibration (each share is simulated from structure estimated on its own source), so it tests the generator, its Gaussian components, the clipping and the conditional independence given G, and not the transfer from analogs on which the rates rest: the both-named contrast standing in for the balanced role pair, lexsem's 450 other items standing in for the frozen sample, and the borrowed structure of Qwen3.5-9B, Ministral-3-8B and every yes/no role residual (see "Limits of the calibration" below). The table gives each stored share, its stored half-width, the calibrated mock's and the independent mock's.

| Stored source | Model | Readout | Stored share | Stored half-width | Calibrated mock: mean (5th to 95th percentile) | Ratio to stored | Independent mock (v1): mean | Ratio to stored |
|---|---|---|---|---|---|---|---|---|
| lexsem (450 items, 121 games): carrier-controlled assertion | Llama-3.1-8B | yes/no | 0.915 | 0.090 | 0.090 (0.079 to 0.099) | 1.00 | 0.168 | 1.87 |
| lexsem (450 items, 121 games): carrier-controlled listed word | Llama-3.1-8B | yes/no | 0.379 | 0.067 | 0.065 (0.057 to 0.072) | 0.97 | 0.135 | 2.02 |
| lexsem (450 items, 121 games): uncontrolled assertion (carrier + controlled) | Llama-3.1-8B | yes/no | 0.937 | 0.081 | 0.094 (0.084 to 0.106) | 1.16 | 0.118 | 1.46 |
| lexsem (450 items, 121 games): carrier-controlled assertion | Qwen3-8B | two-candidate | 0.911 | 0.072 | 0.075 (0.067 to 0.083) | 1.05 | 0.144 | 2.02 |
| lexsem (450 items, 121 games): carrier-controlled listed word | Qwen3-8B | two-candidate | 0.717 | 0.069 | 0.069 (0.061 to 0.077) | 1.01 | 0.135 | 1.96 |
| lexsem (450 items, 121 games): uncontrolled assertion (carrier + controlled) | Qwen3-8B | two-candidate | 0.792 | 0.073 | 0.082 (0.073 to 0.090) | 1.12 | 0.097 | 1.32 |
| lexsem (450 items, 121 games): carrier-controlled assertion | Qwen3-8B | yes/no | 0.877 | 0.097 | 0.099 (0.090 to 0.109) | 1.02 | 0.174 | 1.80 |
| lexsem (450 items, 121 games): carrier-controlled listed word | Qwen3-8B | yes/no | 0.871 | 0.097 | 0.093 (0.082 to 0.107) | 0.96 | 0.179 | 1.84 |
| lexsem (450 items, 121 games): uncontrolled assertion (carrier + controlled) | Qwen3-8B | yes/no | 0.887 | 0.103 | 0.094 (0.083 to 0.107) | 0.91 | 0.122 | 1.19 |
| rq1_score (1,594 items): existence (swapped + sentence about X) | Llama-3.1-8B | two-candidate | 0.625 | 0.091 | 0.089 (0.077 to 0.104) | 0.98 | 0.126 | 1.39 |
| rq1_score (1,594 items): both-named (analog of the role residual) | Llama-3.1-8B | two-candidate | 0.348 | 0.094 | 0.092 (0.080 to 0.107) | 0.98 | 0.153 | 1.63 |
| rq1_score (1,594 items): existence (swapped + sentence about X) | Qwen3-8B | two-candidate | 0.979 | 0.101 | 0.110 (0.093 to 0.135) | 1.09 | 0.118 | 1.17 |
| rq1_score (1,594 items): both-named (analog of the role residual) | Qwen3-8B | two-candidate | -0.155 | 0.108 | 0.117 (0.100 to 0.133) | 1.08 | 0.121 | 1.12 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Llama-3.1-8B | two-candidate | 0.721 | 0.174 | 0.172 (0.148 to 0.208) | 0.99 | 0.214 | 1.23 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Llama-3.1-8B | yes/no | 0.116 | 0.079 | 0.085 (0.075 to 0.101) | 1.07 | 0.112 | 1.42 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Ministral-3-8B | two-candidate | 0.757 | 0.268 | 0.274 (0.218 to 0.361) | 1.02 | 0.277 | 1.03 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Ministral-3-8B | yes/no | 0.189 | 0.164 | 0.177 (0.149 to 0.217) | 1.08 | 0.179 | 1.09 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Qwen3-8B | two-candidate | 0.410 | 0.094 | 0.104 (0.089 to 0.127) | 1.11 | 0.146 | 1.56 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Qwen3-8B | yes/no | -0.104 | 0.083 | 0.090 (0.078 to 0.106) | 1.08 | 0.130 | 1.57 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Qwen3.5-9B | two-candidate | 0.566 | 0.113 | 0.118 (0.099 to 0.145) | 1.04 | 0.157 | 1.39 |
| wave B G2 target (1,594 items): swapped vs neutral (real vs neutral: same width) | Qwen3.5-9B | yes/no | 0.157 | 0.094 | 0.097 (0.085 to 0.114) | 1.03 | 0.123 | 1.32 |

28 of the 29 validated shares meet the tolerance (wave B's real-against-neutral shares have the same width as the swapped-against-neutral ones and are not repeated in the table). The calibrated mock is 9% narrower to 16% wider than the stored data (mean ratio 1.04), so it errs slightly on the wide side. The one miss is the uncontrolled assertion share of Llama-3.1-8B yes/no in lexsem (16% wider than stored, the stored value below the mock's 5th percentile). That share is the sum of the carrier contrast and the carrier-controlled contrast, which the mock draws conditionally independent given G, so the miss suggests these two contrasts are negatively related in the stored data. It is not a primary, and the error is on the conservative side; the test accepts this share on the wide side only, by at most 25%, and names it. That exemption was written after the validation had run and shown the miss (and before any rate was computed with the calibrated mock); unlike the ±15% tolerance, it was not fixed in advance. The independent mock was wider than the stored data for every share, by 3% to 102% (12% to 102% for the stored analogs of the primaries). That is finding B1's direction.

**Rates.** One row per model, readout and planted truth. "Rate" is the share of the 200 datasets giving the required reading; the last column lists every other reading that occurred under the calibrated mock. The 95% requirement is written explicitly for the first two truths (assertion share 1 reads "full", role share 0 reads "about zero"); for role share 0.5 the requirement is "partial" and never "about zero".

| Planted truth | Model | Readout | Required reading | Rate, independent mock (v1) | Rate, calibrated mock | Other readings, calibrated (rate) |
|---|---|---|---|---|---|---|
| assertion share 1 | Qwen3.5-9B | two-candidate | full | 81.0% | 100.0% | none |
| assertion share 1 | Qwen3.5-9B | yes/no | full | 76.5% | 100.0% | none |
| assertion share 1 | Qwen3-8B | two-candidate | full | 91.5% | 100.0% | none |
| assertion share 1 | Qwen3-8B | yes/no | full | 54.0% | 100.0% | none |
| assertion share 1 | Llama-3.1-8B | two-candidate | full | 79.0% | 99.0% | partial or full 1.0% |
| assertion share 1 | Llama-3.1-8B | yes/no | full | 86.0% | 100.0% | none |
| assertion share 1 | Ministral-3-8B | two-candidate | full | 12.0% | 90.0% | full or above 8.0%; partial or full 2.0% |
| assertion share 1 | Ministral-3-8B | yes/no | full | 22.5% | 94.0% | full or above 6.0% |
| role share 0 | Qwen3.5-9B | two-candidate | about zero | 99.5% | 99.0% | about zero or partial 0.5%; reversed or about zero 0.5% |
| role share 0 | Qwen3.5-9B | yes/no | about zero | 100.0% | 99.5% | reversed or about zero 0.5% |
| role share 0 | Qwen3-8B | two-candidate | about zero | 100.0% | 99.0% | about zero or partial 0.5%; reversed or about zero 0.5% |
| role share 0 | Qwen3-8B | yes/no | about zero | 95.0% | 97.0% | reversed or about zero 2.5%; about zero or partial 0.5% |
| role share 0 | Llama-3.1-8B | two-candidate | about zero | 98.5% | 100.0% | none |
| role share 0 | Llama-3.1-8B | yes/no | about zero | 100.0% | 100.0% | none |
| role share 0 | Ministral-3-8B | two-candidate | about zero | 65.0% | 76.5% | reversed or about zero 17.0%; about zero or partial 6.5% |
| role share 0 | Ministral-3-8B | yes/no | about zero | 79.0% | 84.0% | reversed or about zero 13.0%; about zero or partial 3.0% |
| role share 0.5 | Qwen3.5-9B | two-candidate | partial | 96.5% | 98.5% | partial or full 1.0%; about zero or partial 0.5% ("about zero" 0.0%) |
| role share 0.5 | Qwen3.5-9B | yes/no | partial | 96.5% | 100.0% | none ("about zero" 0.0%) |
| role share 0.5 | Qwen3-8B | two-candidate | partial | 99.0% | 98.5% | partial or full 1.0%; about zero or partial 0.5% ("about zero" 0.0%) |
| role share 0.5 | Qwen3-8B | yes/no | partial | 82.5% | 97.5% | partial or full 2.0%; about zero or partial 0.5% ("about zero" 0.0%) |
| role share 0.5 | Llama-3.1-8B | two-candidate | partial | 96.0% | 99.5% | partial or full 0.5% ("about zero" 0.0%) |
| role share 0.5 | Llama-3.1-8B | yes/no | partial | 98.5% | 100.0% | none ("about zero" 0.0%) |
| role share 0.5 | Ministral-3-8B | two-candidate | partial | 43.5% | 73.5% | partial or full 18.5%; about zero or partial 8.0% ("about zero" 0.0%) |
| role share 0.5 | Ministral-3-8B | yes/no | partial | 67.0% | 80.5% | partial or full 12.5%; about zero or partial 7.0% ("about zero" 0.0%) |
| role share -0.5 | Qwen3.5-9B | two-candidate | reversed | 99.5% | 100.0% | none |
| role share -0.5 | Qwen3.5-9B | yes/no | reversed | 100.0% | 100.0% | none |
| role share -0.5 | Qwen3-8B | two-candidate | reversed | 99.5% | 100.0% | none |
| role share -0.5 | Qwen3-8B | yes/no | reversed | 96.5% | 98.5% | reversed or about zero 1.5% |
| role share -0.5 | Llama-3.1-8B | two-candidate | reversed | 99.5% | 100.0% | none |
| role share -0.5 | Llama-3.1-8B | yes/no | reversed | 100.0% | 100.0% | none |
| role share -0.5 | Ministral-3-8B | two-candidate | reversed | 82.0% | 84.5% | reversed or about zero 15.5% |
| role share -0.5 | Ministral-3-8B | yes/no | reversed | 88.0% | 90.0% | reversed or about zero 10.0% |
| reference effect G = 0 | Qwen3.5-9B | two-candidate | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Qwen3.5-9B | yes/no | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Qwen3-8B | two-candidate | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Qwen3-8B | yes/no | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Llama-3.1-8B | two-candidate | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Llama-3.1-8B | yes/no | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Ministral-3-8B | two-candidate | share not readable | 100.0% | 100.0% | none |
| reference effect G = 0 | Ministral-3-8B | yes/no | share not readable | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Qwen3.5-9B | two-candidate | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Qwen3.5-9B | yes/no | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Qwen3-8B | two-candidate | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Qwen3-8B | yes/no | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Llama-3.1-8B | two-candidate | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Llama-3.1-8B | yes/no | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Ministral-3-8B | two-candidate | same direction | 100.0% | 100.0% | none |
| same-sign neutral split (G vs neutral) | Ministral-3-8B | yes/no | same direction | 100.0% | 100.0% | none |
| role share 0 on two-candidate, 1 on yes/no | Qwen3.5-9B | both | readout-dependent | 100.0% | 100.0% | none |
| role share 0 on two-candidate, 1 on yes/no | Qwen3-8B | both | readout-dependent | 100.0% | 100.0% | none |
| role share 0 on two-candidate, 1 on yes/no | Llama-3.1-8B | both | readout-dependent | 100.0% | 100.0% | none |
| role share 0 on two-candidate, 1 on yes/no | Ministral-3-8B | both | readout-dependent | 74.0% | 87.5% | robustness not determined 12.5% |

In words: under the calibrated mock, every requirement with a 95% threshold is met in Qwen3-8B, Llama-3.1-8B and Qwen3.5-9B, in both readouts. The closest cell is Qwen3-8B yes/no at role share 0 ("about zero" 97.0%); with 200 datasets a rate of 97.0% has a Monte Carlo standard error of about 1.2 points, so that cell is met with modest room. "Full" at assertion share 1, which the independent mock read in only 54% to 91.5% of datasets in these models, is now read in 99% to 100%. Ministral-3-8B still misses four requirements: "full" at assertion share 1 (two-candidate 90.0%, yes/no 94.0%), "about zero" at role share 0 (76.5%, 84.0%), "reversed" at role share −0.5 (84.5%, 90.0%) and "readout-dependent" (87.5%). Its misses are two-zone readings (for example "reversed or about zero") and 12.5% "robustness not determined"; no dataset read a single wrong zone. The reference rule (G = 0 gives "share not readable"), the same-direction split and "never about zero" at role share 0.5 hold in every model and readout. "Partial" at role share 0.5, which has no rate threshold, is read in 97.5% to 100% of datasets in the three core models and 73.5% and 80.5% in Ministral-3-8B. The test `test_stored_rates_meet_the_design` now checks the three core models and is a strict expected failure for Ministral-3-8B, with these shortfalls named.

**Expected 98.33% half-widths** (share scale, mean over 100 datasets per cell, calibrated mock) at the sample of 1,594 items and at all 4,666 items, under planted shares of 0 and 0.5; the last column is the independent mock's half-width at 1,594 items and a planted 0:

| Model | Readout | Estimand | 1,594 items, planted 0 | 1,594 items, planted 0.5 | 4,666 items, planted 0 | 4,666 items, planted 0.5 | Narrowing at 4,666 (planted 0) | v1 (independent) 1,594 items, planted 0 |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | two-candidate | carrier-controlled assertion share | 0.121 | 0.089 | 0.115 | 0.085 | 4.7% | 0.114 |
| Qwen3.5-9B | two-candidate | balanced role residual | 0.105 | 0.107 | 0.099 | 0.101 | 5.5% | 0.113 |
| Qwen3.5-9B | two-candidate | carrier-controlled listed-word share | 0.080 | 0.068 | 0.073 | 0.064 | 8.6% | 0.113 |
| Qwen3.5-9B | yes/no | carrier-controlled assertion share | 0.119 | 0.089 | 0.115 | 0.087 | 2.9% | 0.115 |
| Qwen3.5-9B | yes/no | balanced role residual | 0.106 | 0.105 | 0.099 | 0.099 | 6.5% | 0.117 |
| Qwen3.5-9B | yes/no | carrier-controlled listed-word share | 0.080 | 0.067 | 0.072 | 0.062 | 9.1% | 0.115 |
| Qwen3-8B | two-candidate | balanced role residual | 0.107 | 0.110 | 0.101 | 0.105 | 5.5% | 0.098 |
| Qwen3-8B | yes/no | balanced role residual | 0.127 | 0.123 | 0.119 | 0.117 | 6.6% | 0.140 |
| Llama-3.1-8B | two-candidate | balanced role residual | 0.103 | 0.090 | 0.096 | 0.083 | 7.3% | 0.116 |
| Llama-3.1-8B | yes/no | balanced role residual | 0.099 | 0.098 | 0.093 | 0.094 | 6.5% | 0.109 |
| Ministral-3-8B | two-candidate | carrier-controlled assertion share | 0.190 | 0.137 | 0.181 | 0.132 | 5.0% | 0.179 |
| Ministral-3-8B | two-candidate | balanced role residual | 0.164 | 0.167 | 0.154 | 0.158 | 6.0% | 0.178 |
| Ministral-3-8B | two-candidate | carrier-controlled listed-word share | 0.126 | 0.107 | 0.114 | 0.100 | 9.0% | 0.178 |
| Ministral-3-8B | yes/no | carrier-controlled assertion share | 0.170 | 0.121 | 0.166 | 0.118 | 2.8% | 0.163 |
| Ministral-3-8B | yes/no | balanced role residual | 0.152 | 0.153 | 0.141 | 0.146 | 7.0% | 0.165 |
| Ministral-3-8B | yes/no | carrier-controlled listed-word share | 0.114 | 0.100 | 0.104 | 0.092 | 9.4% | 0.164 |

**Reason.** A share is a ratio of two mean differences, the numerator $N$ and G. Write $\sigma_N$ and $\sigma_G$ for their item SDs, $\rho$ for their correlation and $r$ for the share. The delta method gives approximately

$$\operatorname{var}(\hat r) \approx \frac{\sigma_N^2 - 2 r \rho \sigma_N \sigma_G + r^2 \sigma_G^2}{G^2 \, n_{\text{eff}}},$$

where the effective sample size $n_{\text{eff}}$ is limited by the 125 games, since items within a game are correlated. The independent mock set $\rho = 0$ and $\sigma_N = \sigma_G$, so its interval at a share of 1 was about $\sqrt{2} \approx 1.41$ times the interval at a share of 0. In the stored analogs of the primaries $\rho$ is about 0.2 to 0.9 (item level 0.4 to 0.7, game level 0.2 to 0.9) and $\sigma_N$ is 0.6 to 1.0 times $\sigma_G$. At a share of 1 the numerator then largely moves with G, the middle term cancels much of the others, and the interval narrows instead of widening: the carrier-controlled assertion share's half-width falls from about 0.12 at a planted 0 to about 0.09 at 0.5 in Qwen3.5-9B. At a share of 0 the correlation does not enter, and the role residual's half-width depends mainly on its SD ratio (0.78 to 0.85 in its analogs, against 1.0 before). Scoring all 4,666 items instead of the 1,594-item sample narrows the intervals by only 3 to 9%. Ministral-3-8B remains the least precise because its stored G (1.20 and 1.15 nats) is small relative to its item SD (1.76 and 1.53): its role residual's half-width at a share of 0 is 0.15 to 0.16, so an interval centred at 0 often crosses the edge of the "about zero" zone at ±0.25.

**Limits of the calibration.** The mock now matches the stored data where they can be compared, but it rests on these assumptions. (1) No stored contrast is the balanced role pair itself; its analog is the both-named contrast (real line with a sentence about Y against swapped line with a sentence about X), chosen because its share (−0.16 for Qwen3-8B, 0.35 for Llama-3.1-8B) is near the planted 0 to 0.5. The contrasts structurally closest to the balanced pair correlate more with G (about 0.9) but have shares near 0.9 and SD ratios of 0.87 to 1.03. At a planted share of 0 the role rates depend mainly on the analog's SD ratio (0.78 to 0.85 for both-named), so an analog with a larger SD ratio would give somewhat lower role rates. (2) Qwen3.5-9B and Ministral-3-8B have no stored analog of any primary, and no model has its own for the yes/no role residual. Their primaries take the least favourable stored analog of another model. Ministral-3-8B's rates therefore rest on borrowed structure. (3) The carrier-controlled analogs come from lexsem's 450 items in 121 games, not from the frozen sample, and from Qwen3-8B and Llama-3.1-8B only. (4) Contrasts are conditionally independent given G, all components are Gaussian, and game-level correlations are clipped at ±0.95. The one validation miss (above) is consistent with (4) and errs on the conservative side.

**Owner decision before the freeze (decided 2026-12-20: excluded).** The owner excluded Ministral-3-8B from the run on precision grounds, before any score (revision 4; revision record at the top of this note). The text below is kept as it was presented for that decision. Recording the rates changes no rule. Under the calibrated mock the section 11 requirements are met in the three core models, so their shortfall no longer bears on the freeze. What remains is Ministral-3-8B, whose four required rates fall short. Whether and how to act on that is an owner decision, taken before the freeze tag. For information only, not a decision: section 11's quoted item SDs and ICC were replaced by the stored values (revision record, 2026-12-20, at the top of this note), and under section 11's literal values the core-model result is the same. The options, with their consequences:
- **Accept Ministral-3-8B's rates as a precision fact.** Every rule stays as written. The report then states that, for this model, a true role share of 0 is read "about zero" in about 77% to 84% of datasets and otherwise as a two-zone reading.
- **Demote Ministral-3-8B's primaries (or the model) to secondary.** This removes the least precise primaries and loses the new-developer evidence that motivated including it (section 7).
- **Section 12 item 3 (zones and level).** Wider zones or a lower decision level would raise Ministral-3-8B's rates. Either changes a decision rule of this note for every model, is a logged revision, and makes this study's zones differ from the project's established ±0.25 width. Nothing in the three core models now calls for it.
- **A design that adds games.** Precision is limited by the 125 games, so only new games would narrow the intervals materially. That is a different design, not a parameter of this one.

---

## Addendum A1 (DRAFT, not tagged): B = 50 GPU-h, proposed; allocation not verified

This is a draft for information. It is not addendum A1: A1 is committed after the freeze under its own annotated tag, and no A1 parameter file is committed with this draft. The owner proposed a ceiling of 50 GPU-hours. Whether that much GPU allocation remains has not been verified, and must be before A1 is tagged.

What B = 50 would buy follows from section 7's tier rule on the "M4 excluded" ladder. The smoke costs three models times (2,160 sequences at the measured pace plus 0.25 h of loading). The projected study cost of a tier adds the smoke, the full-run cost, a rescore reserve equal to the largest single-model cost and a 25% overrun allowance. The chosen tier is the largest whose projected study cost is within B. At four illustrative paces in seconds per sequence, the same for every model (the measured paces are unknown until the smoke; the smoke figure here leaves out the 840 extra G5 sequences per model, about 0.14 GPU-h per model at 0.6 s), as computed by `params.choose_tier`:

| Pace (s per sequence) | Tier chosen at B = 50 | Its projected study cost (GPU-h) | Next tier's projected cost (GPU-h) |
|---|---|---|---|
| 0.6 (section 7's budget pace) | 1 (sample, conditions 1 to 11) | 45.4 | 57.9 (tier 2) |
| 0.3 | 2 (sample, conditions 1 to 14) | 30.5 | 81.6 (tier 3) |
| 0.15 | 3 (all 4,666 items, conditions 1 to 14) | 42.4 | none |
| 0.08 | 3 | 24.0 | none |

---

## Addendum A1 (2026-12-22): B = 50 GPU-h

Committed after the freeze tag `research-EXP2-frozen-2026-12-22` and before any smoke or score of this study. The owner retained the proposed ceiling of 50 GPU-hours on 2026-12-22. The cluster account has no GPU-hour quota (scheduler limits are on job counts only), so the ceiling is the binding limit. B is scheduler-accounted GPU use (sacct), covering the smoke of the three core models, loading, the full run, one possible G2 rescore and the overrun allowance (section 7). Nothing else is set here: section 12 items 2 and 3 and M4 are fixed in the note and in `params.py`. The draft above is superseded by this addendum; its tier figures are unchanged.

Parameter file: `EXP2_addenda/NGC4666_A1.json`, SHA-256 `8020e60f42b97cd2d7f19fed8081c37bc564fe6fde0b44ecfc2e19faec7f2099`.
