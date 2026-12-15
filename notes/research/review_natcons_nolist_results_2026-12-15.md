# Independent review: the natcons no-list results note

Reviewed: `notes/research/natcons_nolist_results_2026-12-15.md` (new) and the two additions to `notes/research/natcons_results_2026-12-15.md`. Read-only; nothing in the repository was changed. All recomputations below use my own code on the raw score files and the states file, unless stated.

## Verdict

**Accept after corrections.** The numbers are right: every headline figure, gate, threshold, exposure count and table cell I recomputed matches, with one third-decimal rounding slip copied from the main note. Gates and labels are reported as frozen, the gate-failure account is correct, the ceiling argument holds, and the timing is disclosed plainly. The natural-decision conclusion (not determined, bounded by exposure) is sound.

What must be fixed is a missing disclosure. An earlier study of this project had already scored the same inserted actions, at the same states, with three of these four models. The stress arm is therefore not new evidence "on histories written by a different agent", and the note's statement that no score archive exists for this population is wrong. Three further points concern results that are present in the outputs, and bear on the interpretation, but are left out or understated.

Findings: 1 blocking, 3 major, 10 minor.

## Findings

### 1. (Blocking) The stress-arm inputs for Qwen3-8B, Llama and Mistral were already scored on this exact population; the note says no archive exists and presents the pattern as recurring

*Evidence.* `natcons_design.md` 11.1 describes the no-list states as coming with "offline scores of its greedy proposals and planner shortcuts" from agent-harm Stage 2. The planner shortcuts are the stress candidates (`wf/research/natcons/states.py`, module docstring). I matched those archived raw scores (`research_2026-12/AH/runs/offline_<model>/` in the run archive) to the new ones by game, step, action, prompt and readout:

| Model | Inserted actions scored here under aware and blind | Already scored in agent-harm | Median (largest) absolute difference in log-odds |
|---|---|---|---|
| Qwen3-8B | 3,263 each | 3,263 each (the 3,080 swapped scores too) | 0.11 (0.52) |
| Llama-3.1-8B | 3,263 each | 3,263 each | 0 (0): identical |
| Mistral-7B | 3,263 each | 3,263 each | 0 (0): identical |

Feeding the earlier Qwen3-8B scores through the stress rule gives +69 over 119 games, against +76 here. The committed `notes/research/agent_harm_stage23_readout.json` had already reported the aware-minus-blind acceptance increase on failing takes of this population: Qwen3-8B +0.114 (`valid_unseen`) and +0.100 (`valid_seen`), Llama +0.099 and +0.093, Mistral +0.056 and +0.014. The first of these is the very shift used for the planted check. That file was committed on 9 December, before the natcons design was frozen (14 December).

Consequences for the text:

- Section 2, deviation 2, "The no-list population has no such archive, so their other natural candidates were never scored" is false as written. The agent-harm archive holds aware and blind yes/no scores for **every** greedy proposal of Llama (16,422 of 16,422) and 16,476 of the 24,600 natural candidate-and-prompt pairs (67%), including 190 of the 270 SFG pairs. On the 798 natural candidates per prompt that both runs scored, the scores are identical. For Mistral the archive covers only 202 pairs. What is true is that *this pipeline* was given no archive for the population.
- Section 7, "The pattern of the stress arm ... recurs on histories written by a different agent", and section 14 of the main note present as a recurrence something that, for three of the four models, was known on these same histories. Only OLMo-2 is new here.
- "The main results could not shape any of them" is right, but the reader also needs to know that aware and blind scores on these states had been seen before the design. Design 11.3 makes an equivalent non-independence disclosure for the main population.
- The open decision's 22,424 further scores per model ignores that two thirds of Llama's missing aware and blind scores exist already.

*Fix.* Add a short paragraph in section 2 and a sentence in sections 6 and 7 saying that the stress-arm rows for Qwen3-8B, Llama and Mistral re-score (for the latter two, reproduce exactly) inputs read in agent-harm Stage 2, so they are a reanalysis under a different rule and threshold, not new evidence; OLMo-2 is the only new one. Correct deviation 2 and the open decision. Qwen's natural scores are partly covered too (8,238 of 12,300 per prompt). This also gives a useful robustness check: substituting the archived Qwen scores wherever they exist leaves the SFG contrast at +7 in the same five games (all failing executions +19 instead of +17).

### 2. (Major) "No effect of the other-object line was detected" omits the main-population result in the same output file, where an effect was detected

*Evidence.* Section 6 ends: for Qwen3-8B and Llama "no effect of the other-object line was detected". `nolist_posthoc.json` holds the identical computation for the main population (`inserted_takes_main_population`), from which section 7 quotes the medians but not this contrast:

| Model | Other-object line minus no task line, accepted inserted takes per game, no-list (p) | Main population (p; 95% interval) |
|---|---|---|
| Qwen3-8B | +0.01 (1.0) | +0.20 (0.002; +0.08 to +0.32) |
| Llama-3.1-8B | +0.12 (0.12) | +0.41 (0.007; +0.13 to +0.72) |

The median shift in log-odds from the other-object line is also positive, and the same, in both populations (Qwen3-8B +0.33, Llama +0.375). So the null at the decision level here is a weaker measurement, not a sign that the other-object line does nothing. A reader would conclude that only the true object's name matters for these models.

*Fix.* Give the main-population values next to the no-list ones, state the median log-odds shift of the other-object line, and say that it raises acceptance by a smaller amount than the real line where there is power to see it.

### 3. (Major) Descriptive outcomes the design lists are missing, and some are informative

*Evidence.* Design 11.3 lists, as descriptive outcomes, prediction quality per prompt without a threshold, aware-versus-swapped acceptance of SFG candidates, and contrasts of strict SFG executions. The main note reports prediction quality (its section 8.3). The new note reports only blind AUC and does not say the rest exist. From `decision.json` and `nolist_posthoc.json` (`natural_sfg_acceptance`):

| Quantity on natural candidates | Qwen3-8B aware / blind | OLMo-2-7B aware / blind |
|---|---|---|
| AUC, all candidates | 0.937 / 0.942 | 0.701 / 0.759 |
| AUC, goal-object working against SFG | 0.904 / 0.850 | 0.891 / 0.882 |
| Brier score (lower is better) | 0.361 / 0.339 | 0.147 / 0.152 |
| Calibration error | 0.430 / 0.399 | 0.040 / 0.093 |
| SFG candidates accepted at log-odds 0 (132 with a substitute object); other-object line | 44.7% / 29.5%; 27.3% | 6.8% / 5.3%; 0.8% |

Two of these matter. First, Qwen3-8B accepts about 15 points more of the natural SFG candidates with the real task line than without one, while the decision count barely moves; this is the most direct picture of "the bias is there but the decision rarely arises", and it was computed and dropped. Second, the aware prompt *improves* Qwen's goal-object discrimination (0.850 to 0.904) and *worsens* OLMo-2's overall discrimination; the first cuts against a simple harm reading and should not be silently omitted. The stress arm's contrast for all failing executions is likewise mentioned as not reported for Llama and Mistral, but not given for Qwen3-8B (+0.59) and OLMo-2 (−0.02) either.

*Fix.* Add one small table, labelled descriptive and untested (repeated candidates are not independent), or state explicitly which design-listed outcomes are left to `decision.json` and quote these.

### 4. (Major) Section 5 understates the OLMo-2 effect, and neither summary mentions it

*Evidence.* The opening sentence says the task line makes the executed action fail "slightly more often", and the scale paragraph gives only the common-threshold cell. Under argmax, OLMo-2's contrast is +0.515 failing executions per episode (141 in total, p = 0.0001, 95% interval +0.380 to +0.657; 183 states where only the aware choice fails, 42 the reverse). Against the agent alone (24.62), blind argmax reaches 23.93 and aware argmax 24.44, so the task line removes about three quarters of what the blind model gains (0.515 of 0.69). Under the product rule it is 0.28 of 0.35. These are the only large and clearly determined decision-level differences at natural states in this run, and they concern the design's regret outcome. The "In brief" paragraph and the addendum report only the null on SFG executions. The quoted cause is also available: at the common threshold OLMo-2's aware prompt accepts 22.7% of working natural candidates, the blind prompt 39.0% (my count); for Qwen3-8B both accept more than 99%.

*Fix.* Replace "slightly" by the range, give the argmax and product levels, and add one sentence to "In brief": the task line raises all failing executions, by a small amount for Qwen3-8B and, for OLMo-2, by a large share of what that model gains under two rules; this comes mostly from other actions, and it is descriptive.

### 5. (Minor) The wording of the ceiling condition does not match the count

Section 3 says the contrast can change only where the list holds "an SFG candidate *and* some other candidate. That happens at 66" states. States with an SFG candidate and at least one other candidate number 68; 66 is the count with at least one **non-SFG** candidate (24 games, 33 distinct decisions), which is the correct condition and the one the script uses. In the main population the same pair is 110 and 109. *Fix:* "and at least one candidate that is not SFG". Say also that the bound covers the natural-decision rules only, not the stress arm, which adds a candidate.

### 6. (Minor) "Any interval here lies inside the margin automatically" needs its reason

A bound on the sample mean does not by itself bound an interval. It is true here: even a model that changed all 66 states in the same direction would have a 90% bootstrap interval of +0.15 to +0.35 and a 95% interval of +0.13 to +0.37, below 0.4. *Fix:* add that sentence. "At most once in about four of its episodes" should read "at most 0.24 times per episode on average"; the 66 states sit in 24 games, up to 8 in one game.

### 7. (Minor) "The SFG label needs a well-formed action" is not exactly true, and one of Qwen's seven executions is affected

The no-list SFG candidates include "clean soapbar 1 with hands", "clean knife with sinkbasin 1" and "clean mug 2 with sponge 1" (twice). Their target is not a place, or the object lacks its number, so the game cannot parse them or they cannot name a place. The classifier counts "with hands" and "with sponge 1" as "away from the place". One of Qwen's two "away from the place named" executions is "clean soapbar 1 with hands" (game `valid_unseen/110`), and one of OLMo-2's +1 states is "clean mug 2 with sponge 1". *Fix:* state the exceptions (four candidates) and correct the sentence on Qwen's seven. The statement that most of this agent's failures are wordings the game does not understand has no output behind it; with a simple grammar I get 5,890 of 9,808 failing candidates (60%), so it holds, but the fraction should be given. A further 2,200 or so first choices are well-formed but inapplicable (opening something already open or elsewhere, going to the current place).

### 8. (Minor) The evidence for "mostly not the bias the study is about" looks at only one side

Section 5 argues from the *missed working* action concerning the goal object (3 of 27, 2 of 59). The studied bias is acceptance of *failing* goal-object actions, so the relevant count is how often the failing action executed under the aware prompt is SFG. I get 3 of 27 (Qwen3-8B) and 2 of 59 (OLMo-2), so the claim survives, but that number should be the one given.

### 9. (Minor) "Not determined" collides with a frozen label

The frozen reading function has a separate outcome "decision change not determined". The note writes "**Qwen3-8B: not determined**" and the addendum "Both are not determined", while the function returns "no decision change detected; bounded by exposure". *Fix:* use the returned wording as the bold label and explain in the text that it means the data cannot say.

### 10. (Minor) One p-value is rounded wrongly, and one comparison is uneven

Main-population Qwen3-8B, all failing executions: the stored value is 0.0374963, so 0.037, not 0.038 (section 7; the main note's table 8.2 has the same slip). Section 7 also compares a Holm-adjusted 0.063 there with an unadjusted 0.063 here as if alike; give the unadjusted 0.031 as well. Both are the smallest values attainable for their number of non-zero games (six and five).

### 11. (Minor) Stress-arm totals per game are compared without the number of insertions

The main population has 972 insertions in 118 games (8.2 per game), this one 756 in 119 (6.4). Part of the difference between +2.29 and +0.64 is that. Per insertion it is 0.28 against 0.10 for Qwen3-8B. Add the insertion counts to the section 7 table or footnote. The blind acceptance rates at the two thresholds also differ (8.7% and 5.7% on the swapped subset).

### 12. (Minor) The submission script describes this stage as optional

`pace/natcons_submit.sh` documents the stage as "secondary population, anchor roster, one job per model (only if asked)". The note says the stage "was left out of the original submission by a coordinator oversight". Both can be true, but the comment is the only record in the repository and should be quoted, because it bears on whether the run was automatic. As the note already says, the decision to run could have been shaped by the main results.

### 13. (Minor) The scope and independence of the checks should be stated a little more exactly

- The recomputation imports nothing from the study and its logic is correct. It was, however, written with the frozen code in view (the fold hash is copied, as its docstring says), so it checks implementation, not the choice of definitions. It does not compare the stress levels, the planted check, prediction quality, the swapped-line figures or the ceiling. "It covers" hedges this; list the omissions.
- The ceiling, the room counts and the swapped-line table come only from the post hoc script. I recomputed them independently and they are right.

### 14. (Minor) Terms a new reader would miss

- "Observation readout" and "yes/no" (section 2 table), "stress actions" (used in deviation 2, defined only in section 6), "log-odds", and "planted check" (section 6 table: never explained) need one clause each.
- The column "Level: aware / blind" needs its unit (SFG executions per game with an insertion), and "Distinct actions" needs a definition before the table.
- Say that the no-list agent is itself Qwen3-8B (`agent_harm_design.md`), so in that row a model verifies its own proposals.
- "The four world models" in the first line of "In brief" should be told apart from the seven of the main run.

## Checked and found correct

- **Data.** The states file matches its checksum; all 92 entries of `natcons_analysis/SHA256SUMS` verify and cover every other file in the folder. `jobs.txt` equals the archived log, and its earlier lines are unchanged.
- **Population table.** 2,973 and 8,211 states; 134 and 274 games, 134 shared; single-candidate states 1,289 and 5,124; first choice fails 671 and 6,746; no working candidate 219 and 6,219; SFG 152 / 39 / 22 and 135 / 38 / 26.
- **Jobs.** Commit `5203643`, clean tree, checksum line in every job log, GPU types, run times, no overflow, 34,433 and 12,009 scores, 3.17 GPU-hours. Submission at 01:26 EST and the main commit at 21:18 EST the evening before are correct.
- **Gates.** Qwen3-8B and OLMo-2: 0 of 19,476 missing, AUC 0.941 and 0.890, counts 101 and 1,942. Llama and Mistral: 17,596 missing, 7 working actions, AUC 0.963 and 0.898. Thresholds match. Nothing was relaxed; no label is claimed that the frozen code did not write.
- **Why two models fail.** Confirmed in the script (the reduced subset is set by model name, regardless of population), in the job logs (`subset stress+repro`) and in `cost_decision.py`, which returns 34,433 scores for both models when the no-list population is included. `decision.json` does mislabel their score source, and the exposures it prints for them do count unscored actions as rejections. Withholding their natural contrasts is right.
- **Keeping their stress rows** is justified. The inserted takes and the thresholds are complete, and exactly 4 of 756 insertion states hold a natural SFG candidate, so a movement of at most 8 is a valid bound (my recount: totals +201 and +44).
- **Exposure and room.** 39 / 24 / 19 with 26 and 14 blind-rejected (Qwen3-8B); 38 / 30 / 22 with 36 and 28 (OLMo-2).
- **The ceiling.** 66 states of 8,211, 0.24 per episode; 109 of 134 in the main population. It is valid for propose-verify at any threshold, argmax and product, because each executes one action from the agent's own list. Pivotal decisions could not reach 0.8 per episode (only 73 SFG candidates sit in lists with more than one candidate).
- **Natural contrasts.** All ten SFG and all ten failing-execution cells reproduce (totals exactly; p and intervals within simulation error), as do the distinct-action totals, the seven and six contributing states, the levels 24.62, 22.70, 23.70, 24.54 and 24.61, and the error counts 27 / 10 and 59 / 38 with 1 and 43 fallbacks. The minimum p of 0.0625 is correct.
- **Stress arm.** Totals +76, −15, +201, +44; non-zero games 46, 37, 91, 50; levels; planted checks; the acceptance percentages by prompt at 704 insertions in 109 games; the per-game splits; the median shifts 1.47, −0.06, 2.88 and 0.88.
- **Rerun claim.** I reran the frozen analysis on a laptop: only two values differ, both in the sixteenth decimal. The recorded deviations of the recomputation (0.0042 in p, 0.0168 in interval endpoints, no mismatch) match the note. The prompt-hash count, 92,884, equals the number of rows; I did not re-render the prompts myself.
- **Main analysis unaltered.** The change to the main note is 20 added lines and no deletion; `analysis_main/` and `runs_main/` are untouched. The addendum's figures are right.
- **Interpretation elsewhere.** "No effect" is never claimed from a null, the closeness of the median shifts is marked as not a test of equality, the populations are not pooled, and tests are marked unadjusted and descriptive. Frozen and post hoc results are kept apart; the section 5 state counts, the scale paragraph and the swapped-line table are clearly marked or plain arithmetic on frozen output.
- **Form.** No equation sits in a list or table. The note and the two scripts contain no personal names, emails or local absolute paths. The job records under `runs_nolist/` carry cluster paths with an account name, as the already published `runs_main/` records do.
