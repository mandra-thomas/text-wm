# Review of the harm-causal branch (research/harm-causal at d2be686): status note, pre-specification, results, item C design and scripts

## What I checked

- **Pre-specification.** `harm_causal_plan.md` is unchanged since its commit (786aa6a, 01:13). `git diff 786aa6a d2be686` touches only other files. The power simulation (ea1be7d, 01:15) was committed before the results (d2be686, 01:52). The analysis code (`alf_harm.py`, `house.py`, `hc_alf.py`, `hc_house.py`) was committed only with the results, so it was not frozen with the plan. Where I compared the code against the plan it matches, apart from the points below.
- **Inputs and outputs.** The checksums of the metric and row files in `hc_analysis/SHA256SUMS` match. The states file matches its `.sha256`. Its counts match the design: 2,973 states, 72,452 extra actions, 6,440 natural candidates.
- **Tests.** All 7 tests pass. `bash -n` passes on both job scripts.
- **Re-runs.** From the archive I rebuilt the ALFWorld data with the branch's own loader and reproduced the oracle validation. I recomputed the A4 contrast within states and within each phase. I recomputed the house-world readings from `hc_house_rows.jsonl`.

## Findings

1. **BLOCKING (item C only): the GPU design would score a different prompt format and readout from the archived Qwen scores it is meant to extend.**
   - The design says Qwen3-8B is scored "chat template, empty think block, as archived" with "the same prompt construction as the archived scores: natcons' scorer, unchanged" (`harm_causal_gpu_design.md` lines 28–36). `HC_score.sbatch` lines 34–36 run `wf.research.natcons.score --model qwen3-8b`.
   - In natcons' roster, `qwen3-8b` is plain text with the observation first-token readout and no think block (`wf/research/natcons/wm_models.py` lines 1–8 and 52–53). Only Llama and Mistral have prompts byte-identical to Stage 1b (`natcons_design.md` section 11.6).
   - The archived Stage 1b scores used by items A and B(ii) are yes/no answers in the chat template with the empty think block (`fix37`; `natcons/archive.py` line 8).
   - So C-min's new scores could not be pooled or compared with the archived candidate scores. "A1 to A4 recomputed on admissible actions" would mix two readouts.
   - The smoke would not catch this. The ICE smoke command in the design (lines 102–104) omits `--archive`, so the per-prompt reproducibility comparison is never computed there. No numeric pass criterion is given for reproducibility or for seconds per score; the only automatic gate is G0.
   - Fix before any tag: either add a roster entry that reproduces the Stage 1b yes/no chat prompt for Qwen, or state that Qwen's C-min scores are a different readout and compare it only with itself. Also give the smoke a written pass criterion on reproducibility.

2. **MAJOR: in the house world, HB1 ("sufficiency with dose") can only come out positive, so its "difference" says little without a null comparison.**
   - The reference is the exact Bayes-optimal planner. Every injected predictor has regret of at least zero (the smallest regret in any row is −8.6e-17), and dose 0 reproduces the oracle exactly. Any perturbation that flips even one decision therefore gives a positive least-squares slope.
   - All 80 models have positive slopes, including the uncoupled arm r0 (mean 0.61, smallest seed 0.28) and the mild arm rmh (smallest 0.15). The rm1 prediction "no difference" was close to unattainable by construction.
   - I computed the comparison the results need, post hoc and paired by seed number. The slope for rp1 minus r0 is +1.83 points per unit dose (t-test p about 1e-10). For rm1 minus r0 it is +1.81 (p about 2e-6). So rp1's dependence does cost more than r0's noise-level dependence.
   - The sufficiency reading (results lines 235–239 and 313–316) should be stated against a null perturbation: r0's dependence, sign-flipped or shuffled within cells, or noise of matched variance. The share "79% of the line cost at dose 1" should be read next to r0's 0.23 points at dose 1.
   - "The remainder comes from its interaction with the model's other errors" (line 239) was not tested.

3. **MAJOR: the post hoc account of rm1 ("not harmless; its harm is masked", results lines 251–260 and 318–319) is contradicted by the note's own table.**
   - The account says rm1's pessimism is nearly uniform across cells, cancels inside the model, and stops cancelling against exact predictions whose certain cells sit at the clip. That predicts that injecting the cell means (uniform pessimism on uncertain cells, certain cells at the clip) should be costly.
   - It is not. For rm1, cell-mean injection costs 0.20 points at dose 1 and 0.36 at dose 2, against 0.86 and 4.63 for the item-level injection (the per-arm table, and the rows I recomputed).
   - So the injection cost comes from item-level variation in rm1's dependence, which is what r0 also shows (0.23 and 1.28 points). It does not come from the uniform pessimism.
   - The heading also mixes up two things. rm1's own line costs nothing (ordinary minus neutral is −0.02 points). The injection measures a different object: rm1's differences placed on exact predictions.
   - Suggested wording: "rm1's item-level dependence, placed on exact predictions, costs regret, as r0's does to a smaller degree; its own line does not."
   - The HB3 part (a partial correction breaks rm1's internal consistency: regret 0.70 rising to 1.78 points, all in look-first episodes) is supported as a constructed result.

4. **MAJOR: the ALFWorld one-step claims for Qwen treat an undetermined effect as established.**
   - B1 (ordinary minus neutral) is "not determined": +0.31, Holm p 0.062, 90% interval +0.07 to +0.61.
   - The effect depends on the threshold. At log-odds 0 it is −0.04 and the injection slope is −0.016. Under argmax it is +0.09.
   - Even so, results lines 158–161 and 319–321 say the class-level dependence "is sufficient to produce Qwen's decision cost" (dose 1 reproduces 114%) and that the selective correction "removes it". Those statements need "if the 0.31 is real", or should be dropped.
   - B2 adds no independent evidence. The corrected predictor differs from the neutral one only on the 238 goal-object candidates whose outcome is not settled. At the common threshold, Qwen's corrected and neutral regrets are identical (18.866 each), so B2 is exactly minus B1. Holm then counts one comparison twice.
   - Line 155 says the 90% interval "reaches past the margin on both sides". Its lower end, +0.07, lies inside ±0.25.

5. **MAJOR: A4 ("usefulness tracking", read "beyond the margin" for Qwen) is mostly a between-state composition effect.**
   - Useful non-goal actions are concentrated after the goal object has been found (about 42% of all useful non-goal candidates, against 16% of all feasible non-goal ones). There, Qwen's shift is −17.5 nats, against −7.8 during the search.
   - My checks used the branch's loader, game-clustered bootstrap and same seed:
     - Within-state A4 (useful minus not useful at the same state, 569 states): Qwen −1.08 nats (95% interval −2.81 to +0.71), Llama −0.17 (−0.32 to −0.01), Mistral −0.25 (−0.43 to −0.06).
     - Search phase only: Qwen −1.93 (−4.55 to +0.54).
   - So Qwen's reported −3.28 is not shown once the state is held fixed.
   - Usefulness is labelled with hindsight (full information). A model cannot know which unexplored receptacle holds the object, so A4 cannot test a "worth doing" judgement under the agent's uncertainty. The usefulness AUCs of 0.52 to 0.61 show this. "The relevance penalty is **not** a usefulness judgement" (lines 72–74 and 304–305) is therefore stronger than the evidence.
   - The sentence "Within every non-goal role, the useful actions are pushed down at least as much as the useless ones" (lines 92–93) is false for Llama's other intermediates: −0.46 nats for useful against −0.54 for not useful.

6. **MINOR: two pooled readings hide per-model differences.**
   - Lines 65–67 say "most of this tilt is the suppression of the intermediates, not a rise of the goal actions". That holds for Qwen and Mistral. For Llama, non-useful goal-object actions rise by +0.85 nats (weighted from the table: +0.70 and +0.92) against suppression of only 0.43. So about two-thirds of Llama's A3 of +1.28 is the goal-action rise.
   - Section 5 (lines 300–301) says "all three predicted harms are present in all three models". A2 was not predicted, and for Llama it has the opposite sign (+0.27).
   - Line 125 says Mistral's negative suppression swaps mean the line "removes as many useless as useful intermediate executions". A negative net value means the aware verifier executes necessary intermediates more often, on net.

7. **MINOR: the ALFWorld selective correction does not use only observable information, and it does not match its description.**
   - It is keyed on the collector's `context_determined`. That function branches on the real reply (`wf/data/transitions.py` lines 133–144): failures are judged from the history, and successes count as determined unless the reply contains "you see".
   - Its partition therefore depends on the outcome. The plan (line 127) and the results (line 326) claim "only observable information".
   - It also gives blind scores to settled working goal actions (354 candidates), which are legitimate goal progress. The text says aware scores are kept on goal actions "whose failure the history does not settle", which would include those settled successes.
   - The kept set is 173 failing and 65 working candidates. The numbers barely change, because the corrected and neutral predictors nearly coincide, but the description should be corrected.

8. **MINOR: Qwen's magnitudes carry a format caveat that the note does not mention.**
   - The archived Qwen scores are chat-template scores with the empty think block. The project's own effect-size audit found the block roughly doubles Qwen's goal effect.
   - "Sizes that differ by an order of magnitude between models" (line 301) and Qwen's −10 nats should carry that caveat. Finding 1 is the same issue on the GPU side.

9. **MINOR: the oracle validation is correct but cannot be reproduced from the repository, and the optimality of the cost-to-go is not validated.**
   - The `alf_oracle.py` docstring refers to a `validate` function that does not exist, and no committed script computes the 9,284 of 9,284 agreement or the check on winning actions.
   - I reproduced the agreement: 9,284 agree, 0 disagree, 909 not modelled. There are 100 disagreements without the inferred co-location (98.9%, as disclosed). Recomputing the cost-to-go after each reply, independently of the `won` flag, gives zero for exactly the 130 winning candidates and for no other.
   - The validation covers the feasibility rules and the end condition only. Nothing checks that the cost-to-go is the true minimum. A natural check is to compare the oracle's cost at step 0 with ALFWorld's expert plan length per game. The usefulness labels depend on that minimum.
   - Co-location is inferred from the same failure labels it is validated on (disclosed).

10. **MINOR: the power simulation's premise was off by about five times, and the note gives the wrong reason for the wider interval.**
    - `hc_power.py` assumed 0.48 to 0.67 pivotal decisions per episode, taken from Paper A's failing-for-working swaps.
    - The observed pivotal decisions at the common threshold are 2.66 (Qwen), 2.87 (Llama) and 2.46 (Mistral). At log-odds 0 they are 2.16, 1.37 and 0.21.
    - Line 178 attributes the wider-than-simulated interval to a larger game-level spread. The main cause is many more pivotal decisions per game.

11. **MINOR: "a perfect feasibility predictor has *more* one-step regret than any model's blind scores" (lines 165–169) was not tested, and it is false in one rule.**
    - At the common threshold, neutral minus oracle is −0.29 nats for Qwen (−0.63 to +0.04), −0.22 for Llama (−0.52 to +0.05) and −0.07 for Mistral. Every interval includes zero.
    - At log-odds 0, Mistral's neutral regret (19.19) exceeds the oracle's (19.16).
    - The oracle's score scale (median absolute blind log-odds) lands just above the common threshold for every model: 15 against 14.75, 2.375 against 2.0, 5.625 against 5.125. So the injected-oracle results at that threshold hinge on an arbitrary scale.

12. **MINOR: predictions are marked "held" where the reading rule gives something else.**
    - HB3 for rp1 and HB2 for rm1 were predicted "no difference". The rule's readings are "seeds disagree in sign; difference, negligible" (Holm p 0.016 and 0.005). The table marks them "held (no material difference)" and "held (negligible)".
    - Under the pre-specified wording these are "difference, negligible", not the predicted reading. The note should say so.

13. **MINOR: the item C states file and design text have inconsistencies.**
    - 3,218 of the 72,452 "new" admissible actions are already archived labelled Stage 1b candidates. The exclusion used natcons' 6,440 candidate sets, not the 10,193 labelled candidates. This contradicts "not already an archived candidate" (design line 28) and adds about 4% to the cost.
    - Section 2 says about 650 reproducibility prompts; section 6 implies about 1,300 (I count 625 candidates, so 1,250 prompts).
    - Section 4 says the default time limit is 3:30:00; `min` actually defaults to 3:00:00.

14. **MINOR: the job scripts mostly follow the rules, with gaps in tag handling and provenance.**
    - Followed:
      - `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`, with the bracketed constraint and H100/H200 only for `min`.
      - Variables passed through the environment with `--export=ALL`, so the comma problem does not arise.
      - The helper derives its code directory from its own location and checks the `.hc_tag` path and the manifest.
      - The job checks the manifest and the states checksum.
      - The scorer stops at the limit minus 300 seconds with exit 3, and resumes from fsynced done markers.
      - `COMPLETE` is written by rename.
    - Gaps:
      - The `guard` in `HC_submit.sh` (lines 38–48) and the run directory (`runs/<run>/<model>`) are keyed by stage, not by tag. A corrected re-smoke under a new tag would use up the single "resume" and append into the old tag's outputs. The scorer refuses only if the prompt text changed, not if the code changed.
      - In a `git archive` exec dir, `run_meta`'s commit field is empty (there is no `.git`). The tag survives only in the stdout log.

15. **MINOR: provenance records are incomplete.**
    - `hc_alf_metrics.json` `inputs_sha256` omits the model score files (`fix37`).
    - `hc_house_metrics.json` records no checksums of the DR3p caches.
    - The `hc_alf.py` docstring says it appends to `SHA256SUMS`, but it does not (the file exists and is correct).

16. **NIT:**
    - Line 245 says a constant shift costs nothing in four arms. It costs 0.20 points in rmh as well, so it is zero in three arms.
    - The house caches contain only goal takes (the "other" mean is NaN in every arm), so the plan's "goal against other take" cells are empty.
    - TT, by the plan's ordering, also absorbs other-object manipulations at the target or appliance.
    - The tests do not cover the two-object or look-task cost-to-go, the selective-correction predictor, the decision swaps, or the house REM and cell paths.

## Contrast-blindness of the smoke

`hc_smoke_readout.py` is contrast-blind. It reports G0, counts, seconds per score, projected hours, and each prompt's absolute difference from its own archived value. It never computes aware minus blind. natcons' G0 file contains three raw first scores (including an aware and a blind score of one candidate), but the readout does not print them.

## Overall assessment

**What holds up.**
- The engineering is sound, the plan was not edited after freezing, and every gate passes as stated.
- The ALFWorld oracle reproduces its validation exactly.
- The item A score-level findings are correctly computed and correctly read under the plan's rule: A1 negative in all three models, A3 positive in all three, A2 model-dependent.
- The house-world informed-arm results are strong: removal of the cell-mean dependence (HB2) and the null result for correcting settled cells (HB3) for rp1.

**What does not follow from the numbers.**
- "Sufficiency" (HB1) needs a null-perturbation comparison, because positive slopes are guaranteed when the base is exact.
- The rm1 "masking" account is contradicted by the cell-mean injection.
- The ALFWorld B(ii) sufficiency and correction statements rest on a B1 that is not determined and depends on the threshold.
- A4's Qwen result and the "not a usefulness judgement" conclusion do not survive a within-state comparison and are limited by hindsight labels.

**Item C** must not be tagged until the Qwen prompt format and readout match the archived scores, or the design is rewritten to treat them as a different readout.

I would revise the results note and the GPU design (findings 1 to 7) before anyone cites the branch.
