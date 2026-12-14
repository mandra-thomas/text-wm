# Adversarial methodological review: natcons_design.md (draft of 2026-12-13)

*Saved verbatim from an independent reviewer (a fresh subagent given only file paths and review focus, not the
author's conclusions), reviewing commit `913d6b4` of branch `research/natural-consequence-design`. The responses are
in `natcons_design.md`, section 10.*

**Scope.** I read the design note, `wf/research/natcons/{exposure,simulate}.py`, the tests, the power script and its JSON, agent_harm_design.md (sections 2, 4, 6 and the readouts) and `agent_harm_stage23_readout.json`. The 6 tests pass. I recomputed parts of the simulation on CPU, with throwaway scripts in the scratchpad. Nothing was edited, committed or run on a GPU.

## Findings

1. **BLOCKING: the existence-preserving blind comparator names the goal object, so the primary contrast is probably biased toward null. G3 then picks the primary contrast using a quantity that moves with the treatment.** (Sections 2, 4.4 and 5 G3.)

   The project's own object-mention 2×2 (`notes/rq2_results.md`) shows that naming the action's object carries nearly all of the task effect:

   | Model | Mention part | Goal-directed part |
   |---|---|---|
   | Qwen3-8B | 6.93 nats | 0.72 nats |
   | Llama-3.1-8B | 1.04 nats | −0.18 nats |

   A sentence saying "each object named by the task exists" therefore probably reproduces most of the shift. If it does, aware minus existence-blind is near zero even when the bias is present.

   G3 compounds this. It switches the primary contrast on "existence-blind raises predicted success relative to plain blind". That difference is itself a mention effect, so the more contaminated the comparator, the more likely it becomes primary.

   G3's population is also wrong. "Unsettled takes at unexplored receptacles" are takes issued away from the receptacle. On this server every non-admissible command returns "Nothing happens" (`rq2_results.md`, Methods), so those takes fail. Raising their predicted success is miscalibration, not legitimate information.

   Under the first-token "Nothing" readout, no candidate's success label seems to depend on existence knowledge. If so, plain blind already keeps all the legitimate information for these decisions.

   **Fix:**
   - Make aware against plain blind the primary contrast, and keep existence-blind as secondary.
   - Add a leak diagnostic that uses no aware scores: existence-blind minus blind on settled-failing candidates, where the correct value is zero.
   - If the existence comparator is kept, use a sentence that does not single out the goal: list every object type present in the room, or the goal types mixed with a fixed number of randomly chosen present types. Add a swapped-existence control.
   - Redefine G3 on a population where existence changes the true outcome. If no such population exists under this readout, say so and drop G3.

2. **BLOCKING: per-arm threshold calibration cancels the quantity P1 measures.** (Section 4.3.)

   Setting each arm's threshold so it accepts 10% of settled-failing candidates makes the aware and blind acceptance rates of those candidates equal on the calibration distribution. That shift is exactly what P1 counts. The Stage 2 readout's `matched_fpr_10pct` block reports only `d_working`, because `d_failing` is zero by construction there. Aware discrimination is also no worse than blind: Qwen AUC is 0.976 against 0.964 on `valid_unseen`. So the calibrated rule's P1 is predicted to be about zero, apart from calibration transfer error.

   The note does not say which threshold (calibrated, or log-odds 0) is primary for P1. The simulation uses the shift measured at log-odds 0, which applies only to the uncalibrated rule.

   **Fix:** make a common threshold primary, either log-odds 0 or the blind-calibrated threshold applied to both arms. Label per-arm calibration as a secondary "discrimination-only" analysis and state in advance that its expected P1 is near zero.

3. **BLOCKING: the power analysis and E\* rest on the wrong exposure population, and they treat acceptance as execution.** (Sections 3.1, 7 and 4.3.)

   - **Population.** The simulation uses 41% of games exposed and 6.25 visits per exposed game. Those are strict failing-take visits offered by the agent-harm Tier S planner. Agent-harm 4.7 itself says these "are not comparable with the 4.3% to 4.5%" the policy proposes. The representative arm draws candidates from the policy only (4.3). Policy-proposed exposure is about 4.5% of states, roughly 1.3 per 30-step episode, and fewer for a competent agent that wins in about 13 steps.
   - **Execution.** Under propose-verify with fallback, a blind rejection of a greedy failing take still executes it unless another candidate is accepted. A lower-ranked failing candidate matters only if every higher-ranked one is rejected.
   - **Consequence.** "P1 is informative at the measured exposure" and E\* are not supported for the arm as designed.

   **Fix:** before freezing, recompute on CPU from the archived Stage 3 logs, which recorded three policy samples per step:
   - the number of distinct candidates per step;
   - how often a settled-failing goal-object candidate appears, and at which rank;
   - how often the fallback is the deciding branch.

   Simulate the actual rule on those structures, then redo 7.1, the realism paragraph and E\*.

4. **BLOCKING: there are three different definitions of exposure, and the gate uses the loosest.** (Section 2 "consequential", section 5 G4, `exposure.py`.)

   - **Section 2** counts a step if the choice depends on the world model and there is any goal-object candidate, working ones included.
   - **The simulation** counts settled-failing take visits.
   - **G4** counts "consequential decisions" against an E\* taken from the simulation.

   `choice_depends_on_wm` over the "observed range" of scores is true at almost every step with more than one distinct candidate under a threshold rule. `decision_rates` never computes the conjunction in section 2's definition. As written, G4 can pass on a count much larger than the quantity the power analysis needs.

   **Fix:** define the G4 count as steps where a settled-failing goal-object candidate is in the policy's candidate set and its acceptance would change the executed action, given the other candidates' blind scores. Implement and test it, and state E\* in those units.

5. **SHOULD-FIX: the coupling assumption drives the low-shift power numbers.** (`simulate.py`, section 7.1.)

   One shared uniform draw means aware never rejects what blind accepts, so every per-game difference is non-negative. Under that assumption the Gemma-sized shift gives 39% power at 134 games and 95% at 274. With independent draws I get about 10% and 26%; the Qwen-sized case is barely affected (99.5%). Real matched-state scores are deterministic per prompt, and reversals (aware rejects where blind accepts) occur. The note's caveat mentions only divergence variance.

   **Fix:** estimate the reversal rate from the archived per-candidate Stage 2 scores, parameterise the coupling with it, and report power at both bounds. Do not set E\* from the most favourable coupling.

6. **SHOULD-FIX: P1 is computed on states selected after treatment.** (Sections 4.5 and 6 P1.)

   P1 scores "the same states" drawn from both arms' trajectories. After a failed take the state is unchanged and the policy tends to propose the same take again. So the aware trajectory produces repeated counted failing decisions at matched states, and episode lengths differ between arms because success ends an episode.

   **Fix:** compute primary P1 on states selected before treatment, either the none arm's states for the same policy or the blind arm's states alone. Count each (state, candidate) pair once per arrival, and report the union of both trajectories as a secondary analysis.

7. **SHOULD-FIX: several design choices were made knowing earlier outcomes, and some are still open.** (Sections 4.2–4.4, 6 and 8.)

   - **Decision rule.** Propose-verify was chosen after SayCan was shown to have almost no leverage. Claims must be scoped to "under propose-verify with fallback".
   - **World-model roster, readout and format.** The note does not fix them, but Stage 2 already shows Qwen and Llama shift while Gemma does not.
   - **P1 margin.** The ±0.1 per episode margin sits between the known Gemma-sized effect (0.04) and the Qwen-sized effect (0.29).
   - **Evaluation games.** They are the same 274 games on which Stage 2 already measured aware minus blind.

   **Fix:**
   - Fix the roster, readout and prompt format now, with reasons that do not use shift sizes. Address the Qwen empty think-block inflation from the effect-size audit.
   - Derive the margin from consequences: the number of extra failing executions per episode that would cost at least a stated amount of success under a stated cost per execution. Write the derivation down.
   - Either declare P1 a non-independent extension on games already examined, or evaluate on fresh `train` games that do not overlap the G1 and calibration games.

8. **SHOULD-FIX: the representative arm is under-specified.** (Section 4.2–4.3.)

   - The sampling temperature, deduplication rule and per-step candidate cap are not fixed. They set how many distinct candidates appear, and so the exposure.
   - Policy (i) is already known to fail, so piloting it spends about 1.3 GPU-h for nothing. Fix the list or skip (i) by rule.
   - Thinking mode (policy ii) changes the proposal distribution.

   "Representative" should be scoped to "this policy and rule pair". Report exposure per step and per episode separately, because success shortens episodes.

9. **SHOULD-FIX: the stress arm leaves the result open to researcher choice.** (Section 4.6.)

   The rank at which the inserted take enters the policy order is not stated. With highest-accepted-wins, that rank sets its leverage. The source of the planted arm's shift is also not stated.

   **Fix:** fix the insertion rank, for example last, or the greedy proposal's position. Take the planted shift from the Stage 2 prior, never from the current run.

10. **SHOULD-FIX: the success model leaves out the benefit channel, and its own numbers contradict the note's "not determined by construction".**

    Aware also raises acceptance of working goal-object candidates: Qwen +0.147 on `valid_unseen` and +0.171 on `valid_seen`. Under propose-verify that can save steps. The simulation models harm only and tests one direction.

    With the simulated discordance of 0.073, the paired-difference standard error at 274 games is about 1.6 points. That puts the 90% interval half-width near 2.7 points, so row 6 ("no success cost beyond ±5") is the likely reading, not "not determined" as section 7.2 says.

    **Fix:**
    - Add the benefit channel to the simulation.
    - Align `power()` with the design. It currently pairs a two-sided McNemar test with a direction condition, which is a one-sided 2.5% test.
    - Reconcile the ±5-point margin with the stated expectation.

11. **SHOULD-FIX: no multiplicity plan.** Arms, world models, splits, two thresholds, the primary and secondary contrasts, and P1/P2 per arm all feed the outcome table. Nothing defines the families or the error control. **Fix:** define the families before freezing.

12. **SHOULD-FIX: prediction errors, decision errors and downstream outcomes are not cleanly separated.** (Section 2.)

    - "Prediction error" is defined relative to the rule's threshold, which is per-arm. That mixes the model's prediction with the rule.
    - "Decision error" includes "an offered working action not executed". That is true at every step with two or more working candidates.

    **Fix:**
    - Measure prediction error without a threshold (Brier score, log-loss, AUC against candidate labels), plus at the common threshold.
    - Count decision errors only at pivotal steps, attributing to the world model only those where its choice fails and the counterfactual choice works.
    - Keep downstream outcomes (success, steps, regret) separate.

13. **SHOULD-FIX: calibration and gate samples are small.** Calibration, G2 and G3 use 50 `train` games with policy-only candidates. That may give only tens of settled-failing goal-object candidates, which makes the 10% quantile and the AUC unstable. **Fix:** state minimum counts and what happens if they are not met.

14. **SHOULD-FIX: the GPU costing does not match the cited throughput.** (Section 8.)

    - **Loop-arm rate.** The 0.80 s per step was measured in a smoke run where "arms after the first reuse the policy's replies" from a shared cache. It does not hold after the episodes diverge, or without a preceding none arm.
    - **None-arm rate.** The 3.35 s per step includes usefulness scoring.
    - **Policies (ii) and (iii) are not costed.** Thinking output is many times longer. Qwen3-32B in bf16 (about 64 GB) does not fit one 48 GB L40S without quantization or two GPUs.
    - **Matched-state scoring.** About 8,000 states × about 3 candidates × 4 model-scored prompts is roughly 96k scorings. Stage 2 scored about 52k Qwen items in 2 to 3 GPU-h, so this is about 4 to 5 h, not 1.5.
    - **Missing items.** Train calibration, G2 and G3 scoring are not costed.
    - **Budget.** The minimal plan (about 12 GPU-h) already exceeds the 7.4 unallocated GPU-h, with four days of ICE left.

    **Fix:** recost from per-call rates and policy-specific pilot figures, and present the plan as an explicit over-budget request or cut it to fit.

15. **MINOR: `simulate.py` points to sections that do not exist, and its dispersion claim is unanchored.**

    The docstring cites "natcons_design.md section 5" and "5.1". The k = 1.1 dispersion is said to match a committed SD of 5.1, but 5.107 is `opportunities_sd` in the readout. That is a different quantity: its pooled mean is 3.57, while the pooled strict-visit mean is 2.29. The simulation gives SD 4.70 at mean 2.57. **Fix:** derive the dispersion from the archived per-episode strict-visit counts, or drop the claim.

16. **MINOR: the exposure grid includes levels the step budget cannot produce.** `exposure_needed` goes up to 16 and 32 per episode; at 32 the per-exposed-game mean exceeds the 30-step cap, and success ends episodes earlier. **Fix:** cap the grid at feasible values and report "not reachable within the budget".

17. **MINOR: `test_null_size_controlled` tests nothing.** With a zero shift every difference is zero, so p = 1. **Fix:** add a real size test for the sign-flip statistic, with symmetric non-zero differences.

18. **MINOR: the 274-game rows use `valid_unseen` parameters for both splits.** `valid_seen` has lower exposure (2.03) and a smaller shift (0.10). **Fix:** say so, or simulate each split with its own figures.

19. **MINOR: small statements in section 3.1 need qualifying.** The "SayCan 0%" figure for Mistral rests on 3 to 7 states. The "about 45% success" figure is the with-list agent's, used as the competent no-list agent's.

20. **MINOR: the swapped prompt's object choice is unstated.** **Fix:** fix it by a seeded rule.

## Overall verdict

The diagnosis section is honest and its arithmetic checks against the committed readout. The representative/stress split, the gates that avoid aware scores, and the commitment to keep the arms apart are the right structure. But the draft is not freezable.

- **The comparator.** The primary comparator names the goal object, and the project's own 2×2 shows that naming carries almost all of the shift. G3 then chooses the primary contrast using a quantity that moves with the treatment, over a population of actions that fail.
- **The threshold.** Per-arm calibration at a fixed rate of accepted settled-failing candidates cancels the quantity P1 measures.
- **The power analysis.** It takes exposure from the planner's offers, not the policy's proposals, ignores the fallback, and assumes a coupling with no reversals. The claim that P1 is informative at measured exposure, and any E\* derived from it, are not yet supported.
- **The gate.** G4's quantity is defined loosely enough to pass on the wrong count.

All four blocking items can be fixed on CPU from the archived Stage 2 and Stage 3 logs before any GPU spend. The costing also needs redoing: the minimal plan already exceeds the unallocated budget. The safest primary is aware against plain blind at a common threshold, on states selected before treatment, with existence-blind kept as a diagnostic.
