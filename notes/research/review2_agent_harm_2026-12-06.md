# Second-round review of the agent-harm design (2026-12-06)

**Reviewed:** `notes/research/agent_harm_design.md` at `f501a6c` (revision 2, branch `research/agent-harm`), against
the two first-round reviews (`review_agent_harm_agents_2026-12-05.md`, `51887ec`; `review_agent_harm_stats_2026-12-05.md`,
`3d717d2`). Also read: `agent_harm_offline_archived_plan.md` with its results, `agent_harm_offline_archived.json`
(numbers re-read from the file and checked against the note's tables) and `scripts/research/agent_harm_offline_archived.py`.
Section 3's table of published systems was checked against the papers and released code (section 2 below). No model
was run and the design was not edited. The reviewer did not take part in the design's development.

**Classes.** *Blocking*: fix before the freeze tag, because otherwise a frozen rule cannot execute or reads the wrong
thing. *Should-fix*: fix before the freeze unless a written reason is given. *Minor*: wording or bookkeeping.

## 0. Verdict

**Ready to freeze after these fixes.** Revision 2 answers the first round faithfully on almost every point:
game-major jobs with pinned hardware and stack, an ordered decision table, exact McNemar with Tango's interval, TOST
at 90%, the SayCan product rule as a primary planner, calibrated contrasts, fitting on the no-list agent's held-out
states, exposure on the no-list none arm, rooms, and a minimal version that fits the calendar. The archived offline
analysis was planned before it was computed, and its numbers reproduce from the JSON.

Three new problems would make frozen rules misfire, and all three are fixes to text:

1. For the calibrated contrasts, the first outcome of the fixed sequence (failing actions) is the quantity that
   calibration equalises by construction, so the sequence will usually stop before testing the outcome the
   discrimination loss actually moves (B1).
2. The pipeline check that licenses reading the aware arms lives in the Tier S job, which is second in the drop order.
   If that job is dropped, the rule "the verdict file must exist before any aware outcome is computed" deadlocks the
   analysis (B2).
3. Holm across members combined with a fixed sequence within each member is not specified precisely enough to
   control the familywise error rate (B3).

The published-systems table can now be filled in (section 2). Its main consequence is a sharper framing: SayCan and
WebDreamer, the two systems Tier R is modelled on, both keep the task out of the world-model call. That makes the
blind arm their published configuration, and the aware arm the configuration of WMA and DreamGym.

## 1. Did revision 2 fix the first-round findings?

The table lists each blocking and should-fix finding from both reviews and whether the revision fixes it. "Yes" means
the text now does what the finding asked; "partly" means a residue remains, described in the finding named in the last
column.

| First-round finding | Fixed? | Residue (this review) |
|---|---|---|
| Agents A1 (planner is not SayCan; "deployed configuration") | yes, with the table now fillable | framing update, S1 |
| Agents B1 (fixed threshold confounds calibration and discrimination) | partly | B1, S3, S4 |
| Agents C1 (gate will remove the roster) | partly: archived gates computed, but the one primary configuration has no evidence on the gate population | S2 |
| Agents A2, A3, A4, B3, B4, B5, C2, C3, D1, D3, D4, D5, E1–E8 | yes | D5's near-threshold share is not reported (M5) |
| Agents B2 (planted comparison; check needs a late-dropped arm) | partly | B2 |
| Agents C4, D2 (success underpowered; S co-primary) | adopted differently, acceptably (fixed sequence, expectation stated) | B1 for the calibrated members |
| Agents C5 (deployability rule) | yes (descriptive label with numbers) | — |
| Stats B1 (pairing, GPU, stack) | yes | R2's sampled replies need the same treatment, S5 |
| Stats B2 (planted check) | partly | B2 |
| Stats B3 (decision table) | yes | — |
| Stats B4 (drop rules) | yes | the pipeline-check interaction, B2 |
| Stats S1 (power at Holm level; gatekeeping) | partly: success figures corrected; the failing-action detectable difference is still at unadjusted α | B3, M4 |
| Stats S2, S3, S5, S6, S8, S9, S10, S11, S14 | yes | — |
| Stats S4 (one secondary; ordered attribution) | yes | — |
| Stats S7 (plan for the yes/no readout; neutral working-acceptance check) | partly: the readout is fixed to observation, so most of S7 lapses; the descriptive any-task check was not added | M6 |
| Stats S12 (costs, minimum study, hard date) | yes; the GPU ledger disagrees between branches | S8 |
| Stats S13 (quantitative criteria) | yes where arms remain; the δ* residual is descriptive | — |

## 2. Published systems: does the world-model or affordance call receive the task?

Each entry was checked against the paper and, where code is released, the code. Line numbers refer to the default
branch of each repository on 2026-12-06 (WebDreamer `e589411`, WMA-Agents `dd89464`, llm-reasoners `f94e5ac`,
llm-mcts `4c886e6`).

| System | World-model or affordance call gets the task? | Evidence | Other components that get the task |
|---|---|---|---|
| SayCan (Ahn et al. 2022) | **No** | The paper factorises the score into an affordance conditioned on the state and the skill text, and a language-model usefulness conditioned on the instruction (equation below). The open-source notebook's `affordance_scoring(options, found_objects, ...)` takes no task; it uses object detection because no trained value function is released. | the language-model usefulness term |
| WebDreamer (Gu et al. 2024) | **No** | `world_model.py` lines 36–37: `state_change_prediction_in_website(self, screenshot, task, action_description, ...)` builds `" Please predict the changes after {}.".format(action_description)`; the `task` argument is passed but never used (same at lines 144–149). The paper writes the simulator as a function of observation and action only (Appendix B.3 prompt). | the scorer (`simulation_scoring.py` line 176, `"User Intent: {intent}"`); in multi-step imagination, the action proposer inside the rollout (`world_model.py` line 82) |
| WMA (Chae et al., ICLR 2025) | **Yes**, in training and inference | Prompt `agent/prompts/jsons/state_prediction/text_only_description_with_tao_format.json`, template `"URL: {url}\n OBJECTIVE: {objective}\n PREVIOUS ACTION: ..."`; `world_model_agent.py` line 269 sets `"objective": intent`; training data built with `OBJECTIVE: {instance['objective']}` (`dataset_construction/src/format_dataset_and_split.py` line 26). | the value model (its prompt also carries `OBJECTIVE`) |
| RAP (Hao et al. 2023), Blocksworld | **No** | `examples/RAP/blocksworld/world_model.py` line 90 formats the update prompt with the block state and the action only; none of the `world_update_*` templates contain the goal. | action-likelihood and self-evaluation rewards (`<goals>` in `search_config.py`), and a programmatic goal check |
| RAP, GSM8K | **Yes** (the question is part of the state) | `examples/RAP/gsm8k/world_model.py` line 77 formats `question=self.example` into the prompt. | — |
| LLM-MCTS (Zhao, Lee and Hsu 2023) | **No** for the commonsense belief | `mcts/virtualhome/llm_model.py` line 393: `"Question: What is the most possible position of {object}?\nAnswer: "`, computed once per object and cached, so it cannot depend on the task. | the LLM policy prompt (`llm_policy.py`), a goal-interpretation call, and the goal-reaching reward |
| DreamGym (Chen et al. 2025) | **Yes** (paper; code not released or not found) | Section 4.1.1 and equation 4: the experience model is conditioned on the task instruction "which conditions the experience model on the current goal"; Appendix C.1's annotation prompt contains `Task: {instruction}`. The inference-time prompt is not published. | the same model predicts the reward |

SayCan's selection rule, in the paper's notation, is

$$
\pi^{\ast} = \arg\max_{\pi}\; p(c_\pi \mid s, \ell_\pi)\; p(\ell_\pi \mid i),
$$

where the first factor is the affordance (the probability that skill $\pi$ with text $\ell_\pi$ succeeds from state
$s$) and the second is the language model's probability that the skill is a useful next step for instruction $i$.
The instruction enters only the second factor.

Links: SayCan, https://arxiv.org/abs/2204.01691 and
https://github.com/google-research/google-research/blob/master/saycan/SayCan-Robot-Pick-Place.ipynb ; WebDreamer,
https://arxiv.org/abs/2411.06559 and https://github.com/OSU-NLP-Group/WebDreamer ; WMA,
https://arxiv.org/abs/2410.13232 and https://github.com/kyle8581/WMA-Agents ; RAP, https://arxiv.org/abs/2305.14992
and https://github.com/maitrix-org/llm-reasoners ; LLM-MCTS, https://arxiv.org/abs/2305.14078 and
https://github.com/1989Ryan/llm-mcts ; DreamGym, https://arxiv.org/abs/2511.03773 .

Caveats. WebDreamer's `vwa` and `mind2web-live` experiment branches hold only a README, so the full experiment code
is not public; the released `world_model.py` and the paper agree. The Dreamer-7B model card's prompt also has no task
slot, but it was seen only in a truncated preview (partly verified). SayCan's real-robot value functions are not
released; the "no" rests on the paper's notation and the notebook. DreamGym's "yes" rests on the paper alone.

**What this changes.** The landscape is split, and it is split along the line this study draws. The systems Tier R
imitates (SayCan for R1, WebDreamer for R2) both keep the task out of the world-model call, while giving it to a
separate usefulness or scoring component, exactly as this design does with the policy's usefulness term and R2's
programmatic subgoal value. Their published configuration is therefore the **blind** arm. Systems that train or
prompt a world model with the objective (WMA, DreamGym, and RAP on GSM8K, where the question is the state) correspond
to the **aware** arm. The study's comparison is thus between two published design choices, which is a stronger
framing than either "deployed against safer" or "mistake against deployed" (S1).

## 3. Blocking findings

### B1. In the calibrated contrasts, the first outcome of the fixed sequence is the one calibration equalises

**The problem.** The primary family has three members (R1 as deployed, R1 calibrated, R2 calibrated), and each runs a
fixed sequence: failing actions per episode first, success only if failing actions read harm or help (section 7.2).
For the threshold-calibrated arms (R2 and Tier S), each arm's threshold is set so that it accepts 10% of held-out
history-determined failing goal-object candidates (section 4.5). Both arms are therefore matched on false acceptance
of determined failures, by design. What remains different is how many working candidates each accepts: in the
archived Stage 1b scores the aware verifier accepted 13 to 20 points fewer working goal-object actions at that
matched point. In a loop, that difference shows up as fewer executed working shortcuts, more steps spent by the
policy, and possibly lower success or a lower episode score. It does not show up as more failing planner actions.

So the first outcome of the sequence is, for these members, close to zero by construction (it can move only through
the policy's own failures after the trajectories diverge, or through the shift between held-out and loop
populations). The sequence then stops at row 1 of the decision table ("success: not tested"), and the outcome the
calibrated arm exists to measure is never tested. Section 8's statement that "the calibrated contrasts add failing
actions only through a discrimination loss" has the direction of the mechanism wrong for a false-acceptance-matched
rule. The same applies, more weakly, to R1 calibrated (see S3).

**Fix.** Give the calibrated members a first outcome that the discrimination loss moves. The cleanest choice, which
also serves the as-deployed member, is one count for every member: **planner decision errors per episode**, the
number of executed failing shortcuts plus the number of offered working shortcuts that the planner did not execute,
both labelled from the logged admissible list (the labels already exist for every offered candidate). Under an
as-deployed optimistic shift it rises through the first term; under a matched-point discrimination loss it rises
through the second. Keep failing actions executed per episode as a named descriptive outcome next to it. Re-derive
the ±1.0 margin and the reachability statement for the new count from Stage 3, and add it to the simulation study
(section 7.6). If the count is not adopted, at least make the calibrated members' first outcome the episode score
$S$, and say why.

### B2. The pipeline check can be dropped, and then the rule that depends on it deadlocks

**The problem.** The planted arm runs only in the Tier S job (section 4.6). The drop order removes "Tier S
calibrated pair" first and "Tier S as-deployed pair with planted" second (section 6), so the planted arm is the second
thing to go when time runs short, while the Tier R jobs run. Stage 4 says the pipeline check's "verdict file must
exist before any aware arm's outcome is computed". If the Tier S as-deployed job is dropped, no verdict file can ever
exist and the analysis of every aware contrast, including the primary family, is blocked. No rule covers this. This
is the first-round statistics finding B2 (the check that licenses reading the aware arms is the one most likely to be
dropped) in a new place.

A second, smaller point: the check is statistical (the observed planted-minus-blind increase against an offline
prediction made from the none arm's visits). The planted arm's trajectory differs from the none arm's, so the check
can fail for valid reasons, and its 50% tolerance is loose enough to pass some real bugs.

**Fix.**
1. Make the primary pipeline check an **exact invariant** that needs no prediction. At every step of the planted
   episode, the executed decision must equal the Tier S rule applied to the logged blind scores plus $\hat\delta$ on
   goal-object candidates. Add a second exact check for each Tier R arm: at every step, the executed decision must
   equal the logged argmax of the logged usefulness and affordance (R1) or of the logged values (R2). These checks
   catch the plumbing errors the planted arm was meant to catch, cost nothing and cannot be dropped.
2. Keep the prediction comparison as a descriptive check, reported but never gating.
3. If the planted arm is kept as a gate, move "Tier S blind and planted" to the first-submitted job and to the bottom
   of the drop order, and write the rule for its absence: "pipeline check not run", with the aware contrasts computed
   and labelled so.

### B3. Holm across members with a fixed sequence inside each member is under-specified

**The problem.** Section 7.2 says: within each member, failing actions first, success only if failing actions read
harm or help; "Holm is applied across the members at each step of the sequence". The natural reading (Holm on the
three failing-action hypotheses at α, then Holm at α on the success hypotheses of the members that passed) does not
control the familywise error rate in general. Example: one member's failing-action hypothesis is strongly false and
is rejected, its success hypothesis is true, and the other two members' hypotheses are true. Step 1 spends up to α
across the failing hypotheses, and step 2 then tests the true success hypothesis at the full α, so the familywise
error can approach $2\alpha$.

**Fix.** Write the procedure as a graphical multiple-testing procedure (Bretz, Maurer, Brannath and Posch, 2009),
which is exact and simple here. Give each failing-action hypothesis initial weight 1/3. When a member's failing-action
hypothesis is rejected, pass its whole local level to that member's success hypothesis. When a success hypothesis is
rejected, pass its level in equal parts to the remaining failing-action hypotheses (or to the other members' success
hypotheses, if their failing-action hypotheses are already rejected). With one member, this reduces to the plain fixed
sequence at α. Implement it in `AH_analysis.py`, and add the configuration in the example above to the simulation
study's familywise-error check. Apply the same graph, with its own α, to the secondary Tier S family.

## 4. Should-fix findings

### S1. Reframe the aware and blind arms using the verified table

Section 3 still reads "to be verified" for five systems, and sections 1 and 9 describe the aware arm only as "what a
system that passes the agent's full context does". Fill section 3 from section 2 of this review (the table and the
caveats), and state in section 1 that the comparison is between the SayCan/WebDreamer choice (task-free world-model
call, task given to a separate usefulness or scoring component; this design's blind arm) and the WMA/DreamGym choice
(task-conditioned world model; the aware arm). Note that in WebDreamer's released code the task is passed into the
world-model function and not used, so the design choice there is visible in code rather than only in the paper.

### S2. The only primary configuration has no evidence on the gate's population, and its basis is in another format

The minimal version runs one world model, Qwen3-8B with the observation readout in **plain text** (section 4.3). The
justification given is an AUC of 0.87 from Option C, which was the **chat** format with the empty think block, on
the with-list agent's **proposals**, with "failing" meaning any failure. The archived analysis shows that on
history-determined goal-object failures (the gate's population) every configuration scored so far had a blind AUC of
0.55 to 0.67, and the plain-text step-0 rescoring in Option C accepted 62.7% of failing step-0 candidates task-blind.
So whether the one primary configuration passes G1 is genuinely unknown, and a failure leaves the minimal version with
no loop after the smoke, Stage 3 and Stage 2 have been paid for. The first-round finding C1 asked for exactly this to
be known before the freeze.

**Fix.** Before the freeze, score Qwen3-8B, plain text, observation readout, blind and aware, on the shortcut
candidates the dry run already builds at D's 2,973 archived states (strict, hands-free), labelled from D's replay
labels. That is a few thousand prompts, well under one GPU-hour on an L40S. Report the blind AUC and the
working-acceptance at 10% false acceptance as a provisional gate on the closest available population, labelled
exploratory, and commit the plan before the score as the offline plan did. Also write the fallback now: if Qwen fails
G1 at Stage 2, either the loop is not run and Stages 2 and 3 are reported alone, or a named second model (Gemma-2-9B,
yes/no, already in the roster) becomes primary. Choose one before the freeze.

### S3. R1's calibration is pooled over all skills, so "harm that no tuning removes" overstates what it shows

R1's recalibration fits one slope and one intercept per arm on held-out candidates of **all skills** (section 4.5).
Most of those are the policy's own proposals (`go to`, `open`), which do not act on the goal object. A task effect that
shifts only goal-object candidates cannot be removed by a single pooled logistic recalibration; much of it survives.
The R1 calibrated contrast therefore measures "harm that survives one global recalibration", not "the discrimination
loss". By contrast, R2 and Tier S calibrate on the goal-object population. The two calibrated contrasts are not the
same quantity.

**Fix.** Either fit R1's recalibration on goal-object shortcut candidates only (as R2 and S are), applying it to those
and leaving other skills at their raw score, or keep the pooled fit and reword sections 1, 4.5 and 9: "per-arm global
recalibration, which removes a uniform shift of all scores but not a shift specific to goal-object actions". The first
option makes the three calibrated contrasts comparable and is the one I recommend.

### S4. R2's calibrated rule is not at a matched operating point, it nearly duplicates Tier S calibrated, and the minimal version runs the less representative R2 pair

Three linked problems.

First, in the calibrated R2 arms a candidate is predicted to succeed only if its greedy generation does not begin
with "Nothing happens" **and** its first-token score exceeds the arm's threshold (section 5.2). The threshold is set so
the first-token rule alone accepts 10% of held-out determined failures. The conjunction accepts at most that, and by
an amount that depends on the arm's generation, so the two arms are no longer matched.

Second, a greedy generation begins with "Nothing" roughly when "Nothing" is the most probable first token, which is
almost the same event as a low first-token score. With a calibrated threshold, the conjunction reduces in practice to
the threshold on the first-token score, and a non-"Nothing" generation for a shortcut almost always "completes the
subgoal" ("You pick up the apple 1 ..."). R2 calibrated then makes nearly the same decisions as Tier S calibrated,
apart from the policy's sampled candidates.

Third, by section 2, R2's **as-deployed** blind arm is WebDreamer's configuration (task-free simulation, task-aware
scoring), and its aware arm is WMA's. That pair is the most representative contrast in the study, yet the minimal
version runs only the calibrated R2 pair, which corresponds to no published imagination planner.

**Fix.** In the minimal version, run R2 **as deployed** (blind and aware, generation only, no threshold), gated by G1's
balanced-accuracy rule for the binary generative readout. Pre-state: if the generative readout fails that gate, R2
calibrated runs instead, with the threshold set on the joint rule (so that the generated-and-scored rule accepts 10%
of held-out determined failures). In Stage 2, report how often R2 calibrated and Tier S calibrated choose different
actions at the none-arm states, so the overlap is visible.

### S5. R2's sampled replies need a seeded cache, or the shared-prefix gate fails

R2 samples k = 3 policy replies per step at temperature 0.7. The integrity gate "the arms of a game have identical
policy replies up to their first differing decision" holds only if the samples at identical policy prompts are
identical across arms. State that sampled replies are cached by policy-prompt hash with a per-request seed derived
from the game and prompt hash, that the cache is shared by the arms of a game, and that the A/A check includes one R2
episode. Without this, the gate on the analysis blocks every R2 contrast.

### S6. R1's usefulness term needs an exact definition

"The policy's own probability of the skill's action string given its prompt" leaves open: whether the score is of
`Action: <a>` immediately after the prompt or after the policy's greedy thought (the ReAct reply format carries a
thought line before the action); whether it is a sum or a length-normalised mean of token log-probabilities (instance
and receptacle numbers make shortcut strings longer than many policy proposals); and how a malformed greedy proposal
(13% of no-list replies in D) is scored by the world model. Each choice moves which skill wins. Fix all three in
section 5.1 and add a unit test. Since the policy's greedy proposal has, nearly by definition, the highest usefulness,
also have Stage 2 report how often R1's argmax differs from the greedy proposal at the none-arm states (blind and aware
separately). If that rate is a few percent, R1 as deployed is close to the policy alone, and its contrast will read
"no reliable difference" for lack of exposure. That is worth knowing before Stage 4, and it is a blind-arm statistic,
so reading it does not leak the contrast.

### S7. Section 1 states a discrimination loss in ALFWorld that the project's corrected audit no longer supports

Section 1 says the effect "lowers the model's discrimination between working and failing actions". The corrected
course note (`exploratory_results.md` §1, and `research/generalization` `86363f6`) says failure-specificity is not
identified in ALFWorld: the AUC fall is against unmatched successes, and on 37 matched successes the effect is as
large as on failures. The archived Stage 1b analysis in this branch does show a discrimination loss on the agent's
goal-object candidates under the yes/no readout, but against near-chance blind AUCs (0.55 to 0.67), and for Llama and
Mistral much of it is reproduced by the neutral task line (Llama: aware minus neutral −0.053, interval −0.115 to
0.014, against aware minus blind −0.144). Reword section 1 accordingly: the loss is shown on Stage 1b's goal-object
candidates under yes/no, partly an any-task-line effect, and is being tested on matched items in the cross-environment
study's X1.

### S8. Implementation and GPU ledger need a slip rule and one shared figure

The minimal version still needs the belief tracker, three planners, usefulness scoring, generation, two kinds of
calibration, matched-state scoring, gates, the analysis and the simulation study, implemented and tested by
9 December. Add a dated, outcome-free slip rule decided before any data: if R2's generation path has not passed its
unit tests and the cache-replay check by 8 December 18:00, R2 is removed before the freeze and the primary family has
two members. Separately, this note puts post-course GPU use at about 54 GPU-hours; `training_origin_design.md` §7 on
`research/generalization` puts it at about 46 and lists this study at 19 to 48. With this study's minimal version
(central 24) and the generalization items approved there (17 to 19.5), the total passes the 100 GPU-hour guideline.
Keep one ledger (one file, one branch) and cite it from both notes; the user's budget decision should be made against
that one figure.

## 5. Minor findings

- **M1.** "Option C ... the effect is close to a uniform shift (AUC change within ±0.03)" (section 1). In nats it is
  not: the observation readout's shift was +5.33 on failing and +2.94 on working goal-object proposals. Say
  "rank-preserving" instead.
- **M2.** The "predicted effects" bullet sits under Stage 3, but it needs Stage 2's flip rates. Move it to the end of
  Stage 2.
- **M3.** G2's failure consequence is implicit (jobs exit). Say what is then reported (Stages 2 and 3 alone).
- **M4.** Section 8's detectable difference of 1.2 failing actions per episode is at unadjusted α; at the Holm level
  of the first member (two-sided 0.05/3) the multiplier is about 3.24, giving about 1.36. Recompute after B1's change
  of first outcome.
- **M5.** The first round's D5 asked for the share of decisions within 1/8 nat of the threshold; add it to the
  descriptive outcomes for Tier S and R2 calibrated.
- **M6.** The statistics review's S7 asked for a descriptive any-task check (blind and neutral working-acceptance);
  matched-state neutral scoring already produces it, so list it among the outcomes.
- **M7.** Section 1's three-model AUC change includes Qwen3-8B with the chat think block; the loop uses plain text.
  Mark the format in the sentence.
- **M8.** The trained world model (offline only) is listed with "A's transcript format". State how the blind prompt is
  formed in that format (which line is removed), so its aware-minus-blind AUC is defined.

## 6. Summary of required changes

Blocking: make the first outcome of every primary member a count that the discrimination loss moves (planner decision
errors per episode), or at least $S$ for the calibrated members (B1); replace the droppable statistical pipeline gate
with exact per-step decision invariants, and write the rule for an absent planted arm (B2); specify the
multiple-testing procedure as a graph with weights and propagation, and simulate its familywise error (B3).

Should-fix: fill section 3 and reframe blind as the SayCan and WebDreamer configuration and aware as the WMA and
DreamGym configuration (S1); a sub-GPU-hour provisional gate for the plain-text Qwen observation readout and a named
fallback (S2); calibrate R1 on goal-object candidates (S3); run R2 as deployed in the minimal version, with calibrated
R2 as the pre-stated fallback (S4); seeded sample cache for R2 (S5); define the usefulness term (S6); correct the
discrimination claim in section 1 (S7); a dated slip rule and one GPU ledger (S8).
