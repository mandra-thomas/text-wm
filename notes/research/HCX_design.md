# HCX: what the task line does to actions that work, over complete admissible-action sets at natural ALFWorld states

**Status (2026-12-15).** Pre-specification, revised after an independent review in two passes
(`review_HCX_2026-12-15.md`, saved verbatim; answers in section 13) and before any score was opened. Scoring was tagged first (`research-HCX-scoring-frozen-2026-12-15`, commit
`00eca39`) because it does not depend on the analysis; the scores are sealed and nobody has opened them. This note, the
analysis code (`wf/research/hcx/`, `scripts/research/hcx_analyse.py`) and the power file (`hcx_power.json`) are
committed and tagged (`research-HCX-analysis-frozen-*`) before they are opened; the analysis script refuses to run unless
the code, this note and the data files equal that tag. HCX is a new study with
the scorer and states file of the harm-causal item C design; what changed and why is in `HCX_deviation.md`.

**What had been read before this was written.** The archived yes/no scores of the agent's own candidates and the
harm-causal results computed from them (items A and B), natcons' results, and, as reported by the session lead, the LS
and PA-SB finding that most of the goal contrast is a mismatched line lowering predicted success. That last finding is
why the first primary test below was put first. 8,378 of the 77,612 actions analysed here are such archived candidates;
the primary tests therefore use only newly scored ones (69,234; 68,803 in the states kept below).

## 1. Question

At each state an ALFWorld agent reached, the game offers about 26 admissible actions. Every one of them works: in the
archive, all 8,389 labelled candidates on the admissible list succeeded and all 1,804 off it failed. A world model asked
"will this action succeed?" should say yes to each, whatever the task. We ask whether showing the task line lowers the
predicted success of the steps the agent needs, whether it lowers them more than the state's other actions, and whether
that changes a decision.

This study does **not** address predictions that should be "no". It adds no failing action, so it cannot repair natcons'
shortage of settled-failing decisions (section 2).

## 2. Why pivotal decisions were rare in natcons (CPU, archived scores, post hoc, descriptive)

`scripts/research/hcx_rarity.py`, output `hcx_analysis/hcx_rarity.json`, natcons' frozen labels, rule and thresholds.

**Natural exposure, as a chain.** Of 2,973 states (22.2 per episode), 129 (4.3%, in 22 of 134 games, 0.96 per episode)
have a settled-failing goal-object action among the agent's proposals. Accepting it would change the executed action in
40 to 63 of these; elsewhere an earlier proposal is accepted first. Then the blind prompt must reject it, or there is
nothing left to add, and the shift must be large enough to cross the threshold.

| World model | Proposal present (states) | Would change the action | and blind rejects | and aware accepts | Aware accepts, best single threshold |
|---|---|---|---|---|---|
| Qwen3-8B | 129 | 42 | 18 | 11 | 15 |
| OLMo-2-7B | 129 | 46 | 25 | 2 | 4 |
| Llama-3.1-8B | 129 | 42 | 0 | 0 | 17 |
| Mistral-7B | 129 | 63 | 51 | 11 | 12 |
| Qwen3.5-9B | 129 | 41 | 3 | 3 | 9 |
| Qwen3.8-27B | 129 | 40 | 1 | 1 | 7 |
| Gemma-4-31B | 129 | 43 | 2 | 2 | 8 |

*The proposal set is the main cause, for every model.* It removes 96% of states before any world model is asked. All 129
states come after the goal object has been seen; none of the 2,136 search states (72%) has such a proposal. This is also
the state mix: in the 837 later states the rate is 15.4%, so an agent that was always in that phase would meet 3.4 such
states per episode instead of 0.96. *The threshold is the second cause for four models* (Llama, Qwen3.5, Qwen3.8, Gemma):
at natcons' common threshold the blind prompt already accepts nearly all of these proposals. But the last column shows
that it is not the main one: even the best single threshold for each model, chosen with hindsight, gives 4 to 17 changed
decisions, at most 0.13 per episode. *A shift too small to cross* matters for OLMo-2 (median −0.16 nats against 0.69
needed) and Mistral (0.63 against 1.75), less for Qwen3-8B (1.72 against 2.06).

*More episodes would not fix it.* At the natural rate of 17 to 26 distinct pivotal decisions per 134 games, the 373 that
natcons needed would take about 1,900 to 2,900 games.

**Constructed exposure, kept apart.** Where natcons inserted a settled-failing take at the 972 arrivals, the blind prompt
rejected 851 to 957 of them and the aware prompt then accepted 17 (Qwen3.8) to 543 (Llama). The shift is able to change
decisions when such a decision is put in front of the rule. This says nothing about how often that happens.

## 3. Materials

**States and actions.** The 2,973 natural states of the with-list Qwen3-8B agent in 134 games; every admissible action
except `help`. 25 states are dropped before any score is read: no admissible action there lies on the oracle's plan,
because the oracle assumed the hand could be emptied at a place where the game does not offer it. 2,948 states remain.

**State after an action nobody tried** (`wf/research/hcx/transition.py`). Computed from the action text and the current
state alone. Checked against the state read off the game's reply (location, hand, opened receptacles, lamp, every
object's place and treatment, and the cost-to-go): it agrees on all 8,389 working labelled candidates, all 2,211 working
actions inside the histories, and all 19,510 working actions of Option C's 1,063 episodes, whose replies were never used
to build the oracle (`hcx_analysis/hcx_transition_validation.json`).

**Usefulness without hindsight** (`wf/research/hcx/belief.py`). The earlier label called an action useful if it lay on a
shortest plan that knows where everything is. Here the reference knows only what the history and the admissible list
show. Unseen receptacles hold the needed object with a probability taken from the 3,551 solvable *training* games, by
object and receptacle type. The search visits receptacles in order of probability per action, which is the optimal order
when one object is missing (checked against enumeration in the tests); for two missing things it is an approximation.
With $V$ the expected remaining cost, the *gain* of an action $a$ in state $s$ is

$$
G(s, a) = V(s) - \mathbb{E}\left[ V(s'_a) \right],
$$

where the expectation is over what the action would reveal. An action is **useful** if its gain is within 0.05 actions of
the state's best. The two references differ: at 593 of the 2,221 states where something is still missing, none of
the useful actions is on the hindsight plan. Results with the hindsight label are secondary.

**Roles** (from the text only, as in harm-causal): goal-object actions, target or tool actions, information gathering,
other intermediates, other objects. A *useful step* below is a useful action that does not name the goal object.

**Readout.** Log-odds of "Yes" over "No", with the task line (*aware*) and with no task line at all (*blind*). These two
cannot say whether a shift comes from this goal or from any task line. A third prompt, whose task line names another
object (*swapped*), is a separate later job; section 12 fixes how it is read and what stays open without it.

## 4. Primary family (nats, per model, Holm over four)

All four use newly scored actions only and compare actions of the same state. Each state counts once; whole games are
resampled (2,000 draws, 95% and 90% intervals). The same estimates with the archived actions added are reported beside
them.

With $\delta(s,a) = L_{\text{aware}} - L_{\text{blind}}$, and $\bar\delta_U$ and $\bar\delta_O$ the state's mean shift over
its useful steps and over all its other admissible actions:

$$
\underbrace{\bar\delta_U}_{\text{S1}} = \underbrace{\bar\delta_O}_{\text{uniform part}} + \underbrace{\left( \bar\delta_U - \bar\delta_O \right)}_{\text{specific part}} .
$$

1. **S1**: the mean shift on useful steps. Reported with the split above, which is arithmetic and names no cause.
2. **R1**: shift on useful steps minus shift on the other non-goal actions.
3. **R2**: shift on information-gathering actions minus shift on other intermediates.
4. **R3**: shift on goal-object actions of no use (gain at most 0) minus shift on useful steps.

**Readings.** A *drop* or *rise* needs Holm p at most 0.05. Its size is then given against 0.5 nats: *beyond*, *below*, or
*not settled* (90% interval). Without a rejection: *no shift detected, inside 0.5 nats*, or *not determined*. Fewer than
100 states: *not assessable*. The 0.5 nats are kept for comparability with the harm-causal plan only. They are **not** a
bound below which a shift is harmless, and no shift is called negligible: near the threshold a uniform drop of about 0.3
nats already costs 4 to 6 points of acceptance (section 8). Whether a drop matters is read in section 5.

**What R1, R2 and R3 may be called.** The unmatched contrasts above are the tests. They answer what happened to these sets
of actions as they occur, which is what a planner meets, and they need no model of the scores. But the sets differ in
other ways, so a rejection carries the name "useful steps", "information gathering" or "goal tilt" only if matched
versions support it:

- *Same verb* (R1, R2). 5,892 of the 6,231 useful steps (95%) are "go to" actions, while the comparison sets also hold
  examine, look, inventory, take and close. R1 and R2 are repeated within "go to" actions.
- *Same score level* (R1, R2, R3). Useless goal actions start far lower than useful steps in the archive (blind means
  −0.42 against 3.58 for Llama, 3.50 against 6.79 for Mistral), so a mere compression of all scores would give a
  positive R3. Each contrast is repeated with the level held equal by a within-state straight-line adjustment, once on the
  blind score and once on the mean of the two scores. The two err in opposite directions when scores are noisy, so both
  are required.

- *Useful steps left out* (R2). Most useful steps are information-gathering actions, so a drop on useful steps alone leaks
  into R2. R2 is repeated without useful steps in either class.
- *Other actions that are not "go to"* (R3). Goal actions are never "go to" and useful steps nearly always are, so a drop
  on "go to" alone gives a positive R3 though no goal action moved. Useless goal actions are therefore also compared
  with the state's other actions that are not useful, not on the goal object and not "go to".
- *Own shift* (R1, R2). "Lowered" needs the set's own mean shift to fall, not only the comparison actions to rise.

A matched version *supports* the name if it has the same sign, its 95% interval excludes zero, and it keeps at least half
the unmatched size (the own shift needs only the first two). Every one that applies must support it. If one fails, the
sentence says what may explain the contrast and claims no name. Every sentence about a shift gives the size. There is a
second route to "goal tilt", through the second job (section 12). These conditions can only withhold a name. They cost
power: in the reviewer's simulations Llama's main run alone named a true goal rise of 1.5 nats in only 3 of 6 data sets
(in ours, with a simpler model of the scores, in 12 of 12), so a missing name is not evidence that there is no tilt.

## 5. Decision family (per model, Holm over three, complete action sets)

A drop common to all of a state's actions is invisible to a planner that ranks them and visible to a verifier with a
threshold, so the two are read separately.

- **D1, ranking against the average other action.** The share of pairs (useful step, other action) of a state in which the
  useful step scores higher, with minus without the task line. A uniform drop gives exactly zero.
- **DG, ranking against goal actions of no use.** The same share with only those actions as the comparison (411 states).
  They are 1.6% of all actions, so D1 hardly sees them.
- **D2, acceptance.** The share of useful steps accepted at the archived common threshold (2.0 for Llama, 5.125 for
  Mistral), with minus without the task line; split into what the uniform part alone would cause and the rest.

**The 5 points.** About 20 states per episode have a useful step, so a loss of 5 points of acceptance is one more needed
step refused per episode. For D1, with 24 other actions per state, 5 points is about one more action ranked above the
useful step. DG uses the same margin for comparability. Only an effect beyond 5 points counts as decision harm. A
significant loss that is not shown to exceed it is reported as *a loss, not shown to exceed 5 points*, and only if its 95%
interval lies wholly beyond the more extreme of the two values simulated without any mean shift (section 8), because those
values, not zero, are what to expect when the line pushes in no direction; otherwise it is *not determined*. One inside 5
points is not read as harm.

**Complete sets.** At 619 of the 2,948 states the archive lacks the aware score of the agent's single candidate. The second
job supplies it. With that job all states count, and that is the main version of this family. Its scores are used only if
its own engineering gate passed and its blind scores of these actions match the archived ones (median 0.05, 95th
percentile 0.5 nats). Otherwise, or without that job, states with a missing score are left out of D1, DG, D2 and the
planners (2,329 remain), and the report says so.

**Reading table.** The code writes the reading; every combination has one (`main_row` in `wf/research/hcx/analysis.py`). It
joins one clause per column:

| Result | S1 | D2, fixed threshold | D1 and DG, each |
|---|---|---|---|
| significant and negative | the line lowers useful steps (with size) | beyond 5 points: refuses more useful steps; else: refuses more, size open | beyond 5 points: ranked lower; else: ranked lower, size open |
| significant and positive | the line raises them: the suppression account fails | accepts more (beyond, or size open) | ranked higher (beyond, or size open) |
| inside the margin | not significant: no shift detected, inside 0.5 nats | changes by less than 5 points, not harm | changes by less than 5 points |
| none of these | not determined | not determined | not determined |
| under 100 states | not assessable | not assessable | not assessable |

For D1, DG and D2, "inside the margin" goes before significance. Three more sentences follow, for R1, R2 and R3, by the
naming rule of section 4. "A ranking planner is not harmed" may be said only if both D1 and DG are inside 5 points.

## 6. Secondary: planners choosing among all admissible actions

No p-value here is adjusted and none decides a reading. Regret is in actions per episode against the reference without
hindsight (hindsight regret beside it). Rules: least expected cost (largest probability times gain); accepted action of
largest gain, else the highest-scored one, at the common threshold and at log-odds 0; highest score.

Predictors: *ordinary* (aware), *neutral* (blind), *selectively corrected* (aware on goal-object actions, blind on all
others), *injected* (blind plus the mean shift of the action's role, estimated on the other half of the games, at doses
0.5 to 2), *sham-injected* (the same values dealt to the state's actions at random), *oracle* (yes to everything), and the
oracle with the injection. The ordinary predictor has its own sham: the blind scores plus the state's own shifts dealt at
random. That sham is descriptive only: dealing shifts at random breaks their link with the blind score, so it is not a clean
noise benchmark.

Two limits are known in advance. (i) The least-expected-cost planner knows every action's value, so its regret is close
to zero for any scores, and "no difference" on it would be no evidence. (ii) The thresholded planner's regret goes up
with noise alone, even if the mean shift is zero, so it is not read against zero.

## 7. Gates (before any shift is computed)

- **G0** the scorer's engineering gate passed.
- **G1** all 2,973 states done and at least 99% of the new actions scored under both prompts.
- **G2** reproducibility, unchanged from item C: on the rescored archived candidates, per prompt, median absolute
  difference at most 0.05 nats and 95th percentile at most 0.5, on at least 500 pairs.

If one fails the model is *not assessable*, the gate record is written and no shift is computed. Feasibility
discrimination cannot be a gate here, because no action fails; the archived values (area under the curve, blind: 0.74
for Llama, 0.78 for Mistral) say these are mediocre judges of feasibility.

**Numerics.** One unpadded sequence at a time, as in the archive, which fixes the path for both prompts. The answer logits
are not recomputed in 32-bit precision, unlike the sprint's default, because compatibility with the archived scores comes
first. Scores therefore move in steps of an eighth of a nat. The noise bound is the A40 and H200 difference (median
0.125, largest 0.5 nats), which is small against a margin of 0.5 on means of thousands of actions.

## 8. Power, by simulation before any new score was opened

`scripts/research/hcx_power.py`, output `hcx_power.json`; 40 simulated data sets per model and scenario, rerun with the
revised analysis. Blind scores and shifts of the unscored actions are drawn from a model fitted to 7,690 archived scored
candidates per model: a mean per role and usefulness, random effects of game, state and game by class, and archived
residuals. It assumes that unscored actions behave like the agent's own candidates of the same class.

| Quantity | Half-width of the 90% interval, Llama | Mistral |
|---|---|---|
| S1 (nats) | 0.08 | 0.11 |
| R1 (nats) | 0.06 | 0.07 to 0.08 |
| R2 (nats) | 0.06 | 0.07 |
| R3 (nats; 189 states) | 0.19 to 0.20 | 0.20 |
| D1 (points) | 0.8 to 1.0 | 0.8 to 1.1 |
| DG (points; 411 states) | 1.4 to 2.5 | 2.0 to 2.8 |
| D2 (points) | 1.3 to 1.7 | 1.6 to 2.0 |

*The rival explanations give different readings.* With a uniform drop of the archived size, S1 is a drop in every data
set, while R1 stays inside 0.5 nats and D1 inside 5 points in every one. With useful steps lowered by a further 0.5 nats,
R1 is a drop in every data set and D1 a loss in every one, beyond 5 points in 40 of 40 (Llama) and 33 of 40 (Mistral).

*What variation in the shift does without any mean shift.* Scores are deterministic, so these are real changes of decisions, but
they are not an effect of the task line's direction. Mean estimates in points:

| | Llama, archived noise | Llama, independent noise | Mistral, archived noise | Mistral, independent noise |
|---|---|---|---|---|
| D1 | −0.1 | −2.3 | +1.0 | −1.2 |
| DG | −0.3 | −3.4 | +1.9 | −2.7 |
| D2 | −1.3 | −3.4 | −1.9 | −3.4 |

No loss or gain beyond 5 points was read in any of these 160 data sets. The label for a loss or gain *not shown to exceed 5
points* appeared in at most 3 of 40 for any quantity (before the second review pass: up to 19). Only an effect beyond 5
points counts as harm, and the two no-shift values are printed beside every estimate. The four primary tests reject in at most 5% of them.

*The known-value planner cannot lose much.* Its regret with blind scores is 0.07 and 0.005 actions per episode, and no
scenario moves it by more than 0.10. The thresholded planner's regret rises by 0.2 to 0.8 actions per episode with no mean
shift at all. Both are descriptive.

*What to expect.* If the unscored actions behave like the archived ones: for Llama, S1 about −0.33 nats, D2 about −6.5
points (a loss, beyond 5 points in 21 of 40 data sets), D1 near zero and DG about −9; for Mistral, S1 about −1.33, D2 about
−20, D1 about −2 and DG about −5 (mostly not determined). Most of S1 would be its uniform part. R3 would be about +1.1 and +0.6, but in 78 of 80
data sets the main run alone could not support the name "goal tilt", so that name will probably need T3
from the second job. HCX is mostly a test of whether the candidate-set pattern holds over all the actions on offer; the
most informative surprise would be a D1 beyond 5 points.

## 9. What it cannot show

- Nothing about actions that fail, or about settled-failing goal-object decisions. If the line lowers scores in general,
  a verifier would also refuse more failing actions; that gain is **not measured**, so D2 is a cost, not a net effect.
- D2 holds for a threshold set on blind scores only. A verifier recalibrated with the task line shown could undo a uniform
  drop.
- The 134 games come from four rooms (77, 27, 19 and 11 games). The intervals cover new games in these rooms, not new
  rooms; S1, D1, DG and D2 are given per room.
- The primary tests cover steps the agent did not propose (5,146 of the 6,231 useful steps).
- Without the job of section 12, nothing about whether this object or any task line causes a shift.
- One agent's states, one game family, two models of 7 to 8 billion parameters, read one by one. Decisions are one step at
  fixed states, not a closed loop. Object placement is assumed independent across receptacles. In six states the
  reference counts one goal object twice because it can be taken at two spots.

## 10. Cost and commands

139,718 scores per model. Measured on L40S: 0.0914 s per score for Llama (smoke 7755537), 0.0887 s for Mistral (natcons
7751688): 3.55 and 3.44 hours of scoring, about 3.7 and 3.6 GPU-hours with loading; limit 5:00:00 each. No subsample
and no prefix reuse: a different computation path would have to meet G2, and both other GPU types miss it by the size of
one rounding step.

After `COMPLETE` is written, on the laptop, for each model (results with and without the second job go to separate
folders):

    python scripts/research/hcx_analyse.py --tag <analysis tag> --run <copy of runs/<scoring tag>/main/<model>> \
        [--swap-run <copy of runs/<swap tag>/swapped/<model>>] --model <model> --archive ../text-wm-runs-archive --out notes/research/HCX_analysis

## 11. Closed loop: feasible, not recommended before the deadline

A loop in which the verifier picks among all admissible actions needs no agent model: at each step it scores about 26
actions under one prompt. At 30 steps, 134 games and 0.091 s that is at most 2.7 GPU-hours per arm on L40S, 5.3 for aware
against blind, per model. The compute fits; the code does not exist. The loop needs the live game for its reply text, a
resumable episode runner and its own review, and its result would depend on what the rule does when everything is
rejected. D2 and the thresholded planner already measure the one-step version at no extra cost.

## 12. Added before any score was opened: the swapped-task job and how three prompts are read together

**The job.** Same scorer, same models, same L40S restriction, one more prompt per action: the state's own task line with
its object replaced by the swap object of Stage 1b's seeded per-state rule. The rest of the line (what to do with the
object and where to put it) stays. 2,616 of the 2,973 states, in 125 games, have a swap object; all 61,545 of their new
actions are scored, plus 541 archived candidates for the reproducibility gate. The same job also completes the action
sets (review finding 1): at 620 states the agent had a single candidate, which Stage 1b scored blind but never aware; it
gets its aware and blind scores here, and its swapped score where there is a swap object. It has its own tag and folder, and the two
main jobs are not touched. It starts from a copy of the main run's finished score file: the scorer skips every prompt
already scored with the same hash, so only the missing ones are computed, and any change in the aware or blind prompts
would stop the job. 63,680 scores at 0.0914 s: 1.62 hours, about 1.8 GPU-hours with loading, per model;
limit 2:30:00.

**The split.** For every action, exactly:

$$
\underbrace{L_{\text{aware}} - L_{\text{blind}}}_{\text{total shift}} = \underbrace{\left( L_{\text{swapped}} - L_{\text{blind}} \right)}_{\text{any-task part}} + \underbrace{\left( L_{\text{aware}} - L_{\text{swapped}} \right)}_{\text{this-object part}} .
$$

The *any-task part* is what a task line of the same form naming another object does. The *this-object part* is what naming
this object adds. The two are always reported separately, never as one number or as a ratio. Actions that name the swap
object (95) are left out of all three terms, and all three are computed on the same actions.

**Attribution family** (its own Holm correction over three, margin 0.5 nats, newly scored actions, same estimator):

- **T1**: any-task part of the shift on useful steps (S1).
- **T2**: this-object part of the shift on useful steps.
- **T3**: this-object part of R3 (goal-object actions of no use, minus useful steps).

The main families of sections 4 and 5 are unchanged by this job and are reported whether or not it runs. The same split
of R1, R2, D1 and D2 is reported without a reading of its own.

With $\Delta$ the any-task part minus the this-object part on useful steps (95% interval), the code names the source
(`source_row`); both sizes are always printed:

| Row | Condition, first match | Reading |
|---|---|---|
| not assessable | under 100 states | none |
| both | T1 and T2 both drops | both contribute |
| opposite | one a drop, the other a rise | they work against each other |
| any task | T1 a drop, T2 no significant shift and inside 0.5 nats, difference below zero | stating a task lowers useful steps, whichever object it names |
| this object | T2 a drop, T1 no significant shift and inside 0.5 nats, difference above zero | naming this object lowers them |
| one shown, other open | one a drop, the other not settled | one contributes; the other is open |
| not determined | neither a drop, but their sum is | the source is open |
| nothing to attribute | the sum is not a drop | no source is named |

A drop of any size qualifies if it is significant; it need not exceed 0.5 nats.

**Goal tilt through T3.** R3 may be called a goal tilt if T3 is a rise of at least half of R3 on the same actions, and if
naming the object also raises useless goal actions against the state's other actions that are not "go to" (same rule of
support as in section 4). Otherwise the sentence gives T3 and R3 side by side and claims no tilt, unless the main run's own
route holds. The line `may_be_called` under R3 is set by the same function.

**Matched on what the history shows.** The swap object is already visible in 555 of the 1,902 search states, where the goal
object is not; in 391 of the 714 later states it is the reverse. T2 and T3 therefore mix naming an object with its having
been seen. T1 to T3 are repeated on the states where both or neither were seen (323 and 1,347).

**Selection.** The 357 states without a swap object are a selection by task, not by score: 183 are "mug in coffeemachine"
tasks, and nine games drop out. The attribution holds for tasks with a feasible substitute. S1 is also given on the 357
states from the main run.

**Gates.** The engineering gate; the swapped scores of archived candidates within the same tolerance (median 0.05, 95th
percentile 0.5 nats; 477 such pairs exist per model, at least 200 required); at least 99% coverage. Games were put in a
seeded order, so a job that stops early is read on its finished games if there are at least 60, and labelled so.

**If it does not run in time.** S1, R1, R2, R3, D1 and D2 stand as effects of *showing this task line instead of none*.
It then stays open whether the same would happen with any task, and no sentence may say that the goal, or the goal
object, suppresses useful steps. The archived comparison on the agent's own candidates (any-task part −0.40 nats for
Llama and −1.41 for Mistral on necessary intermediates, this-object part near zero) may be cited as a post hoc hint on
other actions, not as an answer.

**What stays open even if it runs.** The swapped line keeps the task's verb and target, so T1 cannot separate "a task is
stated" from "this treatment or this target is named"; that matters for target and tool actions. Blind has no task line
at all, so the any-task part also contains the effect of one extra sentence. The swap objects were chosen so that none
stood at a receptacle of the agent's own candidates, which is not guaranteed for the other actions.

## 13. Answers to the independent review

Every finding was accepted. The counts behind findings 1, 9 and 10 were recomputed and agree.

1. *Incomplete sets.* The second job now scores the 620 actions; without it those states are left out of the decisions.
2. *No reading for the likely result.* Both tables are exhaustive and made by code; "loss, size open" is its own row, and a
   source can be named for a drop below 0.5 nats.
3. *Margins.* "Negligible" is gone; section 4 says what 0.3 nats costs and section 5 what 5 points mean.
4. *Score level.* Two level-matched versions of R1 to R3; names depend on both, with at least half the size kept.
5. *Verb.* R1 and R2 within "go to"; names depend on it.
6. *Goal attraction.* DG added to the decision family (Holm now over three) and to the table.
7. *D2 and noise.* Described as in section 8; the simulated no-shift values are printed beside each estimate; the random
   sham is descriptive only.
8. *D1 and independent noise.* Simulated as its own scenario.
9. *Limits.* Added to section 9, with per-room estimates.
10. *Swap object seen or not.* Matched version added.
11. *States without a swap object.* S1 reported there; the attribution is limited accordingly.
12. *Two definitions of the uniform part.* One now: the state's other, not useful, actions.
13. *Analysis version.* A frozen tag is required, and the two versions write to separate folders.
14. *One object counted twice in six states.* Stated in section 9.
15. *Mistyped main tag* and 16. *early stop of the main job.* The helper refuses both before queueing; after a resume it
    demands the latest job id.
17. *Header of the job script.* Corrected; the analysis reads main scores from the main folder only.

The review's four misread cases are planted as tests (`tests/research/test_HCX.py`): a 0.4-nat any-task drop, a pure
compression of scores, a drop on "go to" actions, and a drop on everything except goal actions.

### Second pass (6438da5 and 8296a52)

The swap job was confirmed as tagged. Every remaining point was accepted.

- **A. Unchecked fill scores.** Used only after the second job's engineering gate and a comparison with the archived blind
  scores; otherwise those states are left out and the report says so.
- **B. Source named despite a second effect.** "Both" and "opposite" are tested first; a single source needs the other part
  to show no significant shift and to lie inside 0.5 nats.
- **C. Unearned "information gathering".** R2 without useful steps added as a condition; sizes in the naming sentences.
- **D. "Goal tilt" through a small T3.** T3 must be at least half of R3 on the same actions; one function writes both lines.
- *Minor.* The label for a loss of open size is tied to the simulated no-shift values; the 62 swapped scores of fill
  actions at reproducibility states are read; the gate file is on disk before any shift is computed.

*Added in the same commit, after asking the reviewer's question of the other names; not yet reviewed.* A drop on "go to"
alone, or on useful steps alone, still printed "a goal tilt" in 12 of 12 simulated data sets per model; the comparison with
other actions that are not "go to" closes this for R3 and T3. A rise of the comparison actions alone still printed "singles
out useful steps" and "singles out information gathering" in 12 of 12; the own-shift condition brings this to 1 of 12 and 0
of 12.
