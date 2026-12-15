# HCX: what the task line does to actions that work, over complete admissible-action sets at natural ALFWorld states

**Status (2026-12-15).** Pre-specification. Scoring was tagged first (`research-HCX-scoring-frozen-2026-12-15`, commit
`00eca39`) because it does not depend on the analysis; the scores are sealed and nobody has opened them. This note, the
analysis code (`wf/research/hcx/`, `scripts/research/hcx_analyse.py`) and the power file (`hcx_power.json`) are
committed before they are opened, and the analysis script refuses to run on uncommitted code. HCX is a new study with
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

## 4. Primary family (nats, per model, Holm over four, margin 0.5 nats)

All four use newly scored actions only and compare actions of the same state. Each state counts once; whole games are
resampled (2,000 draws, 95% and 90% intervals). The same estimates on complete sets are reported beside them.

With $\delta(s,a) = L_{\text{aware}} - L_{\text{blind}}$, and $\bar\delta_U$ and $\bar\delta_O$ the state's mean shift over
its useful steps and over all its other admissible actions:

$$
\underbrace{\bar\delta_U}_{\text{S1}} = \underbrace{\bar\delta_O}_{\text{uniform part}} + \underbrace{\left( \bar\delta_U - \bar\delta_O \right)}_{\text{specific part}} .
$$

1. **S1, suppression of useful steps**: the mean shift on useful steps. Reported with the split above.
2. **R1, suppression beyond the other steps**: shift on useful steps minus shift on the other non-goal actions.
3. **R2, discouraged information gathering**: shift on information-gathering actions minus shift on other intermediates.
4. **R3, premature goal actions**: shift on goal-object actions of no use (gain at most 0) minus shift on useful steps.

Readings are harm-causal's: *difference* if Holm p is at most 0.05 (beyond the margin, or negligible, by the 90%
interval), *no difference* if the 90% interval lies inside the margin, otherwise *not determined*. A contrast with fewer
than 100 states is *not assessable*. Shifts in probability are reported beside every one.

## 5. Decision family (per model, Holm over two)

A drop common to all of a state's actions is invisible to a planner that ranks them and visible to a verifier with a
threshold, so the two are read separately, on complete sets.

- **D1, ranking.** The share of pairs (useful step, other action) of a state in which the useful step scores higher, with
  minus without the task line. Negative: the task line puts useful steps below other actions. A uniform drop gives
  exactly zero. Margin 5 points.
- **D2, veto.** The share of useful steps accepted at the archived common threshold (2.0 for Llama, 5.125 for Mistral),
  with minus without the task line. Split into the part a uniform drop alone would cause and the rest. Margin 5 points.

Score noise alone moves both a little (section 8), so a *difference* smaller than the margin is reported but is **not**
read as a changed decision; only an effect beyond the margin counts as decision harm.

**What each pattern would mean** ("negative" for D1 and D2 means beyond the margin).

| S1 | D1 | D2 | Reading |
|---|---|---|---|
| negative | no difference | negative | a general drop: harms a thresholded verifier, not a ranking planner |
| negative | negative | negative | useful steps are singled out: harms both |
| no difference | no difference | no difference | no suppression of useful steps at natural states beyond the margins, for this model |
| positive | any | any | the line raises true statements: the suppression account fails here |
| any not determined | | | stated as such; no claim |

## 6. Secondary: planners choosing among all admissible actions

No p-value here is adjusted and none decides a reading. Regret is in actions per episode against the reference without
hindsight (hindsight regret beside it). Rules: least expected cost (largest probability times gain); accepted action of
largest gain, else the highest-scored one, at the common threshold and at log-odds 0; highest score.

Predictors: *ordinary* (aware), *neutral* (blind), *selectively corrected* (aware on goal-object actions, blind on all
others), *injected* (blind plus the mean shift of the action's role, estimated on the other half of the games, at doses
0.5 to 2), *sham-injected* (the same values dealt to the state's actions at random), *oracle* (yes to everything), and the
oracle with the injection. The ordinary predictor has its own sham: the blind scores plus the state's own shifts dealt at
random.

Two limits are known in advance. (i) The least-expected-cost planner knows every action's value, so its regret is close
to zero for any scores, and "no difference" on it would be no evidence. (ii) The thresholded planner's regret goes up
with noise alone, even if the mean shift is zero, so it is read against its sham, not against zero.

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

`scripts/research/hcx_power.py`, output `hcx_power.json`; 40 simulated data sets per model and scenario. Blind scores and
shifts of the unscored actions are drawn from a model fitted to 7,690 archived scored candidates per model: a mean per
role and usefulness, random effects of game, state and game by class, and archived residuals. The whole analysis then
runs on each data set. It assumes that unscored actions behave like the agent's own candidates of the same class.

| Quantity | Half-width of the 90% interval, Llama | Mistral |
|---|---|---|
| S1 (nats) | 0.08 | 0.11 |
| R1 (nats) | 0.06 | 0.07 |
| R2 (nats) | 0.06 | 0.07 |
| R3 (nats; 189 states) | 0.20 | 0.20 |
| D1 (points) | 1.0 | 0.9 to 1.1 |
| D2 (points) | 1.4 to 1.7 | 1.7 to 2.0 |

All are small against their margins, so the decision contrast would **not** be undetermined this time: every state
informs it, not only the few with a failing proposal.

*The rival explanations give different readings.* With a uniform drop of the archived size, S1 is negative in every data
set while R1 and D1 stay inside their margins in every one. With useful steps lowered by a further 0.5 nats, R1 rejects
in every data set and D1 is negative in every one, beyond its margin in 40 of 40 for Llama and 33 of 40 for Mistral.

*What noise alone does.* With no mean shift, the four primary tests reject in 0 to 2.5% of data sets. D2 does not behave
as well: it averages 1 to 2 points below zero and rejects in 28% (Llama) and 40% (Mistral), never beyond the margin.
D1 is off by at most 1 point. Hence the rule in section 5. The thresholded planner's regret averages +0.23 and +0.82
actions per episode from noise alone, and its sham does not fully absorb this for Mistral (+0.21; +0.54 under a uniform
drop), so both are descriptive.

*The known-value planner cannot lose much.* Its regret with blind scores is 0.07 and 0.005 actions per episode, and no
scenario moves it by more than 0.10.

*What to expect.* If the unscored actions behave like the archived ones, S1 would be about −0.33 nats for Llama
(negligible by the margin) and −1.33 for Mistral, nearly all of it uniform, with D1 near zero, D2 about −6 and −20
points, and R3 about +1.1 and +0.6. HCX is then mostly a test of whether the candidate-set pattern holds over all the
actions on offer. Its most informative outcomes would be a departure from this, above all a D1 beyond the margin.

## 9. What it cannot show

Nothing about actions that fail, or about settled-failing goal-object decisions. Without the job of section 12, nothing
about whether this object or any task line causes a shift. One agent's states, one game family, two 7 to 8 billion parameter models, read one by one.
Decisions are one step at fixed states, not a closed loop. Object placement is assumed independent across receptacles.

## 10. Cost and commands

139,718 scores per model. Measured on L40S: 0.0914 s per score for Llama (smoke 7755537), 0.0887 s for Mistral (natcons
7751688): 3.55 and 3.44 hours of scoring, about 3.7 and 3.6 GPU-hours with loading; limit 5:00:00 each. No subsample
and no prefix reuse: a different computation path would have to meet G2, and both other GPU types miss it by the size of
one rounding step.

After `COMPLETE` is written, on the laptop, for each model:

    python scripts/research/hcx_analyse.py --run <copy of runs/<tag>/main/<model>> --model <model> \
        --archive ../text-wm-runs-archive --out notes/research/HCX_analysis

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

| T1 | T2 | Reading of a negative S1 |
|---|---|---|
| negative beyond the margin | no difference | stating a task lowers useful steps, whichever object it names |
| no difference | negative beyond the margin | naming this object lowers them |
| negative | negative | both contribute; sizes reported side by side |
| anything else | | source not determined |

A positive T3 says that the tilt toward goal-object actions comes from naming the object, not from stating a task.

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
