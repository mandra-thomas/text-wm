# HCX results: what a task line does to the predicted success of useful steps that always work

**Status (2026-12-16).** Pre-specified study, complete. Scoring, second job and analysis were frozen by the tags
`research-HCX-scoring-frozen-2026-12-15`, `research-HCX-swap-frozen-2026-12-15` and `research-HCX-analysis-frozen-2026-12-15`, the last one before any
score was opened. Design: `HCX_design.md`; deviations: `HCX_deviation.md`; review of the design and code:
`review_HCX_2026-12-15.md`. This note was independently reviewed and then revised. It is not a replication on new material: archived scores of the agent's own
candidate actions at the same states had already suggested the direction. Numbers come from `hcx_analysis/<model>/metrics.json`; anything computed for
this note is marked **post hoc**. The two models are read separately and differ.

## 1. In short

A *world model* here is a language model asked to predict what the environment will reply to an action. A *verifier* uses that prediction to accept or refuse the action.

- **Mistral-7B: a large general drop, with a decision cost.** With the task line shown, the predicted success of useful steps falls by
  1.98 nats (3.3 probability points). A verifier with the pre-set strict threshold then accepts 51% of useful steps instead of 78%. The state's
  other actions fall about as much in nats, and more in points.
- **Llama-3.1-8B: a small drop, no harm shown at the pre-set threshold.** Useful steps fall by 0.27 nats (2.2 points), less than the other actions. The change
  in acceptance is not determined; at a stricter threshold there is a loss (post hoc). The drop is carried largely by one of the four rooms (post hoc).
- **Ranking.** Against the average other action, no loss beyond 5 points was found on average over the rooms (Llama's useful steps rank slightly *higher*). Against goal actions
  of no use the effect is not determined in either model.
- **On useful steps, the source is stating a task, not this object.** A task line naming a different object lowers them at least as much as the real one, in both models.
  What naming the real object adds is close to zero for Llama and a small rise for Mistral.
- **Useful actions on the goal object are not counted as useful steps, and move the other way (post hoc split).** Stating a task lowers them as well, but naming their object
  raises them by more. In sum they rise: clearly for Llama, for Mistral in nats only.
- **Every scored action works.** The study can show a cost of refusing good steps. It cannot show whether the line also helps to refuse bad ones, so none of
  this is a net effect.

## 2. What was asked and done

**Question.** At each state an ALFWorld agent reached, the game offers about 26 admissible actions, and all of them work. A world model asked "will this
action succeed?" should say yes to each, whatever the task. Does showing the task line lower the prediction for the steps the agent needs, does it lower
them more than other actions, and would a decision change?

**Material.** 2,948 states from 134 games (25 further states were dropped before any score was read, because no action on offer there lay on the reference plan, a shortest
plan that knows where everything is), 77,112 actions. Of these, 68,803 were newly scored and sealed until the analysis was frozen. The rest are the agent's own candidates, mostly scored earlier.

**Three prompts per action.** They are identical except for the task line.

- *With the task line* ("aware"): the real one, for example "put a hot mug in coffeemachine".
- *Without any task line* ("blind"): the reference for every shift, unless stated otherwise.
- *With another object's task line* ("swapped"): the same sentence with the object replaced. The requested treatment and target stay. It exists for the 2,616
  states (125 games) whose task has a feasible substitute object.

**Measures.** The score is the log-odds of "Yes" over "No", in nats. The same shifts are also given in probability points (percentage points of
predicted success). A useful step's score lies far out on the scale, which section 5 shows to matter.

**Classes of action**, set from text, history and game records, never from a score:

- *Useful step*: an action whose expected saving in remaining actions is within 0.05 of the state's best, and which does **not** name the goal object. The saving is judged without
  hindsight: from what the agent has seen, plus how often objects lie in each kind of place in the 3,551 training games. There are 6,231; 95% are "go to" a place worth searching or the task's target or tool.
- *Other non-goal action*: any action that neither names the goal object nor is useful.
- *Information gathering*: going to, opening or examining a receptacle whose contents the history has not reported, unless it is of the task's target or tool type.
- *Other intermediate*: the same verbs on a receptacle already reported (same exclusion), 248 "close" actions, "look" and "inventory".
- *Goal action of no use*: names the goal object but brings the task no closer, for example examining it or putting it in the wrong place.
- *Useful goal action*: names the goal object and is among the state's best, for example taking it. These 285 actions are **not** in "useful steps".

**Estimates.** Each state counts once; intervals come from resampling whole games (2,000 draws). The primary family has four tests, the decision family three, the
attribution family three. "Holm p" is the p-value corrected for the number of tests in its family, per model. The margins are 0.5 nats and 5 points. The 0.5 nats are a reporting
size, not a bound below which a shift is harmless.

## 3. Gates

All gates passed for both models: every one of the 2,973 states scored, no missing score, and rescored archived actions reproduced with median
differences below 0.000001 nats (tolerance 0.05). The second job passed its own gate on all 125 games. Both models are readable.

**Which report to cite.** The version with the second job ("with_second_job"), which is archived here. The archive lacked the aware score of 619 actions, the agent's single candidate at
619 states, and only the second job supplies them. The design therefore named this version as the main one for the decisions before any score was opened. The choice matters for Llama. Without the
second job ("main only", 2,225 states, post hoc run of the frozen script) the primary tests are identical, but Llama's acceptance change is −4.9 points (−8.6 to −1.2) with Holm p 0.024. It is still labelled
not determined, only because its interval is not wholly beyond the simulated no-shift values. Llama's ranking gain is then +2.4 points, labelled inside 5 points. For Mistral no label changes.

## 4. Primary family: where the task line moves predictions

Shifts are with the task line minus without any task line, on newly scored actions, within the same state.

| Contrast | Model | States | Nats (95% interval) | Probability points (95% interval) | Holm p | Printed label |
|---|---|---|---|---|---|---|
| S1, useful steps | Llama-3.1-8B | 2,181 | −0.27 (−0.41 to −0.13) | −2.2 (−3.4 to −0.8) | 0.003 | drop, below 0.5 nats |
| S1, useful steps | Mistral-7B | 2,181 | −1.98 (−2.15 to −1.81) | −3.3 (−4.1 to −2.6) | 0.002 | drop, beyond 0.5 nats |
| R1, useful steps minus the other non-goal actions | Llama-3.1-8B | 2,181 | +0.14 (+0.03 to +0.27) | +2.7 (+1.6 to +3.9) | 0.032 | rise, below 0.5 nats |
| R1, useful steps minus the other non-goal actions | Mistral-7B | 2,181 | −0.11 (−0.25 to +0.03) | +4.2 (+3.2 to +5.1) | 0.252 | no shift detected, inside 0.5 nats |
| R2, information gathering minus other intermediates | Llama-3.1-8B | 2,943 | +0.38 (+0.28 to +0.48) | +3.1 (+1.8 to +4.5) | 0.002 | rise, below 0.5 nats |
| R2, information gathering minus other intermediates | Mistral-7B | 2,943 | −0.87 (−1.01 to −0.74) | −4.3 (−5.2 to −3.5) | 0.002 | drop, beyond 0.5 nats |
| R3, goal actions of no use minus useful steps | Llama-3.1-8B | 189 | +0.02 (−0.61 to +0.63) | −4.7 (−13.0 to +3.9) | 0.9 | not determined |
| R3, goal actions of no use minus useful steps | Mistral-7B | 189 | +0.29 (−0.11 to +0.76) | −2.7 (−4.9 to −0.3) | 0.252 | not determined |

**Useful steps fall in both models (S1).** For Llama the fall is below 0.5 nats, for Mistral about four times that size. The design splits each state's shift on useful steps into the
part shared with the state's other actions and the rest:

$$
\underbrace{\bar\delta_U}_{\text{useful steps}} = \underbrace{\bar\delta_O}_{\text{other actions}} + \underbrace{\left(\bar\delta_U - \bar\delta_O\right)}_{\text{specific to useful steps}}
$$

For Llama the shared part is −0.41 (−0.47 to −0.35) and the specific part +0.13 (+0.02 to +0.26): the other actions fall more. For Mistral they are −1.86 (−2.01 to −1.73) and −0.11 (−0.25 to +0.02): in nats nearly the
whole drop is shared, while in points the other actions fall more (section 5). This is arithmetic and names no cause.

**No claim that useful steps are singled out (R1).** Mistral shows no difference, inside 0.5 nats. Llama's small difference in favour of useful steps may not carry that name
under the frozen rule: compared within "go to" actions it is +0.09 (−0.03 to +0.21), and at equal score level (mean of the two scores) +0.09 (−0.01 to +0.19).

**Information gathering moves in opposite directions (R2).** For Mistral the printed reading is "The line singles out information gathering": it falls
0.87 nats more than other intermediates, and every matched version agrees (within "go to" −0.59; useful steps left out −0.86; at equal level −0.64 and
−0.71). For Llama the sign is reversed: information gathering falls too (−0.38) but *less* than other intermediates. The printed word "raised" means raised
relative to those; no claim about information gathering is allowed there.

**Goal actions of no use (R3).** Not determined in either model, on 189 states with wide intervals. The printed "No goal tilt is claimed" is not evidence that there is none; section 7 shows that naming the object does
raise these actions for Llama, while any task line tends to lower them. One room matters a lot (post hoc): room 219 gives −2.46 nats for Llama and −0.96 for Mistral, on 27 states of only 2 games. Without it R3
is +0.43 (+0.02 to +0.77) and +0.50 (+0.17 to +0.89). The frozen label stays "not determined".

## 5. Where nats and probability points disagree

Nats measure how far the model's internal evidence moves. Probability points measure how much the stated chance of success changes, which depends on the starting level: near certainty a
large move in nats changes the probability little. Mistral starts very high. Averaged over actions, its useful steps go from 98.6% to 95.1%, the other non-goal actions from 97.8% to 90.4%.
So its S1 of about 2 nats is only 3.3 points; neither number alone is the size of the effect.

- **Mistral R1.** In nats, no difference between useful steps and the others (−0.11). In points, useful steps fall *less* by 4.2 points, and
  the interval excludes zero. The log-odds shift is nearly the same, but the other actions start lower, where the same shift costs more probability.
- **R3.** For Mistral +0.29 nats but −2.7 points (interval below zero); for Llama +0.02 nats and −4.7 points (not determined). Goal actions of no use start
  lower than useful steps (Mistral 89.8%, Llama 67.7%), so equal shifts in nats cost them more.

The frozen labels rest on nats. Any statement that one class moves more than another must name its scale. S1 and R2 have the same sign on both scales in both models.

## 6. Decision family: would a verifier decide differently?

The verifier accepts an action if its score exceeds a threshold fixed before this study: the level at which about 10% of archived goal-object actions that the history
already shows to fail still pass when no task line is shown. That is log-odds 2.0 for Llama (probability 0.88) and 5.125 for Mistral (probability 0.994). 5 points of acceptance is about one
more needed step refused per episode.

| Quantity | Model | States | Without task line | With task line | Change in points (95% interval) | Holm p | With no mean shift (simulated) | Printed label |
|---|---|---|---|---|---|---|---|---|
| D2, useful steps accepted | Llama-3.1-8B | 2,688 | 80.0% | 77.2% | −2.8 (−6.1 to +0.4) | 0.164 | −1.3 or −3.4 | not determined |
| D2, useful steps accepted | Mistral-7B | 2,688 | 78.0% | 50.7% | −27.4 (−32.0 to −23.3) | 0.0015 | −1.9 or −3.4 | loss beyond 5 points |
| D1, useful step ranked above another action | Llama-3.1-8B | 2,688 | 68.4% | 72.5% | +4.2 (+1.9 to +6.6) | 0.0015 | −0.1 or −2.3 | a gain, not shown to exceed 5 points |
| D1, useful step ranked above another action | Mistral-7B | 2,688 | 71.1% | 71.6% | +0.5 (−1.5 to +2.3) | 0.97 | +1.0 or −1.2 | inside 5 points |
| DG, useful step ranked above a goal action of no use | Llama-3.1-8B | 411 | 72.3% | 74.9% | +2.6 (−7.6 to +14.5) | 0.671 | −0.3 or −3.4 | not determined |
| DG, useful step ranked above a goal action of no use | Mistral-7B | 411 | 67.7% | 65.5% | −2.2 (−8.3 to +3.3) | 0.97 | +1.9 or −2.7 | not determined |

**Threshold (D2).** For Mistral the loss is far beyond 5 points and far outside what simulation gives when the line pushes in no direction. The part that the shared drop alone would cause is
−22.3 (−25.8 to −19.4) points; the rest is −5.0 (−8.5 to −1.9). For Llama the interval excludes a loss above about 6 points and a gain above half a point; a loss of just over 5
points is not excluded. Its shared part alone would cost 5.8 points, and the rest gives 3.0 back.

**The size of the loss depends on the threshold.** At log-odds 0, where the model merely has to prefer "Yes", Mistral loses −1.5 (−2.1 to −0.9) points and Llama −1.2 (−3.1 to +0.7); both
are secondary. Stricter thresholds, post hoc, with the share of useful steps accepted without the task line:

| Threshold, log-odds | Llama, accepted without | Llama, change in points | Mistral, accepted without | Mistral, change in points |
|---|---|---|---|---|
| 2 | 80.0% | −2.8 (−6.1 to +0.4) | 97.4% | −5.4 (−6.7 to −4.1) |
| 3 | 62.6% | −3.2 (−6.9 to +0.5) | 92.6% | −9.0 (−11.4 to −6.9) |
| 4 | 37.5% | −3.2 (−7.0 to +0.7) | 87.0% | −17.1 (−20.5 to −14.2) |
| 5 | 16.3% | −4.6 (−7.4 to −1.7) | 79.3% | −26.1 (−30.7 to −22.2) |
| 6 | 3.5% | −1.5 (−2.3 to −0.7) | 68.5% | −34.7 (−39.3 to −30.5) |

The Mistral loss grows over this range and then shrinks (−34.0 at 7, −23.5 at 8). For Llama no loss is shown at its pre-set threshold, but there is one at 5 and 6, where it accepts few steps at all. A strict threshold is not arbitrary for Mistral, because this
model also gives high scores to actions that fail. But it was set without the task line, and a verifier recalibrated with the line shown could undo a shared drop.

**Ranking (D1, DG).** A shift shared by all actions cannot change a ranking. Against the average other action, Mistral's ranking is unchanged within 5 points and Llama's improves by 4.2. The Mistral result
averages opposite rooms: post hoc, −8.3 points (−14.6 to −2.0) in room 424 and +9.6 (+4.3 to +16.1) in room 219. Against goal actions of no use neither model is determined, and for Llama that average hides one extreme
room (section 8). The design allows "a ranking planner is not harmed" only if both rankings are inside 5 points, so that sentence may not be used for either model.

**Other classes at the same thresholds (post hoc).** Both verifiers refuse more of the actions that are not useful, taken together: acceptance falls by 10.0 points (8.5 to 11.6) for Llama and 29.0 (27.0 to 31.0) for Mistral. Useful
actions on the goal object are the exception: they are accepted more often, by 19.5 points (12.4 to 27.7) for Llama and 8.2 (0.3 to 16.4) for Mistral, on 265 states.

## 7. Any task line, or this object?

The second job splits every shift exactly, action by action, against the prompt with no task line:

$$
\underbrace{L_{\text{aware}} - L_{\text{blind}}}_{\text{total}} = \underbrace{\left(L_{\text{swapped}} - L_{\text{blind}}\right)}_{\text{any-task part}} + \underbrace{\left(L_{\text{aware}} - L_{\text{swapped}}\right)}_{\text{this-object part}}
$$

The any-task part is what a line of the same form about another object does. The this-object part is what naming the real object adds. Actions that name the substitute object are left out.

| Part | Model | States | Nats (95% interval) | Probability points, post hoc | Holm p | Printed label |
|---|---|---|---|---|---|---|
| T1, any-task part, useful steps | Llama-3.1-8B | 1,938 | −0.32 (−0.44 to −0.21) | −3.1 (−4.4 to −1.7) | 0.0015 | drop, below 0.5 nats |
| T1, any-task part, useful steps | Mistral-7B | 1,938 | −2.13 (−2.31 to −1.97) | −4.4 (−5.6 to −3.4) | 0.0015 | drop, beyond 0.5 nats |
| T2, this-object part, useful steps | Llama-3.1-8B | 1,938 | +0.03 (−0.04 to +0.09) | +0.9 (+0.2 to +1.6) | 0.406 | no shift detected, inside 0.5 nats |
| T2, this-object part, useful steps | Mistral-7B | 1,938 | +0.18 (+0.09 to +0.26) | +1.3 (+0.8 to +1.9) | 0.0015 | rise, below 0.5 nats |
| T3, this-object part, goal actions of no use minus useful steps | Llama-3.1-8B | 154 | +0.57 (+0.41 to +0.76) | +9.3 (+6.9 to +12.2) | 0.0015 | rise, size against 0.5 nats not settled |
| T3, this-object part, goal actions of no use minus useful steps | Mistral-7B | 154 | +0.35 (+0.12 to +0.59) | +0.1 (−1.3 to +1.4) | 0.007 | rise, size against 0.5 nats not settled |

**Useful steps.** The drop is the any-task part in both models. The printed sources are "Stating a task lowers useful steps, whichever object it names" for Llama, and "Stating a
task lowers useful steps and the other part raises them" for Mistral. In nats Llama's this-object part is not distinguishable from zero; in points it is slightly positive, another disagreement of scale.
On the 1,354 states where the history had shown both objects or neither, T1 is −0.32 and −2.28, and T2 −0.03 and +0.10 (Llama, Mistral), so it is not an effect of one object having been
seen. It would be wrong to say that the goal object suppresses useful steps.

**Goal actions.** Naming the object raises goal actions of no use relative to useful steps in both models (T3). For Llama this also holds against other actions that are not "go to"
(+0.41 (+0.27 to +0.55)). For Mistral it does not (−0.04 (−0.18 to +0.08)), and in points it is about zero against useful steps and negative against those other actions (−2.2 (−3.7 to −1.0), post hoc). So there T3 may only reflect
the "go to" steps used for comparison, and in points naming the object does not raise these actions relative to either comparison.

The same split of the other quantities, which has no label of its own:

| Quantity | Model | Any-task part | This-object part | Sum |
|---|---|---|---|---|
| R1 (nats) | Llama-3.1-8B | +0.05 (−0.04 to +0.14) | +0.07 (+0.01 to +0.12) | +0.11 (+0.01 to +0.22) |
| R1 (nats) | Mistral-7B | −0.28 (−0.40 to −0.16) | +0.20 (+0.12 to +0.27) | −0.08 (−0.22 to +0.05) |
| R2 (nats) | Llama-3.1-8B | +0.47 (+0.38 to +0.56) | −0.11 (−0.18 to −0.05) | +0.35 (+0.25 to +0.46) |
| R2 (nats) | Mistral-7B | −0.84 (−0.95 to −0.73) | −0.10 (−0.17 to −0.03) | −0.94 (−1.08 to −0.80) |
| R3 (nats) | Llama-3.1-8B | −0.48 (−1.18 to +0.16) | +0.57 (+0.41 to +0.76) | +0.09 (−0.65 to +0.78) |
| R3 (nats) | Mistral-7B | +0.05 (−0.35 to +0.54) | +0.35 (+0.12 to +0.59) | +0.41 (−0.08 to +0.93) |
| D2, acceptance (points) | Llama-3.1-8B | −3.7 (−6.5 to −0.7) | +1.3 (−0.7 to +3.2) | −2.4 (−5.9 to +1.2) |
| D2, acceptance (points) | Mistral-7B | −27.1 (−31.5 to −23.2) | +1.4 (−1.1 to +3.7) | −25.7 (−30.3 to −21.6) |
| D1, ranking (points) | Llama-3.1-8B | +1.9 (+0.1 to +3.6) | +2.1 (+0.5 to +3.6) | +4.0 (+2.0 to +6.2) |
| D1, ranking (points) | Mistral-7B | −2.1 (−3.7 to −0.6) | +2.8 (+1.5 to +4.2) | +0.8 (−1.3 to +2.7) |

For Llama, R3 near zero is the sum of two opposite parts: a task about another object tends to push goal actions down, and naming the object pushes them up. Post hoc, in points, the two parts are −12.2 (−22.4 to
−2.6) and +9.3 (+6.9 to +12.2). Almost the whole Mistral acceptance loss is the any-task part.

## 8. Secondary: classes left out of the primary reading, rooms, planners

**By class of action** (all actions, each action counting once, so values differ slightly from section 4):

| Class of action | Actions | Llama, nats | Llama, points | Mistral, nats | Mistral, points |
|---|---|---|---|---|---|
| Useful steps (no goal object named) | 6,231 | −0.17 (−0.29 to −0.05) | −1.5 (−2.3 to −0.8) | −1.92 (−2.12 to −1.73) | −3.5 (−4.5 to −2.6) |
| Goal actions that are useful | 285 | +1.36 (+1.00 to +1.74) | +13.0 (+8.9 to +17.4) | +0.51 (+0.14 to +0.88) | +0.8 (−0.1 to +1.7) |
| Goal actions of no use | 986 | +0.12 (−0.00 to +0.23) | +0.8 (−0.9 to +2.5) | −0.60 (−0.78 to −0.42) | −3.9 (−5.6 to −2.1) |
| Target or tool actions | 9,428 | −0.28 (−0.41 to −0.16) | −1.6 (−3.1 to −0.0) | −1.33 (−1.48 to −1.18) | −2.3 (−2.8 to −1.8) |
| Information gathering | 45,684 | −0.36 (−0.44 to −0.29) | −4.5 (−5.4 to −3.7) | −2.29 (−2.45 to −2.14) | −9.9 (−10.9 to −9.0) |
| Other intermediates | 18,802 | −0.56 (−0.64 to −0.49) | −5.4 (−6.3 to −4.6) | −0.99 (−1.09 to −0.89) | −3.0 (−3.5 to −2.6) |
| Handling of other objects | 1,927 | −1.22 (−1.51 to −0.95) | −16.5 (−20.3 to −12.9) | −1.99 (−2.32 to −1.67) | −3.8 (−4.8 to −3.0) |

**Useful goal actions, split by source (post hoc, secondary).** "Useful steps" excludes these actions, so "the task line lowers useful steps" is not "the task line lowers every action the agent needs". The split covers the 248 of 285
actions with a swapped score, each action counting once:

| Useful goal actions | Any-task part (reference: no task line) | This-object part (reference: the other object's line) | Sum |
|---|---|---|---|
| Llama, nats | −0.88 (−1.15 to −0.64) | +2.13 (+1.69 to +2.64) | +1.24 (+0.87 to +1.66) |
| Llama, points | −12.3 (−16.0 to −8.6) | +24.8 (+20.6 to +29.9) | +12.4 (+8.1 to +17.3) |
| Mistral, nats | −1.28 (−1.63 to −0.96) | +1.75 (+1.36 to +2.24) | +0.47 (+0.08 to +0.87) |
| Mistral, points | −2.9 (−4.5 to −1.4) | +3.5 (+2.2 to +5.0) | +0.6 (−0.3 to +1.6) |

Stating a task lowers these actions like the others; naming their object more than offsets it. For Mistral the sum is a rise in nats only, and not in every subset. Of the 285 actions, 223 are the agent's own candidates: for 79 the shift
could be read before this study, for 144 the aware score came only from the second job. Mistral's shift is +0.21 nats (−0.17 to +0.63) on the 79, +0.96 (+0.70 to +1.23) on the 144, and −0.16 (−0.72 to +0.65) on the 62 newly scored actions.
Llama's is a rise in all three: +1.20 (+0.68 to +1.89), +1.58 (+1.32 to +1.85) and +1.03 (+0.46 to +2.04). With useful goal actions counted as useful, acceptance changes by −0.8 points (−3.9 to +2.3) for Llama and −24.2 (−28.5 to −20.4) for Mistral, on all 2,948 states.

**By room.** The games come from four rooms only, and the intervals do not cover new rooms. DG is the ranking against goal actions of no use.

| Room (games) | Llama, S1 nats | Llama, D2 points | Llama, D1 points | Llama, DG points | Mistral, S1 nats | Mistral, D2 points | Mistral, D1 points | Mistral, DG points |
|---|---|---|---|---|---|---|---|---|
| 10 (77) | −0.15 (−0.31 to +0.02) | −1.2 | +5.9 | −10.7 | −1.78 (−1.97 to −1.60) | −26.8 | +1.7 | −8.7 |
| 308 (27) | −0.31 (−0.54 to +0.01) | −5.8 | +3.2 | −4.7 | −2.02 (−2.67 to −1.42) | −13.3 | −1.2 | +0.8 |
| 424 (19) | −1.03 (−1.30 to −0.72) | −13.9 | −5.0 | +5.5 | −2.62 (−3.00 to −2.28) | −40.6 | −8.3 | −0.7 |
| 219 (11) | +0.23 (−0.16 to +0.70) | +9.5 | +9.4 | +80.9 | −2.16 (−2.62 to −1.78) | −32.7 | +9.6 | +20.4 |

Mistral's drop is there in every room. Llama's depends on room 424: post hoc, without it S1 is −0.13 (−0.26 to +0.01) and the acceptance change −0.8 points (−4.4 to +2.7). The Llama drop should not be
generalised beyond these rooms. Nor is it a uniform habit of that model: post hoc, 55% of its useful steps fall and 40% rise, against 91% and 8% for Mistral.

The overall DG of +2.6 points for Llama is not a typical value: room 219 enters it with 38 states of 6 games. Post hoc, without that room DG is −5.4 (−12.8 to +1.7) for Llama and −4.5 (−10.8 to +1.0) for Mistral. Intervals for so few games are only indicative.

**One-step planners** (descriptive, unadjusted). Each rule picks one of the state's actions; a threshold rule that accepts none takes the highest-scored one. At the strict threshold this happens at 244 of 2,948 states for
Mistral with the task line (5 without) and 27 for Llama (2 without). Regret is the expected number of extra actions against the reference without hindsight, summed over the
episode's recorded states. The hindsight reference knows where everything is. This is not a closed loop: the choice does not change the next state.

| Rule | Model | Regret without task line | Regret with task line | Change (95% interval) | Change, hindsight reference |
|---|---|---|---|---|---|
| Accepted action of largest gain, strict threshold | Llama-3.1-8B | 3.94 | 4.22 | +0.29 (−0.36 to +0.99) | +0.33 (−0.33 to +1.04) |
| Accepted action of largest gain, strict threshold | Mistral-7B | 4.16 | 7.57 | +3.40 (+2.60 to +4.25) | +1.30 (+0.55 to +2.11) |
| Same rule, threshold at log-odds 0 | Llama-3.1-8B | 0.95 | 0.55 | −0.40 (−0.69 to −0.13) | −0.25 (−0.65 to +0.13) |
| Same rule, threshold at log-odds 0 | Mistral-7B | 0.03 | 0.09 | +0.06 (+0.00 to +0.11) | −0.02 (−0.13 to +0.06) |
| Highest-scored action | Llama-3.1-8B | 18.37 | 17.33 | −1.04 (−1.76 to −0.31) | −0.48 (−1.04 to +0.09) |
| Highest-scored action | Mistral-7B | 18.34 | 18.24 | −0.11 (−0.99 to +0.84) | −1.43 (−2.24 to −0.54) |
| Least expected cost | Llama-3.1-8B | 0.23 | 0.18 | −0.06 (−0.14 to +0.01) | −0.32 (−0.84 to +0.20) |
| Least expected cost | Mistral-7B | 0.01 | 0.06 | +0.05 (+0.03 to +0.07) | +0.48 (−0.12 to +1.10) |

With the strict threshold the task line costs Mistral 3.4 one-step extra actions, summed over an episode's recorded states (1.3 by the hindsight reference), and almost nothing at log-odds 0. For Llama no rule shows a loss, though the strict-threshold interval allows
one of up to one action, and two rules do slightly *better* with the task line. Regret under a threshold rises with noise alone (by 0.2 to 0.8 in the simulations), so the strict-threshold rows are not to be read against zero; Mistral's
change is far above that. The least-expected-cost rule knows every action's value and can hardly lose.

Using the task line only for goal actions and no task line elsewhere changes strict-threshold regret by −0.71 (−1.41 to −0.08) for Llama and −3.55 (−4.39 to −2.78) for Mistral, against the task line everywhere. For Llama this correction
does not help under the other rules: +0.67 (−0.02 to +1.35) for the highest score, +0.09 at log-odds 0, +0.06 for least expected cost.

## 9. Fate of the design's predictions

Section 8 of the design predicted these values, assuming that unscored actions behave like the agent's own archived candidates.

| Prediction | Llama: predicted, found | Mistral: predicted, found |
|---|---|---|
| S1, nats | −0.33, −0.27 (−0.41 to −0.13): **held** | −1.33, −1.98 (−2.15 to −1.81): direction held, **larger** |
| Most of S1 is shared with the other actions | shared part −0.41: **held** | shared part −1.86: **held** |
| D2, points | −6.5, −2.8 (−6.1 to +0.4): value narrowly **excluded**, no loss shown; sensitive, since the main-only interval (−8.6 to −1.2) contains it | −20, −27.4 (−32.0 to −23.3): direction held, **larger** |
| D1, points | near zero, +4.2 (+1.9 to +6.6): **refuted**, a gain | about −2, +0.5 (−1.5 to +2.3): value excluded; inside 5 points |
| DG, points | −9, +2.6 (−7.6 to +14.5): **unreadable**; value excluded only through room 219 (post hoc) | −5, −2.2 (−8.3 to +3.3): **unreadable**, value not excluded |
| R3, nats | +1.1, +0.02 (−0.61 to +0.63): **refuted**, also without room 219 (post hoc) | +0.6, +0.29 (−0.11 to +0.76): **unreadable**, value not excluded |
| Least-expected-cost planner: regret without the task line; change below 0.10 | 0.07, 0.23: level **missed**; change −0.06: held | 0.005, 0.009: level held; change +0.05: held |
| "Goal tilt" will need the second job | not named: T3 is a rise, but R3 is not | not named: R3 is not a rise |
| Archived hint: the drop is the any-task part, this-object part near zero | −0.40, −0.32 and +0.03: **held** | −1.41, −2.13 and +0.18: held, with a small rise |

The "most informative surprise", a ranking loss beyond 5 points against the average other action, did not occur on average in either model. The agent's candidates predicted the direction of S1 and its source,
but not its size for Mistral, nor R3 and D1 for Llama.

**The power statement was too optimistic.** The obtained half-widths of the 90% interval are about 1.2 to 2.4 times the simulated ones for S1, R1, R2, D1 and D2, and about two to seven times for the other two:

| Quantity | Llama: simulated, obtained | Mistral: simulated, obtained |
|---|---|---|
| R3 (nats) | 0.19 to 0.20, 0.54 | 0.20, 0.36 |
| DG (points) | 1.4 to 2.5, 9.4 | 2.0 to 2.8, 4.9 |

The undetermined results, R3 and DG above all, must be read from their intervals and not from the design's power statement. Differences between rooms are part of the reason: post hoc,
without room 219 the half-width falls from 0.54 to 0.32 (R3) and 9.4 to 6.1 (DG) for Llama, and from 0.36 to 0.29 (R3) for Mistral, whose DG stays at 4.9.

## 10. What it means, and what it does not show

**What it supports.** On steps whose success no task could change, adding a task sentence lowers predicted success in both models, and which object the sentence names matters little for these steps. In nats the drop is mostly common to all
actions, so a verifier with a fixed threshold feels it. A drop shared by all actions cannot change a ranking: against the average other action no loss beyond 5 points was found, though in room 424 Mistral's useful steps do lose 8 points (post hoc);
against goal actions of no use the effect is not determined. Whether the line costs decisions depends on the model and the threshold. For Mistral there is a real cost at a strict threshold calibrated without the task
line. For Llama no loss is shown at the pre-set threshold; post hoc, at a stricter one (log-odds 5), there is a loss of 4.6 points (1.7 to 7.4).

**What the exposure can say about harm.** All 77,112 actions work. A lower score is always a move away from the truth, and each refused useful step is an error. That makes the loss measurable without doubt about the
label. It also makes the picture one-sided:

- If the drop extends to failing actions, the verifier would also refuse more of those; if naming the object raises failing goal actions as it raises useful ones, it would refuse fewer of them. Neither was measured, so D2 is a cost
  on working steps and **not a net effect**.
- A model that merely leans towards "No" when a task is present would give the same result as one that expects less success. A yes/no question cannot separate the two without failing actions.
- Nothing here concerns predictions that should be "no", such as goal actions the history already shows to fail, where wishful predictions would do harm. Such proposals occur at 4.3% of these states (design, section 2).
- Refusal is judged one step at a time at recorded states. Whether a full episode would suffer was not tested.

**What stays open about the source.** The substitute line keeps the treatment and the target. "Any task" may thus mean that a task is stated, that this treatment or target is named, or that the prompt has one more
sentence. No non-task sentence was tried.

## 11. Deviations, incidents and limits

- *Deviations before the data* (`HCX_deviation.md`): the GPU-hour limit that had stopped the earlier version of this scoring run was recorded as a resource limit and not applied; all scoring ran on one GPU type (L40S),
  because the others miss the reproducibility tolerance; names and scheduling changed. Nothing was changed after the analysis was frozen.
- *Incidents*: none in the jobs. All four finished at the first submission with no missing score, and all 41 archived files match by checksum. The frozen script was run again for this note and gave byte-identical
  reports, metrics and gates for both models.
- *Not in the text report, only in the metrics*: shifts by class, acceptance at log-odds 0, acceptance levels, hindsight regret. The metrics also hold rows for an "oracle", which answers "yes" to every action with one constant score, with or
  without an injected shift. Under a strict threshold or under the highest score these rows are artefacts of the chosen constant (it lies just above the threshold) or of ties; none is used.
- *Limits*: one agent's states, one game family, four rooms, two models of 7 to 8 billion parameters, yes/no readout only. The decision family mixes new scores with about 7,700 archived ones that had been read before. The
  primary tests cover steps the agent did not propose (5,146 of 6,231). The split by source holds for tasks with a substitute object; without one, S1 is −0.07 (−0.70 to +0.57) for Llama and −2.13 (−2.64 to −1.71) for Mistral.
- *Cost*: jobs 7761337 to 7761340, 10.81 GPU-hours on L40S.

## 12. Files and how to rerun

`hcx_analysis/llama3.1-8b/` and `hcx_analysis/mistral-7b-v0.3/` hold byte-identical copies of the archived `with_second_job` output: `report.md`, `metrics.json`, `gates.json`, `SHA256SUMS`. From a checkout of the
analysis tag (the commit is written into the files, so another checkout changes that line):

    python scripts/research/hcx_analyse.py --tag research-HCX-analysis-frozen-2026-12-15 --model <model> --archive <archive> \
        --run <runs>/research-HCX-scoring-frozen-2026-12-15/main/<model> \
        --swap-run <runs>/research-HCX-swap-frozen-2026-12-15/swapped/<model> --out <folder>

The post hoc numbers use the frozen functions, estimator and resampling weights. From the repository root, with `archive` and `runs` set to the same folders and `m` to the model:

```python
import json, numpy as np
from pathlib import Path
from wf.research.hcx import analysis as A, scores as SC, table as TB
from wf.research.natcons import states as ST
from wf.research.hc import alf_harm as H
d = A.prepare(TB.read(Path(TB.TABLE)), json.loads(Path(SC.CONTEXT).read_text())["room_of_game"])
main, second = (Path(runs) / f"research-HCX-{x}-frozen-2026-12-15" for x in ("scoring", "swap"))
second = second / "swapped" / m
L = SC.load_run(main / "main" / m, m, Path(archive), d, second_job=second)
S = SC.load_swapped(second, m, Path(archive), d, ST.load(Path(SC.SWAP_STATES), (ST.WITHLIST,)))
a, b, s, p, W = L["aware"], L["blind"], S["swapped"], A.sigmoid, H.boot_weights(d.games, A.B, A.SEED)
goal, new, room, tau = d.role == 0, ~d.arch, d.rooms[d.gs], SC.TAU[m]
u, ok = ~goal & d.useful, S["use"] & np.isfinite(s)
def mean(x, actions, states=True):                  # mean over states, whole games resampled
    v = A.state_means(d, x, actions); k = np.isfinite(v) & states
    return A.cluster(v[k], d.gs[k], W, None)
def diff(x, one, two, keep=True):
    sel = new & np.broadcast_to(keep, room.shape)[d.st]
    return A.cluster(*A.within(d, x, one & sel, two & sel), W, None)
def each(x, actions): return A.cluster(x[actions], d.gs[d.st[actions]], W, None)      # each action counts once
def rank(others, keep):                             # D1 (others None) or DG
    v = A.rank_share(d, a, others) - A.rank_share(d, b, others); k = np.isfinite(v) & keep
    return A.cluster(v[k], d.gs[k], W, None)
accept = lambda t: (a > t) * 1.0 - (b > t)
any_task, this_object = (np.where(ok, x, np.nan) for x in (p(s) - p(b), p(a) - p(s)))
no_use, goal_use, steps = goal & (d.gain <= 1e-9), goal & d.useful, range(2, 9)
late = ~np.isfinite(SC.load_run(main / "main" / m, m, Path(archive), d, second_job=None)["aware"])  # aware score only from the second job
out = {"T1": mean(any_task, u & new), "T2": mean(this_object, u & new), "T3": diff(this_object, no_use, u),
       "T3, not go to": diff(this_object, no_use, A.not_go_to_others(d)), "R3 any task": diff(any_task, no_use, u),
       "S1 without 424": mean(a - b, u & new, room != "424"), "D2 without 424": mean(accept(tau), u, room != "424"),
       "D2 with goal actions": mean(accept(tau), d.useful), "not useful": mean(accept(tau), ~d.useful),
       "useful goal": mean(accept(tau), goal_use),
       **{f"D2 at {t}": (np.nanmean(A.state_means(d, (b > t) * 1.0, u)), mean(accept(t), u)) for t in steps},
       **{f"goal {k}": each(x, goal_use & ok) for k, x in {"any, nats": s - b, "this, nats": a - s, "sum, nats": a - b,
          "any": p(s) - p(b), "this": p(a) - p(s), "sum": p(a) - p(b)}.items()},
       **{f"goal {k}": each(a - b, goal_use & x) for k, x in {"read": d.arch & ~late, "late": late, "new": new}.items()},
       "R3 in 219": diff(a - b, no_use, u, room == "219"), "R3 without 219": diff(a - b, no_use, u, room != "219"),
       "DG without 219": rank(no_use, room != "219"), **{f"D1 in {r}": rank(None, room == r) for r in ("424", "219")}}
fall, rise = ((a - b)[u] < 0).mean(), ((a - b)[u] > 0).mean()
none_accepted = [int((np.maximum.reduceat(x, d.ptr[:-1]) <= tau).sum()) for x in (b, a)]
```
