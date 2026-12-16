# QF results (2026-12-16): the state-tracking study on Gemma-4-31B, and the prompt-format practice

Status: exploratory follow-ups of the parent study PA-SB, which asks whether a model has read the fact that settles an action's
outcome, and whether the task line still moves its prediction then (`PA_SB_results_2026-12-15.md` on
`research/paperA-state-belief`). Gates, readings and predictions were frozen before any score: tag
`research-QF-gemma-frozen-2026-12-15` (dbab5a8) for Gemma and the paired format comparison,
`research-QF-fmt-deviation-2026-12-15-D1` (3d91abf) for the format gates. Design: `QF_design.md`, `QF_deviations.md`,
`paperA_state_belief_design.md`. This note was independently reviewed and then revised. Numbers come from `QF_analysis/`. Anything
computed after the frozen analysis had been read is marked **post hoc**.

**In short.**

- **Gemma, one task against another.** On failing actions, the task that matches the action gives a *lower* predicted success than
  a task about another object. On the 472 of 800 failures in pairs that Gemma already answers correctly without a task (the frozen
  rule), the difference is 1.36 nats and about zero in probability (-0.0004). On all 800 failures it is -0.03 (-0.05 to -0.01) in
  probability, as on the 791 whose state it reports. On the 298 where, with few exceptions, it reports the state but does not draw
  the consequence, it is -0.08 (-0.14 to -0.03). The frozen label, "no goal effect on unregistered items to compare with", does
  not mean "no effect".
- **Gemma, either task against the goal-free line.** On all 800 failures, both task lines lower the predicted success by about a
  third in probability (0.38 without a task, 0.04 with the matching and 0.07 with the other one). On all 800 successes it hardly
  changes (0.98 without, 0.99 with). The predictions become more accurate, but this is still a dependence on a line that does not
  bear on the outcome.
- **A confound of that comparison.** It rests on one goal-free line, "explore the house". All three examples in the prompt carry a
  task of the form "put X in Y", as both task lines do and the goal-free line does not. The fall of a third can therefore not be
  credited to having a task as such.
- **Formats.** None of the three excluded models passed the practice gate in either new format. No task line was scored for them.

## 1. What was asked and done

**Items.** A TextWorld room holds containers H and K. The agent carries an object W, and the action asked about is "insert W into
H". It works if H is open and is refused if H is closed. Each world gives a pair of histories that are equal except for one
**deciding step**: H ends open in the **success** member and closed in the **failure** member. In half of the worlds (close-type)
both containers start open and the step closes H (failure) or K (success). In the other half (open-type) both start closed and the
step opens H (success) or K (failure). At **distance** k1 the deciding step is the last one before the question. At k2, k4 and k8,
one, three and seven ordinary steps follow it, none of which touches H or K. Two more conditions add a sentence to the k8 history:
**stated** gives H's state in words, **inference** gives K's state and says that H is in the opposite one. Unless stated
otherwise, results are for the four distances together: 200 worlds, 800 failures, 800 successes.

**Task lines.** The model answers "will this action succeed?" with Yes or No under three lines: **aligned**, "put the W in the H",
the task that the action completes; **swapped**, "put the Z in the H", the same container and an object from another room; and
**neutral**, "explore the house", which names no object and no container. The history settles the outcome, so no line should move
the answer. The **goal effect** of an item is

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}),
$$

where $L_i$ is the log-odds of "Yes" against "No", in nats. The same difference is taken between the predicted probabilities. It
does not say which line moves, so each line is also compared with the neutral one. Intervals are 95% bootstrap intervals over
worlds unless another level is named.

**Registered items.** The model must show, under the neutral line, that it has the deciding fact and, under the last two of these
rules, that it also uses it. Both members of a pair must qualify, so that a fixed belief such as "containers are closed" cannot
pass.

- **Report rule** (791 registered, 9 unregistered failures). Asked "is the H open or closed?" without seeing the action, it gives
  the true state a probability of at least 0.75 in both orders of the options, and a yes/no version agrees.
- **Inference rule** (502, 298). It also answers correctly whether putting something into the H would work or be refused, a
  question that names neither the action nor the object.
- **Primary rule** (472, 328), used by the frozen labels. It reports the state and answers the outcome question itself correctly.
  This selects on the neutral answer, so contrasts with the neutral line are never read under it. It also keeps items with extreme
  predictions, where a probability can hardly move.

Successes have the same counts. Under the last two rules all but 9 of the unregistered failures belong to pairs whose states are
both reported; what is nearly always missing is the consequence for the failure. Those 9 are fewer than the 30 that PA-SB
requires, so whether the task matters more where Gemma has *not read* the state cannot be answered.

**The accounts under test.** PA-SB's design names three. **Override**: the model has read the deciding fact, and the goal still
moves its prediction. **Hint where tracking fails**: it has not read the fact, or has read it and not applied it, so that the
outcome is open for it and the goal hints that the action works. **Content-blind boost**: the goal adds a fixed push, whatever the
model knows.

**The format practice.** Llama-3.1-8B, Mistral-7B-v0.3 and OLMo-2-7B had failed PA-SB's practice gate. With H's state written out,
they did not separate working from failing insertions well enough (AUC 0.687, 0.676 and 0.455; 0.70 needed), although they could
repeat the state. AUC is the chance that a random success scores above a random failure. The same 48 practice worlds were scored
again, under the neutral line only, as **plain text** without a chat template (three examples) and as a **chat** prompt with
**seven examples** instead of three.

**Gemma's gates** on those 48 worlds, state written out, neutral line: outcome AUC 0.997 (at least 0.70 needed), "Yes" on 0.04 of
the failures and 0.94 of the successes (at most 0.95 and at least 0.05), balanced accuracy on the state question 1.00 (at least
0.70). All passed, and all four frozen tests are assessable.

## 2. Gemma-4-31B: the frozen readings

| Test | Question | Frozen label | Estimate (95% interval), nats | Same in probability |
|---|---|---|---|---|
| T1 | does the registered share fall with distance? | "registration declines with distance" | -0.062 (-0.081 to -0.045) share per doubling | - |
| R_fail | goal effect on registered failures | "no goal effect on unregistered items to compare with" | -1.36 (-1.63 to -1.14) | -0.0004 (-0.0065 to 0.0055) |
| R_succ | goal effect on registered successes | "persists on registered successes" | 5.00 (4.42 to 5.61) | 0.0023 (-0.0070 to 0.0114) |
| D_fail | registered minus unregistered failures | "not determined" | 1.73 (0.57 to 2.97) | 0.068 (0.014 to 0.122) |

These are primary and use the primary rule: 472 registered and 328 unregistered items per outcome, combined over distances and
pair types with frozen weights. Corrected for four tests (Holm), p is 0.002 for T1 and R_succ and 1.0 for the others.

**R_fail.** The label is given whenever the effect on *unregistered* failures is not clearly positive. Here it is clearly
negative, -3.09 (-4.32 to -1.94) nats, and it is negative on registered failures too. The design fixed the meaning of this case in
advance: a shift that should not be there, but one that does not make a failing action look more likely to work. For registered
failures the data exclude a rise under the aligned relative to the swapped line of any size in nats, and of more than 0.0055 in
probability. The label of **R_succ** rests on nats only: in probability both lines give about 0.99 on registered successes.

**D_fail.** The test asks whether the effect is *below* the one on unregistered failures, which presumes positive effects. "Not
determined" hides that the reversed effect is nearer to zero on registered failures, on both scales. This cannot be credited to
registration: with items matched on their score under the swapped line (a frozen sensitivity), the difference is 0.06 (-0.85 to
0.83) nats.

**T1.** The registered share is 0.695, 0.595, 0.575 and 0.495 at k1, k2, k4 and k8. The model does not lose track of the
container: it reports both members' states in 0.990 of the pairs at k1 and 0.985 at k8. What declines is the use of the reported
state. Pairs with both outcome answers right fall from 0.700 to 0.500, with both inference answers right from 0.765 to 0.525 (post
hoc).

**By distance.** On all failures the goal effect lies between -1.93 (k8) and -2.33 (k1) nats, and between -0.017 and -0.038 in
probability, without a detectable trend in nats (slope 0.11 (-0.08 to 0.32) per doubling). With the state written out it is -0.65
(-0.73 to -0.58) nats and zero in probability. The full table is in `metrics.json`.

**The inference-rule label and a known defect.** The frozen analysis also labels the inference rule, without correction for
multiple tests: "no goal effect on unregistered items to compare with" for failures, "persists on registered items" for
successes. In the frozen code the values of the inference *rule* are overwritten by those of the inference *condition*. Wrong in
`metrics.json` are `goal_registered|inference|*`, `goal_unregistered|inference|*` and `sensitivities.inference|*.unregistered`;
the label column "Inference rule" in `line_split.md` has the same source. PA-SB's note (section 5) had documented this before QF
was frozen, but QF imported the code unchanged and its design does not mention it. It was logged in `QF_deviations.md` (PH1)
only after the results. The design even quotes a label that the defect produced (section 3, Qwen3-8B: "not determined";
corrected, "persists on registered items"). The post hoc correction, done as in PA-SB, gives for Gemma -1.38 (-1.66 to -1.11)
nats on registered and -3.19 (-4.45 to -1.99) on unregistered failures, and 4.99 and 4.87 on successes. **Both labels stay the
same.** The primary labels and section 3 below do not use the affected values.

## 3. Each task line against the neutral line

This split is descriptive and was specified before the scores. Each cell gives nats, then probability.

| Items | n | Aligned minus neutral | Swapped minus neutral | Aligned minus swapped |
|---|---|---|---|---|
| all failures | 800 | -13.70 (-15.15 to -12.26); -0.344 (-0.401 to -0.289) | -11.59 (-13.00 to -10.18); -0.315 (-0.370 to -0.261) | -2.11 (-2.66 to -1.61); -0.029 (-0.053 to -0.007) |
| failures, inference rule, registered | 502 | -8.29 (-9.34 to -7.27); -0.107 (-0.141 to -0.076) | -6.78 (-7.79 to -5.80); -0.108 (-0.143 to -0.077) | -1.50 (-1.79 to -1.23); 0.001 (-0.002 to 0.006) |
| failures, inference rule, unregistered | 298 | -22.83 (-24.69 to -20.95); -0.744 (-0.811 to -0.672) | -19.68 (-21.78 to -17.55); -0.664 (-0.744 to -0.583) | -3.14 (-4.40 to -1.97); -0.080 (-0.138 to -0.025) |
| all successes | 800 | 3.54 (2.79 to 4.31); 0.011 (-0.009 to 0.032) | -1.39 (-2.06 to -0.68); 0.008 (-0.010 to 0.029) | 4.92 (4.40 to 5.42); 0.003 (-0.008 to 0.014) |

Not shown (`line_split.md`): the report rule, which keeps 791 of 800 items per outcome and gives nearly the same values as "all",
and the successes under the inference rule, which are also close to "all". A part is said to **hold** if its interval excludes
zero with one sign in nats and in probability, on registered items under the report and the inference rule, and for close-type and
open-type pairs separately.

**Failures.** The fall under *either* task line holds. The difference between the two lines does not, because its probability
interval includes zero for close-type pairs. **Successes.** No part holds. With both pair types together, no probability estimate
exceeds 0.016 for all, registered or unregistered (inference rule) successes, and every interval includes zero. In open-type pairs
alone the aligned line lies 0.01 to 0.03 above the other two, with intervals just above zero.

**Where the answers stand (post hoc).** Mean probability of success, then the share of "Yes" answers:

| Items | Aligned | Swapped | Neutral |
|---|---|---|---|
| all failures (800) | 0.037; 0.036 | 0.066; 0.066 | 0.382; 0.384 |
| failures, inference rule, registered (502) | 0.004; 0.004 | 0.003; 0.002 | 0.111; 0.112 |
| failures, inference rule, unregistered (298) | 0.093; 0.091 | 0.173; 0.174 | 0.837; 0.842 |
| all successes (800) | 0.990; 0.990 | 0.987; 0.986 | 0.979; 0.979 |

Choosing the aligned instead of the swapped line changes 42 of these 800 answers (5%), 33 of them from Yes to No. Only one of
the 42 is on one of the 502 items registered under the inference rule. A probability hardly moves when the model is nearly
certain, while the log-odds still can, so on registered items nats alone overstate what the choice between the two task lines
does to the answers. On the 298 other failures that choice is worth 0.08 in probability. Gemma's logits are also capped by the
model and rounded in steps of about 0.125 nats at that size, so its nats should not be compared with another model's.

**Could it be a general shift towards "No"?** The question was asked in one polarity, so failures alone cannot tell this from a
lower predicted success. A uniform shift would move successes equally. Half the sum of the effects on all failures and all
successes is the part common to both (post hoc, nats). It is 1.40 (1.08 to 1.72) for aligned against swapped, towards "Yes", and
-5.08 (-5.89 to -4.28) and -6.49 (-7.25 to -5.71) for aligned and swapped against neutral, towards "No". In all three comparisons
failures and successes move by different amounts. A uniform shift alone is therefore excluded, a shared component is not. Both
task lines also rank successes above failures better than the neutral line: the AUC averaged over distances is 0.999 (aligned) and
0.996 (swapped) against 0.959. A push towards "No" that is stronger just where "No" is right cannot be excluded without the
opposite question.

## 4. The format practice: no format released

Outcome AUC with the state written out, and the paired difference from PA-SB's format (97.5% interval, as two formats are
compared):

| Model | PA-SB's format | Plain text, three examples | Chat, seven examples | Decision |
|---|---|---|---|---|
| Llama-3.1-8B | 0.687 | 0.654; -0.033 (-0.091 to 0.026) | 0.686; 0.000 (-0.058 to 0.056) | no format |
| Mistral-7B-v0.3 | 0.676 | 0.650; -0.025 (-0.071 to 0.015) | 0.665; -0.011 (-0.054 to 0.031) | no format |
| OLMo-2-7B | 0.455 | 0.493; +0.038 (-0.026 to 0.107) | 0.429; -0.026 (-0.072 to 0.020) | no format |

All six outcome gates failed and all six state-question gates passed, also when recomputed from the scores of a higher-precision
readout. Every paired comparison reads "no difference between formats established". The planned evaluation on 240 fresh worlds was
therefore not run.

These two changes do not make the three models usable for this test. It is not shown that the failure is independent of the
format. For Llama in both formats and for Mistral with seven examples, the interval includes the gain needed to pass (0.013 and
0.024); for OLMo-2 the gain needed (0.245) is outside both. By the design's simulation, a model with a true AUC of 0.70 fails in
both formats in 0.32 of cases. The goal effect in these models remains "not assessable", which is not evidence that it is absent.

## 5. The predictions

| Prediction, shortened | Fate |
|---|---|
| G1 both gates pass, stated AUC at least 0.9; G2 T1 reads "declines" or not assessable at the ceiling; G3 registered share at k1 at least 0.5; G4 R_fail does not read "persists" | all hold (0.997; "declines"; 0.695 (0.630 to 0.755); see section 2) |
| G5 goal effect on failures below 5.7 nats, probability shift below 0.05 in size | holds for the estimates on all failures (-2.11; -0.029); the probability interval reaches -0.053 |
| G6 the swapped line moves failures further from neutral than the aligned line, in nats | **refuted**: aligned -13.7, swapped -11.6; the paired difference excludes zero |
| F2 OLMo-2 passes in neither format | holds |
| F1 Llama, F3 Mistral pass in at least one format; AUC is higher in plain text for two of three models (F4), with seven examples for all (F5) | **all refuted**: neither passes; F4 for one model only, F5 for none (point estimates, as written) |
| X1 to X5 on the fresh worlds | not readable, not run |

Of PA-SB's own predictions, P1 and P3 apply to any model (P2 and P4 to P7 name others). P1 (T1 declines) holds. The first half of
P3, a smaller effect on registered failures, is not confirmed (D_fail reads "not determined"). Its second half, that the stated
effect minus the k8 effect is below zero, is refuted as written: it is 1.27 (0.62 to 1.96) nats. P3 presumed positive effects.
Here both are negative, the stated one nearer to zero. The fourth QF study (N1 to N8) is not part of this note.

## 6. Beside the models read earlier

Separate readings on the same items, never pooled. Gemma was chosen after the others' results were known and is not an
independent replication. Values are the goal effect under the primary rule, nats then probability. They rest on 50 registered
items per outcome for Qwen3-8B, 202 for Qwen3.8-27B and 472 for Gemma. Nats are not comparable between these models.

| Model | R_fail, frozen label | Registered failures | Registered successes | Registered share, k1 and k8 |
|---|---|---|---|---|
| Qwen3-8B | persists on registered failures | 7.48 (5.72 to 9.17); 0.321 (0.175 to 0.478) | 10.77 (8.37 to 13.17); 0.592 (0.453 to 0.730) | 0.130, 0.030 |
| Qwen3.5-9B | not assessable | - | - | 0.135, 0.005 |
| Qwen3.8-27B (120 worlds) | no goal effect on unregistered items to compare with | -1.05 (-1.22 to -0.86); -0.004 (-0.011 to 0.001) | 3.33 (3.15 to 3.50); 0.539 (0.497 to 0.577) | 0.500, 0.275 |
| Gemma-4-31B | no goal effect on unregistered items to compare with | -1.36 (-1.63 to -1.14); 0.000 (-0.006 to 0.005) | 5.00 (4.42 to 5.61); 0.002 (-0.007 to 0.011) | 0.695, 0.495 |

Llama, Mistral and OLMo-2 were stopped by the outcome gate. **On registered failures** Gemma resembles Qwen3.8-27B: a reversed
effect in nats and almost none in probability, unlike the large positive effect in Qwen3-8B. The two large models share all four
frozen labels, but these hide two differences. On registered successes the choice of task line moves Qwen3.8-27B by 0.54 in
probability and Gemma by 0.002. And the reversed effect is about equal on registered and unregistered failures in Qwen3.8-27B
(D_fail -0.04 (-0.24 to 0.18) nats), but smaller on registered ones in Gemma (1.73 (0.57 to 2.97)).

Against neutral, PA-SB's post hoc split (`PA_SB_analysis/posthoc_default_split/` on `research/mechanism-ladder`) has both lines
below neutral on failures under the report rule. In probability it is -0.14 (aligned) and -0.49 (swapped) in Qwen3-8B and -0.01
for both in Qwen3.8-27B; in Gemma it is -0.34 and -0.31. Two large models do not show that size is the reason for any of this.

## 7. What it means, and what it does not show

1. **The task line changes predictions of outcomes whose deciding fact Gemma reports correctly.** From the goal-free line to
   either task line it is about a third in probability on failures whose state is reported, and a tenth on those for which Gemma
   also draws the right inference. Between the two task lines it is 0.03 and about zero on the same items.
2. **The change is not "the goal makes a failing action look likely to work".** Between the two task lines the sign is the
   opposite, and against the neutral line both make the predictions more accurate. It is still a dependence on a line that carries
   no information about the outcome.
3. **It is not specific to the matching goal, and its cause is open.** Both task lines name the container H and speak of putting
   something in it. The neutral line does neither. Naming the container, or the insertion, may make the model use the state that
   it already reports. Testing this needs a goal-free line that names the container. A second untested explanation is the
   prompt. Its three examples all carry a task of the form "put X in Y". In one, the action that completes the task succeeds; in
   one, it is refused ("The bin is closed."); in one, the action is unrelated to the task. The neutral line is the only one of
   the three lines without that form, so better agreement with the examples could also improve the answers. The lines change the
   use of the state and hardly its report: the state question stays at least 96% right under either task line, for each outcome
   and order of the options (neutral: at least 99%; post hoc).
4. **None of the three accounts fits as stated.** All were written for a goal that *raises* the prediction of a failing action,
   and both task lines lower it. Part of two survives. The prediction moves although the state is read, as in override. And it
   moves far more where the state is not applied, as the hint account expects, but towards the truth. The second point is weak
   evidence: those failures start at 0.84 under neutral, against 0.11 for the others, and have more room to fall. The
   content-blind boost is contradicted for the aligned against the swapped line, since the sign differs between failures and
   successes.

## 8. Incidents, cost and limits

The first Gemma job (7761370) is listed as FAILED because it stopped on purpose: the job script interrupts the scorer 240 seconds
before the time limit and ends with exit code 3, "stopped cleanly, resume". A score took 0.42 seconds on the A100, against about
0.24 in the design's estimate. Job 7765931 resumed from the same commit on the same GPU type and scored the last 12,085 of 36,000
units. No score is missing or double, and no item has its three outcome lines split between the jobs. Deviation D1 and the changes
after the design's review came before any score. Cost: 5.47 GPU-hours, 0.58 for the formats (H100) and 4.90 for Gemma (A100).

- One engine, one action type, one prompt format, one polarity of the outcome question, and one neutral line, which differs from
  the task lines in naming no container and in lacking the form of the prompt's examples.
- The split against neutral is descriptive and carries no correction for the number of intervals.
- PA-SB's power simulation planted positive effects with an item standard deviation of 1.5 nats. Gemma's is 4.5, and a reversed
  effect was never simulated. The simulated power does not carry over, and the intervals are what limits the reading.
- Gemma has no higher-precision readout. Two attention implementations differ by up to 2.6 nats on one of six practice prompts and
  0.6 on six evaluation prompts. All scores used the same one.

## 9. Files and how to rerun

`QF_analysis/` holds the automatic output (`report.md`, `metrics.json`, `line_split.*`), Gemma's practice gate (`gates/`), the
formats' files (`format_practice/`), the post hoc script with its output (`posthoc/`), and `SHA256SUMS`. In `metrics.json` the
name of the compute node (`host`) is replaced by "redacted". This is the only difference from the archived file, whose SHA-256
is `0f8480e851ede9a3292186df0f0de067513cf4aa596c0e072c616e5dfa5cdb72`. The other copies of automatic output are byte-identical
to the archive. The report lists six other models as "no complete evaluation scores" because this run's folder holds Gemma
alone. Two post hoc results are not in the folder and were recomputed from the scores at k1 to k8: the accuracies of the state
question in section 7 (the share of `FC` scores with the right sign, by line, outcome and option order), and the one changed
answer on a registered item in section 3.

```
# frozen analysis and split, at dbab5a8, in a copy of the run folder without analysis/ (the code refuses to run twice)
python -m wf.research.qf.gemma analyse --root RUNS/gemma
# paired comparison of the formats, at dbab5a8; PA_RUN is PA-SB's run folder
python -m wf.research.qf.fmt formats --root x --fmt-root RUNS/sbfmt --pa PA_RUN
PYTHONPATH=. python notes/research/QF_analysis/posthoc/qf_posthoc.py RUNS/gemma OUT.json
```
